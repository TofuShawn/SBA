/* Copyright (c) 2026 TofuShawn
 * SPDX-License-Identifier: GPL-3.0-or-later
 */
/*
 * sba_hybrid.c — Standalone MCTS+Hybrid (Implicit Minimax + GRAVE + Solver).
 *
 * Combines three proven MCTS enhancements in a single C11 bitboard engine:
 *   1. GRAVE (Cazenave 2015) ancestor AMAF priors for fast value generalization.
 *   2. Implicit Minimax Backups (Lanctot et al., AAAI 2014): each node stores
 *      a negamax-backed heuristic value initialized from SBA's bitboard static
 *      evaluator + 3x3 micro tablebase (`sba_eval_ultt_bb`), blended with the
 *      empirical GRAVE value during selection (alpha = 0.25).
 *   3. MCTS-Solver (Winands, Bjornsson & Saito 2008): exact Win/Loss/Draw
 *      propagation that prunes proven-solved lines and selects proven mates
 *      immediately.
 *
 * Uses the same 4-field tree header as SbaTree/RaveTree/McpsTree/UbfmTree so
 * `sba_tree_free()` releases reused arenas cleanly.
 */

#include "sba_ultt.h"
#include "sba_tree_common.h"
#include "sba_bb_common.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>

#define HYBRID_GRAVE_REF   50
#define HYBRID_MM_ALPHA    0.25

/* Solver flags (from node->player's to-move perspective) */
#define HYB_OPEN        0
#define HYB_SOLVED_WIN  1
#define HYB_SOLVED_LOSS 2
#define HYB_SOLVED_DRAW 3

typedef struct {
    int32_t parent, child, next;
    int32_t move;
    int32_t mover;
    int32_t visits;
    double wins;
    int32_t draws;
    uint64_t untried[2];
    SbaBB bb;              /* compact 42-byte bitboard state */
    int32_t player;
    int32_t active;
    uint8_t solved;
    double mm_val;         /* implicit minimax win prob in [0, 1] (to-move view) */
    int32_t amaf_v[81];    /* GRAVE AMAF visit counts (to-move view) */
    double amaf_w[81];     /* GRAVE AMAF win sums */
} HybridNode;

#define SBA_TREE_MAGIC_HYBRID 0x53485942u /* "SHYB" */

/* Header layout matches SbaTree/RaveTree so sba_tree_free() works directly. */
typedef struct {
    HybridNode *arena;
    int32_t cap;
    int32_t n;
    uint32_t magic;
} HybridTree;

static HybridTree *hybrid_tree_alloc(int32_t cap) {
    HybridTree *t = (HybridTree *)calloc(1, sizeof(HybridTree));
    if (!t) return NULL;
    if (sba_arena_init((void **)&t->arena, &t->cap, &t->n, cap,
                       sizeof(HybridNode)) != 0) {
        free(t);
        return NULL;
    }
    t->magic = SBA_TREE_MAGIC_HYBRID;
    return t;
}

static int32_t hybrid_copy_subtree(HybridTree *dst, const HybridTree *src,
                                   int32_t src_idx, int32_t dst_parent) {
    if (dst->n >= dst->cap) return -1;
    int32_t d = dst->n++;
    HybridNode *n = &dst->arena[d];
    const HybridNode *s = &src->arena[src_idx];
    *n = *s;
    n->parent = dst_parent;
    n->child = n->next = -1;
    for (int32_t ch = s->child; ch != -1; ch = src->arena[ch].next) {
        int32_t c = hybrid_copy_subtree(dst, src, ch, d);
        if (c < 0) return -1;
        dst->arena[c].next = n->child;
        n->child = c;
    }
    return d;
}

static inline double hybrid_eval_prob(const SbaBB *bb, int32_t player,
                                      int32_t active, int32_t use_tb) {
    double sc = sba_eval_ultt_bb(bb, player, player, active, use_tb);
    if (sc > 12000.0) return 0.999;
    if (sc < -12000.0) return 0.001;
    return 1.0 / (1.0 + exp(-sc / 600.0));
}

static inline double hybrid_child_score(const HybridNode *ch_node,
                                        const HybridNode *ref, int32_t k,
                                        double scale, double log_n) {
    if (ch_node->visits == 0) return 1e300;
    double n = (double)ch_node->visits;
    double q = ch_node->wins / n;
    int32_t an_i = ref->amaf_v[ch_node->move];
    double q_grave = q;
    if (an_i > 0 && k > 0) {
        double an = (double)an_i;
        double q_rave = ref->amaf_w[ch_node->move] / an;
        double bias = 16.0 / (double)k;
        double beta = an / (n + an + n * an * bias);
        q_grave = (1.0 - beta) * q + beta * q_rave;
    }
    /* Child's mm_val is from child's player (opponent) view -> invert. */
    double q_mm = 1.0 - ch_node->mm_val;
    double val = (1.0 - HYBRID_MM_ALPHA) * q_grave + HYBRID_MM_ALPHA * q_mm;
    return val + (scale * 0.35) * sqrt(log_n / n);
}

/* Update solver status and implicit minimax backup on `bn`. */
static inline void hybrid_backup_mm_solver(HybridNode *arena, HybridNode *bn) {
    if (bn->child == -1) return;
    int32_t fully_expanded = ((bn->untried[0] | bn->untried[1]) == 0);
    int32_t all_solved = fully_expanded;
    int32_t has_win = 0;
    int32_t has_draw = 0;
    double best_mm = -1.0;

    for (int32_t ch = bn->child; ch != -1; ch = arena[ch].next) {
        uint8_t cs = arena[ch].solved;
        if (cs == HYB_SOLVED_LOSS) {
            has_win = 1;
        } else if (cs == HYB_OPEN) {
            all_solved = 0;
        } else if (cs == HYB_SOLVED_DRAW) {
            has_draw = 1;
        }
        double mm = 1.0 - arena[ch].mm_val;
        if (mm > best_mm) best_mm = mm;
    }

    if (has_win) {
        bn->solved = HYB_SOLVED_WIN;
        bn->mm_val = 1.0;
    } else if (all_solved) {
        bn->solved = has_draw ? HYB_SOLVED_DRAW : HYB_SOLVED_LOSS;
        bn->mm_val = has_draw ? 0.5 : 0.0;
    } else if (fully_expanded && best_mm >= 0.0) {
        bn->mm_val = best_mm;
    } else if (best_mm > bn->mm_val) {
        /* Partially expanded: raise lower bound if an expanded child beats
         * our initial static estimate. */
        bn->mm_val = best_mm;
    }
}

int32_t __stdcall sba_hybrid_search(const int32_t *cells, const int32_t *macro,
                                    int32_t player, int32_t active,
                                    int32_t iterations, uint64_t seed, int32_t k,
                                    const SbaSearchOpts *opts_in,
                                    int32_t *out_best, int32_t *out_count,
                                    int32_t *out_moves, double *out_visits,
                                    double *out_wins, int32_t *out_mover,
                                    int32_t *out_draws,
                                    SbaTreeHandle *out_tree,
                                    const SbaTreeHandle prev_tree) {
    const SbaSearchOpts *opts = opts_in ? opts_in : sba_default_opts();
    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
    if (out_tree) *out_tree = NULL;
    if (!cells || !macro || (player != 1 && player != 2)) return -2;
    if (iterations <= 0 || iterations > 10000000) return -2;
    if (k < 0) k = 0;

    SbaBB target_bb;
    sba_bb_init(&target_bb, cells, macro);

    int64_t cap64 = (int64_t)iterations * 2 + 64;
    if (cap64 > 262144) cap64 = 262144;
    HybridTree *tree = hybrid_tree_alloc((int32_t)cap64);
    if (!tree) return -2;
    HybridNode *arena = tree->arena;
    int32_t max_nodes = tree->cap;
    HybridNode *root = NULL;

    /* --- tree reuse --- */
    if (prev_tree != NULL) {
        const HybridTree *prev = (const HybridTree *)prev_tree;
        if (prev->magic == SBA_TREE_MAGIC_HYBRID && prev->arena && prev->n > 0) {
            const HybridNode *par = prev->arena;
            int32_t cur = 0, matched = 0;
            for (int32_t guard = 0; guard < 128; guard++) {
                if (cur < 0 || cur >= prev->n) break;
                int32_t diffs = 0, conflict = 0;
                for (int32_t m = 0; m < SBA_N_MACROS; m++) {
                    uint16_t px_a = par[cur].bb.p[0][m];
                    uint16_t po_a = par[cur].bb.p[1][m];
                    uint16_t px_b = target_bb.p[0][m];
                    uint16_t po_b = target_bb.p[1][m];
                    if ((px_a & ~px_b) || (po_a & ~po_b)) {
                        conflict = 1;
                        break;
                    }
                    diffs |= (px_b ^ px_a) | (po_b ^ po_a);
                }
                if (conflict) break;
                if (diffs == 0) { matched = 1; break; }
                int32_t c = -1;
                for (int32_t ch = par[cur].child; ch != -1; ch = par[ch].next) {
                    if (ch < 0 || ch >= prev->n) break;
                    int32_t mv = par[ch].move;
                    if (mv >= 0 && mv < 81) {
                        int32_t mm = mv / 9, mi = mv % 9;
                        uint16_t bit = (uint16_t)(1u << mi);
                        int32_t mp = par[ch].mover - 1;
                        if (mp >= 0 && mp <= 1
                            && ((par[cur].bb.p[0][mm] | par[cur].bb.p[1][mm]) & bit) == 0
                            && (target_bb.p[mp][mm] & bit) != 0) {
                            c = ch;
                            break;
                        }
                    }
                }
                if (c < 0) break;
                cur = c;
            }
            if (matched && par[cur].player == player && par[cur].active == active
                && par[cur].bb.macro_won[0] == target_bb.macro_won[0]
                && par[cur].bb.macro_won[1] == target_bb.macro_won[1]
                && par[cur].bb.macro_open == target_bb.macro_open) {
                int32_t new_root = hybrid_copy_subtree(tree, prev, cur, -1);
                if (new_root >= 0 && (int64_t)tree->n + iterations + 8 <= max_nodes) {
                    root = &arena[new_root];
                    root->parent = -1;
                    root->move = -1;
                    root->mover = 0;
                } else {
                    memset(arena, 0, (size_t)tree->n * sizeof(HybridNode));
                    tree->n = 0;
                }
            }
        }
    }

    if (root == NULL) {
        root = &arena[tree->n++];
        root->parent = root->child = root->next = -1;
        root->move = -1;
        root->mover = 0;
        root->visits = 0;
        root->wins = 0.0;
        root->draws = 0;
        root->player = player;
        root->active = active;
        root->bb = target_bb;
        sba_bb_legal_mask(root->untried, &root->bb, root->active);
        int32_t res = sba_bb_result(&root->bb);
        if (res != 0) {
            root->solved = (res == 3) ? HYB_SOLVED_DRAW
                                      : (res == player ? HYB_SOLVED_WIN : HYB_SOLVED_LOSS);
            root->mm_val = (res == 3) ? 0.5 : (res == player ? 1.0 : 0.0);
        } else {
            root->solved = HYB_OPEN;
            root->mm_val = hybrid_eval_prob(&root->bb, player, active, opts->micro_tablebase);
        }
    }

    for (int32_t it = 0; it < iterations; it++) {
        if (root->solved != HYB_OPEN) break;

        /* --- selection: GRAVE + Implicit Minimax, skipping solved subtrees --- */
        HybridNode *node = root;
        const HybridNode *ref_by_player[3] = { NULL, NULL, NULL };
        double scale = sba_uct_scale(opts->uct_c, opts->dynamic_uct,
                                     (double)root->visits, iterations);
        while (1) {
            int32_t p = node->player;
            if (ref_by_player[p] == NULL || node->visits >= HYBRID_GRAVE_REF) {
                ref_by_player[p] = node;
            }
            if (node->solved != HYB_OPEN) break;
            if ((node->untried[0] | node->untried[1]) != 0) break;
            if (node->child == -1) break;

            const HybridNode *ref = ref_by_player[p];
            double log_n = log((double)(node->visits > 0 ? node->visits : 1));
            int32_t best = -1;
            double best_val = -1e300;
            for (int32_t ch = node->child; ch != -1; ch = arena[ch].next) {
                if (arena[ch].solved != HYB_OPEN) continue;
                double val = hybrid_child_score(&arena[ch], ref, k, scale, log_n);
                if (val > best_val) { best_val = val; best = ch; }
            }
            if (best < 0) break;
            node = &arena[best];
        }

        /* --- expansion (one child, root symmetry dedup + immediate eval/solve) --- */
        if (node->solved == HYB_OPEN
            && (node->untried[0] | node->untried[1]) != 0
            && tree->n < max_nodes) {
            int32_t accepted = 0;
            while (!accepted && (node->untried[0] | node->untried[1]) != 0
                   && tree->n < max_nodes) {
                int32_t idx = sba_pop_random_untried(node->untried, &rng);
                if (idx < 0) break;

                HybridNode *child = &arena[tree->n++];
                child->parent = (int32_t)(node - arena);
                child->child = child->next = -1;
                child->move = idx;
                child->mover = node->player;
                child->visits = 0;
                child->wins = 0.0;
                child->draws = 0;
                child->bb = node->bb;
                sba_bb_apply(&child->bb, idx / 9, idx % 9, node->player - 1,
                             &child->active);
                child->player = node->player == 1 ? 2 : 1;
                sba_bb_legal_mask(child->untried, &child->bb, child->active);
                child->next = node->child;
                node->child = (int32_t)(child - arena);

                if (opts->symmetry && node == root) {
                    int32_t duplicate = 0;
                    for (int32_t ch = child->next; ch != -1; ch = arena[ch].next) {
                        if (sba_bb_pos_equivalent(&arena[ch].bb, arena[ch].player,
                                                  arena[ch].active, &child->bb,
                                                  child->player, child->active)) {
                            duplicate = 1;
                            break;
                        }
                    }
                    if (duplicate) {
                        node->child = child->next;
                        tree->n--;
                        continue;
                    }
                }

                int32_t cres = sba_bb_result(&child->bb);
                if (cres != 0) {
                    if (cres == 3) {
                        child->solved = HYB_SOLVED_DRAW;
                        child->mm_val = 0.5;
                    } else if (cres == child->player) {
                        child->solved = HYB_SOLVED_WIN;
                        child->mm_val = 1.0;
                    } else {
                        child->solved = HYB_SOLVED_LOSS;
                        child->mm_val = 0.0;
                    }
                } else {
                    child->solved = HYB_OPEN;
                    child->mm_val = hybrid_eval_prob(&child->bb, child->player,
                                                     child->active,
                                                     opts->micro_tablebase);
                }

                node = child;
                accepted = 1;
            }
            if (!accepted && node == root && node->child != -1) {
                double log_n = log((double)(root->visits > 0 ? root->visits : 1));
                int32_t best = -1;
                double best_val = -1e300;
                for (int32_t ch = root->child; ch != -1; ch = arena[ch].next) {
                    if (arena[ch].solved != HYB_OPEN) continue;
                    double val = hybrid_child_score(&arena[ch], root, k, scale, log_n);
                    if (val > best_val) { best_val = val; best = ch; }
                }
                if (best >= 0) node = &arena[best];
            }
        }

        /* --- rollout with trace (skipped when node is already proven) --- */
        int32_t seq[256];
        int32_t seq_len = 0;
        int32_t rollout_start_player = node->player;
        int32_t result = sba_bb_result(&node->bb);
        if (result == 0) {
            if (node->solved == HYB_SOLVED_WIN) {
                result = node->player;
            } else if (node->solved == HYB_SOLVED_LOSS) {
                result = (node->player == 1) ? 2 : 1;
            } else if (node->solved == HYB_SOLVED_DRAW) {
                result = 3;
            } else {
                uint64_t rseed = sba_rng_next(&rng);
                result = sba_rollout_trace_bb(&node->bb, node->player,
                                              node->active, rseed, seq,
                                              &seq_len, opts);
            }
        }

        int32_t p_moves[2][128];
        int32_t p_cnt[2] = { 0, 0 };
        int32_t rp = rollout_start_player - 1;
        for (int32_t i = 0; i < seq_len; i++) {
            if (p_cnt[rp] < 128) p_moves[rp][p_cnt[rp]++] = seq[i];
            rp ^= 1;
        }

        /* --- backprop: wins + AMAF + Implicit Minimax + Solver --- */
        double win_for[2];
        win_for[0] = (result == 3) ? 0.5 : (result == 1 ? 1.0 : 0.0);
        win_for[1] = (result == 3) ? 0.5 : (result == 2 ? 1.0 : 0.0);

        HybridNode *bn = node;
        while (bn != NULL) {
            bn->visits++;
            if (result == 3) { bn->wins += 0.5; bn->draws += 1; }
            else if (result == bn->mover) bn->wins += 1.0;

            int32_t ap = bn->player - 1;
            double amaf_win = win_for[ap];
            int32_t cnt = p_cnt[ap];
            const int32_t *mlist = p_moves[ap];
            for (int32_t i = 0; i < cnt; i++) {
                int32_t mv = mlist[i];
                bn->amaf_v[mv]++;
                bn->amaf_w[mv] += amaf_win;
            }
            if (bn->move >= 0 && bn->mover >= 1 && bn->mover <= 2) {
                int32_t mp = bn->mover - 1;
                if (p_cnt[mp] < 128) p_moves[mp][p_cnt[mp]++] = bn->move;
            }
            hybrid_backup_mm_solver(arena, bn);
            bn = bn->parent >= 0 ? &arena[bn->parent] : NULL;
        }
    }

    /* --- best move: proven win first, else avoid proven losses --- */
    int32_t best_idx = -1;
    for (int32_t ch = root->child; ch != -1; ch = arena[ch].next) {
        if (arena[ch].solved == HYB_SOLVED_LOSS) {
            best_idx = arena[ch].move;
            break;
        }
    }
    if (best_idx < 0) {
        int32_t has_non_loss = 0;
        for (int32_t ch = root->child; ch != -1; ch = arena[ch].next) {
            if (arena[ch].solved != HYB_SOLVED_WIN) {
                has_non_loss = 1;
                break;
            }
        }
        int32_t min_visits = iterations / 100 > 5 ? iterations / 100 : 5;
        double best_score = -1.0;
        for (int32_t ch = root->child; ch != -1; ch = arena[ch].next) {
            if (has_non_loss && arena[ch].solved == HYB_SOLVED_WIN) continue;
            if (arena[ch].visits < min_visits) continue;
            double wr = arena[ch].wins / arena[ch].visits;
            double q_mm = 1.0 - arena[ch].mm_val;
            double sc = (1.0 - HYBRID_MM_ALPHA) * wr + HYBRID_MM_ALPHA * q_mm;
            if (sc > best_score) {
                best_score = sc;
                best_idx = arena[ch].move;
            }
        }
        if (best_idx < 0) {
            /* Fallback when few visits accumulated (e.g. tiny budget). */
            for (int32_t ch = root->child; ch != -1; ch = arena[ch].next) {
                if (has_non_loss && arena[ch].solved == HYB_SOLVED_WIN) continue;
                double wr = arena[ch].visits > 0
                                ? arena[ch].wins / arena[ch].visits
                                : (1.0 - arena[ch].mm_val);
                if (wr > best_score) {
                    best_score = wr;
                    best_idx = arena[ch].move;
                }
            }
        }
    }
    if (best_idx < 0 && root->child != -1) best_idx = arena[root->child].move;

    int32_t cnt = 0;
    for (int32_t ch = root->child; ch != -1; ch = arena[ch].next) {
        double vis = (double)arena[ch].visits;
        double wins = arena[ch].wins;
        /* When early-stopping on a proven mate, lift visits to `iterations`
         * so root-parallel `pick_merged_move` never filters it below min_visits. */
        if (arena[ch].solved == HYB_SOLVED_LOSS && vis < (double)iterations) {
            vis = (double)iterations;
            wins = vis;
        }
        if (out_moves) out_moves[cnt] = arena[ch].move;
        if (out_visits) out_visits[cnt] = vis;
        if (out_wins) out_wins[cnt] = wins;
        if (out_mover) out_mover[cnt] = arena[ch].mover;
        if (out_draws) out_draws[cnt] = arena[ch].draws;
        cnt++;
    }
    if (out_count) *out_count = cnt;
    if (out_best) *out_best = best_idx;
    if (out_tree) {
        *out_tree = (SbaTreeHandle)tree;
    } else {
        sba_tree_free((SbaTreeHandle)tree);
    }
    return 0;
}
