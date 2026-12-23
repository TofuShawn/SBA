/* Copyright (c) 2026 TofuShawn
 * SPDX-License-Identifier: GPL-3.0-or-later
 */
/*
 * sba_rave.c — MCTS+RAVE and MCTS+GRAVE in C.
 *
 * Uses compact 40-byte SbaBB bitboards inside RaveNode and calls
 * sba_rollout_trace_bb directly without per-iteration int32[81] conversion.
 *
 * GRAVE (Cazenave 2015) dynamically tracks the closest same-player ancestor
 * with visits >= GRAVE_REF_THRESHOLD during tree descent (falling back to the
 * shallowest same-player ancestor), uses the Cazenave AMAF weighting
 * beta = an / (n + an + n * an / k), and backpropagates AMAF over both the
 * tree-descent path and rollout moves.
 */

#include "sba_ultt.h"
#include "sba_tree_common.h"
#include "sba_bb_common.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>

/* Cazenave (2015) GRAVE reference threshold: once a node reaches this many
 * visits, its own AMAF table is reliable enough to replace its ancestor's. */
#define GRAVE_REF_THRESHOLD 50

typedef struct {
    int32_t parent, child, next;
    int32_t move;
    int32_t mover;
    int32_t visits;
    double wins;
    int32_t draws;
    uint64_t untried[2];
    SbaBB bb;              /* compact 40-byte bitboard state */
    int32_t player;
    int32_t active;
    int32_t amaf_v[81];    /* AMAF visit counts per move (to-move view) */
    double amaf_w[81];     /* AMAF win sums per move */
} RaveNode;

#define SBA_TREE_MAGIC_RAVE  0x53524156u
#define SBA_TREE_MAGIC_GRAVE 0x53475256u

typedef struct {
    RaveNode *arena;
    int32_t cap;
    int32_t n;
    uint32_t magic;
} RaveTree;

static RaveTree *rave_tree_alloc(int32_t cap, int32_t grave) {
    RaveTree *t = (RaveTree *)calloc(1, sizeof(RaveTree));
    if (!t) return NULL;
    if (sba_arena_init((void **)&t->arena, &t->cap, &t->n, cap,
                       sizeof(RaveNode)) != 0) {
        free(t);
        return NULL;
    }
    t->magic = grave ? SBA_TREE_MAGIC_GRAVE : SBA_TREE_MAGIC_RAVE;
    return t;
}

static int32_t rave_copy_subtree(RaveTree *dst, const RaveTree *src,
                                 int32_t src_idx, int32_t dst_parent) {
    if (dst->n >= dst->cap) return -1;
    int32_t d = dst->n++;
    RaveNode *n = &dst->arena[d];
    const RaveNode *s = &src->arena[src_idx];
    *n = *s;
    n->parent = dst_parent;
    n->child = n->next = -1;
    for (int32_t ch = s->child; ch != -1; ch = src->arena[ch].next) {
        int32_t c = rave_copy_subtree(dst, src, ch, d);
        if (c < 0) return -1;
        dst->arena[c].next = n->child;
        n->child = c;
    }
    return d;
}

static inline double rave_child_score(const RaveNode *ch_node,
                                      const RaveNode *ref, int32_t k,
                                      int32_t grave, double scale,
                                      double log_n) {
    if (ch_node->visits == 0) return 1e300;
    double n = (double)ch_node->visits;
    double q = ch_node->wins / n;
    int32_t an_i = ref->amaf_v[ch_node->move];
    double val_blend = q;
    if (an_i > 0 && k > 0) {
        double an = (double)an_i;
        double q_rave = ref->amaf_w[ch_node->move] / an;
        double beta;
        if (grave) {
            /* Cazenave (2015) GRAVE weighting with bias b^2 = 1 / k. */
            double bias = 16.0 / (double)k;
            beta = an / (n + an + n * an * bias);
        } else {
            beta = sqrt((double)k / (3.0 * n + (double)k));
        }
        val_blend = (1.0 - beta) * q + beta * q_rave;
    }
    double uct_scale = grave ? (scale * 0.35) : scale;
    return val_blend + uct_scale * sqrt(log_n / n);
}

/* One search for both variants: grave = 0 -> RAVE, 1 -> GRAVE. */
static RaveTree *rave_search(const int32_t *cells, const int32_t *macro,
                             int32_t player, int32_t active,
                             int32_t iterations, uint64_t seed, int32_t k,
                             int32_t grave, const SbaSearchOpts *opts_in,
                             int32_t *out_best, int32_t *out_count,
                             int32_t *out_moves, double *out_visits,
                             double *out_wins, int32_t *out_mover,
                             int32_t *out_draws, SbaTreeHandle *out_tree,
                             const SbaTreeHandle prev_tree) {
    const SbaSearchOpts *opts = opts_in ? opts_in : sba_default_opts();
    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
    if (out_tree) *out_tree = NULL;
    if (!cells || !macro || (player != 1 && player != 2)) return NULL;
    if (iterations <= 0 || iterations > 10000000) return NULL;
    if (k < 0) k = 0;

    SbaBB target_bb;
    sba_bb_init(&target_bb, cells, macro);

    int64_t cap64 = (int64_t)iterations * 2 + 64;
    if (cap64 > 262144) cap64 = 262144;
    RaveTree *tree = rave_tree_alloc((int32_t)cap64, grave);
    if (!tree) return NULL;
    RaveNode *arena = tree->arena;
    int32_t max_nodes = tree->cap;
    RaveNode *root = NULL;
    uint32_t expect_magic = grave ? SBA_TREE_MAGIC_GRAVE : SBA_TREE_MAGIC_RAVE;

    /* --- tree reuse: walk the prev root down the one differing cell --- */
    if (prev_tree != NULL) {
        const RaveTree *prev = (const RaveTree *)prev_tree;
        if (prev->magic == expect_magic && prev->arena && prev->n > 0) {
            const RaveNode *par = prev->arena;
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
                int32_t new_root = rave_copy_subtree(tree, prev, cur, -1);
                if (new_root >= 0 && (int64_t)tree->n + iterations + 8 <= max_nodes) {
                    root = &arena[new_root];
                    root->parent = -1;
                    root->move = -1;
                    root->mover = 0;
                } else {
                    /* Clear copied slots so subsequent arena[tree->n++] stays zeroed */
                    memset(arena, 0, (size_t)tree->n * sizeof(RaveNode));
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
    }

    for (int32_t it = 0; it < iterations; it++) {
        /* --- selection: track closest same-player GRAVE ref per ply --- */
        RaveNode *node = root;
        const RaveNode *ref_by_player[3] = { NULL, NULL, NULL };
        double scale = sba_uct_scale(opts->uct_c, opts->dynamic_uct,
                                     (double)root->visits, iterations);
        while (1) {
            int32_t p = node->player;
            if (grave) {
                if (ref_by_player[p] == NULL
                    || node->visits >= GRAVE_REF_THRESHOLD) {
                    ref_by_player[p] = node;
                }
            }
            if ((node->untried[0] | node->untried[1]) != 0) break;
            if (node->child == -1) break;
            const RaveNode *ref = grave ? ref_by_player[p] : node;
            double log_n = log((double)(node->visits > 0 ? node->visits : 1));
            int32_t best = -1;
            double best_val = -1e300;
            for (int32_t ch = node->child; ch != -1; ch = arena[ch].next) {
                double val = rave_child_score(&arena[ch], ref, k, grave,
                                              scale, log_n);
                if (val > best_val) { best_val = val; best = ch; }
            }
            if (best < 0) break;
            node = &arena[best];
        }

        /* --- expansion (one child, root symmetry dedup) --- */
        if ((node->untried[0] | node->untried[1]) != 0 && tree->n < max_nodes) {
            int32_t accepted = 0;
            while (!accepted && (node->untried[0] | node->untried[1]) != 0
                   && tree->n < max_nodes) {
                int32_t idx = sba_pop_random_untried(node->untried, &rng);
                if (idx < 0) break;

                /* Arena slots are calloc-zeroed (and D4 rollbacks never write
                 * amaf_v/amaf_w), so amaf arrays start zeroed with no memset. */
                RaveNode *child = &arena[tree->n++];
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
                node = child;
                accepted = 1;
            }
            if (!accepted && node == root && node->child != -1) {
                double log_n = log((double)(root->visits > 0 ? root->visits : 1));
                int32_t best = -1;
                double best_val = -1e300;
                for (int32_t ch = root->child; ch != -1; ch = arena[ch].next) {
                    double val = rave_child_score(&arena[ch], root, k, grave,
                                                  scale, log_n);
                    if (val > best_val) { best_val = val; best = ch; }
                }
                if (best >= 0) node = &arena[best];
            }
        }

        /* --- rollout with trace (direct bitboard path) --- */
        int32_t seq[256];
        int32_t seq_len = 0;
        int32_t rollout_start_player = node->player;
        int32_t result = sba_bb_result(&node->bb);
        if (result == 0) {
            uint64_t rseed = sba_rng_next(&rng);
            result = sba_rollout_trace_bb(&node->bb, node->player, node->active,
                                          rseed, seq, &seq_len, opts);
        }

        /* Partition rollout moves by player (0=X, 1=O). As backprop climbs
         * from `node` up to `root`, each tree move `bn->move` is appended to
         * its mover's list so every ancestor receives AMAF updates for ALL
         * tree + rollout moves played in its subtree. */
        int32_t p_moves[2][128];
        int32_t p_cnt[2] = { 0, 0 };
        int32_t rp = rollout_start_player - 1;
        for (int32_t i = 0; i < seq_len; i++) {
            if (p_cnt[rp] < 128) p_moves[rp][p_cnt[rp]++] = seq[i];
            rp ^= 1;
        }

        /* --- backprop: mover-view wins + to-move AMAF (tree + rollout) --- */
        double win_for[2];
        win_for[0] = (result == 3) ? 0.5 : (result == 1 ? 1.0 : 0.0);
        win_for[1] = (result == 3) ? 0.5 : (result == 2 ? 1.0 : 0.0);

        RaveNode *bn = node;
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
            bn = bn->parent >= 0 ? &arena[bn->parent] : NULL;
        }
    }

    /* --- best move (parity with the Python selector in cbridge.py) --- */
    int32_t min_visits = iterations / 100 > 5 ? iterations / 100 : 5;
    double best_wr = -1.0;
    int32_t best_idx = -1;
    for (int32_t ch = root->child; ch != -1; ch = arena[ch].next) {
        if (arena[ch].visits < min_visits) continue;
        double wr = arena[ch].wins / arena[ch].visits;
        if (wr > best_wr) { best_wr = wr; best_idx = arena[ch].move; }
    }
    int32_t root_cur = root->player - 1;
    for (int32_t ch = root->child; ch != -1; ch = arena[ch].next) {
        if (arena[ch].visits < min_visits) continue;
        int32_t m = arena[ch].move / 9, i = arena[ch].move % 9;
        int32_t wins_game = 0;
        if (SBA_LUT_IS_WIN[root->bb.p[root_cur][m] | (1u << i)]) {
            if (SBA_LUT_IS_WIN[root->bb.macro_won[root_cur] | (1u << m)]) {
                wins_game = 1;
            }
        }
        if (wins_game && arena[ch].wins / arena[ch].visits == best_wr) {
            best_idx = arena[ch].move;
            break;
        }
    }
    if (best_idx < 0 && root->child != -1) best_idx = arena[root->child].move;

    int32_t cnt = 0;
    for (int32_t ch = root->child; ch != -1; ch = arena[ch].next) {
        if (out_moves) out_moves[cnt] = arena[ch].move;
        if (out_visits) out_visits[cnt] = (double)arena[ch].visits;
        if (out_wins) out_wins[cnt] = arena[ch].wins;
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
        return (RaveTree *)1;  /* non-NULL success sentinel */
    }
    return tree;
}

int32_t __stdcall sba_rave_search(const int32_t *cells, const int32_t *macro,
                                  int32_t player, int32_t active,
                                  int32_t iterations, uint64_t seed, int32_t k,
                                  const SbaSearchOpts *opts,
                                  int32_t *out_best, int32_t *out_count,
                                  int32_t *out_moves, double *out_visits,
                                  double *out_wins, int32_t *out_mover,
                                  int32_t *out_draws,
                                  SbaTreeHandle *out_tree,
                                  const SbaTreeHandle prev_tree) {
    return rave_search(cells, macro, player, active, iterations, seed, k, 0,
                       opts, out_best, out_count, out_moves, out_visits,
                       out_wins, out_mover, out_draws, out_tree, prev_tree)
           ? 0 : -2;
}

int32_t __stdcall sba_grave_search(const int32_t *cells, const int32_t *macro,
                                   int32_t player, int32_t active,
                                   int32_t iterations, uint64_t seed, int32_t k,
                                   const SbaSearchOpts *opts,
                                   int32_t *out_best, int32_t *out_count,
                                   int32_t *out_moves, double *out_visits,
                                   double *out_wins, int32_t *out_mover,
                                   int32_t *out_draws,
                                   SbaTreeHandle *out_tree,
                                   const SbaTreeHandle prev_tree) {
    return rave_search(cells, macro, player, active, iterations, seed, k, 1,
                       opts, out_best, out_count, out_moves, out_visits,
                       out_wins, out_mover, out_draws, out_tree, prev_tree)
           ? 0 : -2;
}
