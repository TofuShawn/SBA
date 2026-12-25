/* Copyright (c) 2026 TofuShawn
 * SPDX-License-Identifier: GPL-3.0-or-later
 */
/*
 * sba_ubfm.c — Standalone Unbounded Best-First Minimax (UBFM) in C.
 *
 * Implements Cohen-Solal & Cazenave (2020/2023) Unbounded Best-First Minimax:
 *   1. Best-first descent along the principal variation (selecting the child
 *      with highest negamax value `-child->val`, skipping proven-solved lines).
 *   2. Full expansion of the selected leaf, scoring each child immediately with
 *      exact terminal detection or SBA's bitboard heuristic + 3x3 micro
 *      tablebase (`sba_eval_ultt_bb`).
 *   3. Exact negamax + solver backpropagation (`val = max(-child->val)`) with
 *      slight ply discounting on proven mates so shorter wins are preferred.
 *
 * Shares the same 4-field tree header as SbaTree/RaveTree/McpsTree so
 * `sba_tree_free()` releases reused arenas cleanly without leaking.
 */

#include "sba_ultt.h"
#include "sba_tree_common.h"
#include "sba_bb_common.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>

#define UBFM_WIN        100000.0
#define UBFM_WIN_THRESH  50000.0

/* solved flags (from node->player's perspective) */
#define UBFM_OPEN 0
#define UBFM_SOLVED_WIN  1
#define UBFM_SOLVED_LOSS 2
#define UBFM_SOLVED_DRAW 3

typedef struct {
    int32_t parent, child, next;
    int32_t move;
    int32_t mover;
    int32_t visits;
    int32_t best_child;
    double val;            /* negamax value from `player`'s (to-move) view */
    SbaBB bb;              /* compact 42-byte bitboard state */
    int32_t player;
    int32_t active;
    uint8_t expanded;
    uint8_t solved;
} UbfmNode;

#define SBA_TREE_MAGIC_UBFM    0x53554246u /* "SUBF" */
#define SBA_TREE_MAGIC_DESCENT 0x53445343u /* "SDSC" */

/* Header layout matches SbaTree/RaveTree/McpsTree so sba_tree_free() works. */
typedef struct {
    UbfmNode *arena;
    int32_t cap;
    int32_t n;
    uint32_t magic;
} UbfmTree;

static UbfmTree *ubfm_tree_alloc(int32_t cap, uint32_t magic) {
    UbfmTree *t = (UbfmTree *)calloc(1, sizeof(UbfmTree));
    if (!t) return NULL;
    if (sba_arena_init((void **)&t->arena, &t->cap, &t->n, cap,
                       sizeof(UbfmNode)) != 0) {
        free(t);
        return NULL;
    }
    t->magic = magic;
    return t;
}

/* Ensure the arena has space for at least `extra` more nodes. */
static int32_t ubfm_ensure_cap(UbfmTree *t, int32_t extra) {
    if ((int64_t)t->n + (int64_t)extra <= (int64_t)t->cap) return 0;
    int64_t new_cap = (int64_t)t->cap * 2;
    while (new_cap < (int64_t)t->n + (int64_t)extra) new_cap *= 2;
    if (new_cap > 1048576) {
        new_cap = 1048576;
        if (new_cap < (int64_t)t->n + (int64_t)extra) return -1;
    }
    UbfmNode *na = (UbfmNode *)realloc(t->arena, (size_t)new_cap * sizeof(UbfmNode));
    if (!na) return -1;
    memset(na + t->cap, 0, (size_t)(new_cap - t->cap) * sizeof(UbfmNode));
    t->arena = na;
    t->cap = (int32_t)new_cap;
    return 0;
}

static int32_t ubfm_copy_subtree(UbfmTree *dst, const UbfmTree *src,
                                 int32_t src_idx, int32_t dst_parent) {
    if (ubfm_ensure_cap(dst, 1) != 0) return -1;
    int32_t d = dst->n++;
    dst->arena[d] = src->arena[src_idx];
    dst->arena[d].parent = dst_parent;
    dst->arena[d].child = -1;
    dst->arena[d].next = -1;
    dst->arena[d].best_child = -1;

    int32_t src_best = src->arena[src_idx].best_child;
    for (int32_t ch = src->arena[src_idx].child; ch != -1; ch = src->arena[ch].next) {
        int32_t c = ubfm_copy_subtree(dst, src, ch, d);
        if (c < 0) return -1;
        dst->arena[c].next = dst->arena[d].child;
        dst->arena[d].child = c;
        if (ch == src_best) dst->arena[d].best_child = c;
    }
    return d;
}

static inline double ubfm_negamax_step(double child_val) {
    double sc = -child_val;
    if (sc > UBFM_WIN_THRESH) return sc - 1.0;
    if (sc < -UBFM_WIN_THRESH) return sc + 1.0;
    return sc;
}

/* Recompute node's exact negamax value, best child, and solver status from
 * its expanded children. */
static void ubfm_update_node(UbfmNode *arena, int32_t idx) {
    UbfmNode *node = &arena[idx];
    int32_t best_ch = -1;
    double best_val = -1e300;
    int32_t all_solved = 1;
    int32_t has_win = 0;
    int32_t has_draw = 0;

    for (int32_t ch = node->child; ch != -1; ch = arena[ch].next) {
        double sc = ubfm_negamax_step(arena[ch].val);
        if (best_ch < 0 || sc > best_val
            || (sc == best_val && arena[ch].visits > arena[best_ch].visits)) {
            best_val = sc;
            best_ch = ch;
        }
        uint8_t cs = arena[ch].solved;
        if (cs == UBFM_SOLVED_LOSS) {
            has_win = 1;
        } else if (cs == UBFM_OPEN) {
            all_solved = 0;
        } else if (cs == UBFM_SOLVED_DRAW) {
            has_draw = 1;
        }
    }

    if (best_ch >= 0) {
        node->val = best_val;
        node->best_child = best_ch;
        if (has_win) {
            node->solved = UBFM_SOLVED_WIN;
        } else if (all_solved) {
            node->solved = has_draw ? UBFM_SOLVED_DRAW : UBFM_SOLVED_LOSS;
        } else {
            node->solved = UBFM_OPEN;
        }
    }
}

/* Map negamax score to [0, 1] win probability for root statistics display. */
static inline double ubfm_score_to_wr(double sc) {
    if (sc > UBFM_WIN_THRESH) return 1.0;
    if (sc < -UBFM_WIN_THRESH) return 0.0;
    return 1.0 / (1.0 + exp(-sc / 600.0));
}

static int32_t ubfm_search_core(const int32_t *cells, const int32_t *macro,
                                int32_t player, int32_t active,
                                int32_t iterations, uint64_t seed,
                                int32_t descent, const SbaSearchOpts *opts_in,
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

    SbaBB target_bb;
    sba_bb_init(&target_bb, cells, macro);

    int64_t init_cap64 = (int64_t)iterations * 8 + 128;
    if (init_cap64 < 256) init_cap64 = 256;
    if (init_cap64 > 262144) init_cap64 = 262144;
    int32_t init_cap = (int32_t)init_cap64;
    uint32_t expect_magic = descent ? SBA_TREE_MAGIC_DESCENT : SBA_TREE_MAGIC_UBFM;
    UbfmTree *tree = ubfm_tree_alloc(init_cap, expect_magic);
    if (!tree) return -2;

    int32_t root_idx = -1;

    /* --- tree reuse --- */
    if (prev_tree != NULL) {
        const UbfmTree *prev = (const UbfmTree *)prev_tree;
        if (prev->magic == expect_magic && prev->arena && prev->n > 0) {
            const UbfmNode *par = prev->arena;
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
                int32_t nr = ubfm_copy_subtree(tree, prev, cur, -1);
                if (nr >= 0) {
                    root_idx = nr;
                    tree->arena[root_idx].parent = -1;
                    tree->arena[root_idx].move = -1;
                    tree->arena[root_idx].mover = 0;
                } else {
                    memset(tree->arena, 0, (size_t)tree->n * sizeof(UbfmNode));
                    tree->n = 0;
                }
            }
        }
    }

    if (root_idx < 0) {
        root_idx = tree->n++;
        UbfmNode *r = &tree->arena[root_idx];
        r->parent = r->child = r->next = r->best_child = -1;
        r->move = -1;
        r->mover = 0;
        r->visits = 0;
        r->player = player;
        r->active = active;
        r->bb = target_bb;
        r->expanded = 0;
        int32_t res = sba_bb_result(&r->bb);
        if (res != 0) {
            r->solved = (res == 3) ? UBFM_SOLVED_DRAW
                                   : (res == player ? UBFM_SOLVED_WIN : UBFM_SOLVED_LOSS);
            r->val = (res == 3) ? 0.0 : (res == player ? UBFM_WIN : -UBFM_WIN);
        } else {
            r->solved = UBFM_OPEN;
            r->val = sba_eval_ultt_bb(&r->bb, player, player, active, opts->micro_tablebase);
        }
    }

    int32_t expansions = 0;
    int32_t guard_iters = 0;
    while (expansions < iterations && guard_iters < iterations * 2) {
        guard_iters++;
        if (tree->arena[root_idx].solved != UBFM_OPEN) break;

        /* --- 1. Best-first descent along the unresolved PV --- */
        int32_t cur = root_idx;
        int32_t step_expansions = 0;
        int32_t oom = 0;
        while (expansions < iterations && tree->arena[cur].solved == UBFM_OPEN) {
            if (!tree->arena[cur].expanded) {
                /* --- 2. Full expansion of the selected leaf --- */
                uint64_t legal[2];
                sba_bb_legal_mask(legal, &tree->arena[cur].bb, tree->arena[cur].active);
                int32_t n_legal = sba_popcount64(legal[0]) + sba_popcount64(legal[1]);
                if (n_legal > 0) {
                    if (ubfm_ensure_cap(tree, n_legal) != 0) {
                        oom = 1;
                        break;
                    }
                    int32_t p = tree->arena[cur].player;
                    int32_t np = (p == 1) ? 2 : 1;
                    SbaBB parent_bb = tree->arena[cur].bb;

                    for (int32_t half = 0; half < 2; half++) {
                        uint64_t bits = legal[half];
                        int32_t offset = half * 64;
                        while (bits != 0) {
                            int32_t b = sba_ctz64(bits);
                            bits &= bits - 1;
                            int32_t mv = offset + b;

                            int32_t ci = tree->n++;
                            UbfmNode *ch = &tree->arena[ci];
                            ch->parent = cur;
                            ch->child = ch->next = ch->best_child = -1;
                            ch->move = mv;
                            ch->mover = p;
                            ch->visits = 1;
                            ch->player = np;
                            ch->expanded = 0;
                            ch->bb = parent_bb;
                            sba_bb_apply(&ch->bb, mv / 9, mv % 9, p - 1, &ch->active);

                            if (opts->symmetry && cur == root_idx) {
                                int32_t dup = 0;
                                for (int32_t ex = tree->arena[cur].child; ex != -1;
                                     ex = tree->arena[ex].next) {
                                    if (sba_bb_pos_equivalent(&tree->arena[ex].bb,
                                                              tree->arena[ex].player,
                                                              tree->arena[ex].active,
                                                              &ch->bb, ch->player,
                                                              ch->active)) {
                                        dup = 1;
                                        break;
                                    }
                                }
                                if (dup) {
                                    tree->n--;
                                    continue;
                                }
                            }

                            int32_t res = sba_bb_result(&ch->bb);
                            if (res != 0) {
                                if (res == 3) {
                                    ch->solved = UBFM_SOLVED_DRAW;
                                    ch->val = 0.0;
                                } else if (res == np) {
                                    ch->solved = UBFM_SOLVED_WIN;
                                    ch->val = UBFM_WIN;
                                } else {
                                    ch->solved = UBFM_SOLVED_LOSS;
                                    ch->val = -UBFM_WIN;
                                }
                            } else {
                                ch->solved = UBFM_OPEN;
                                ch->val = sba_eval_ultt_bb(&ch->bb, np, np, ch->active,
                                                           opts->micro_tablebase);
                            }

                            ch->next = tree->arena[cur].child;
                            tree->arena[cur].child = ci;
                        }
                    }
                }
                tree->arena[cur].expanded = 1;
                expansions++;
                step_expansions++;
                if (tree->arena[cur].child != -1) {
                    ubfm_update_node(tree->arena, cur);
                }
                /* UBFM stops after 1 expansion; Descent keeps going down the PV. */
                if (!descent) break;
                if (tree->arena[cur].solved != UBFM_OPEN) break;
            }

            if (tree->arena[cur].child == -1) break;
            int32_t best_ch = -1;
            double best_sc = -1e300;
            int32_t tie_cnt = 0;
            for (int32_t ch = tree->arena[cur].child; ch != -1;
                 ch = tree->arena[ch].next) {
                if (tree->arena[ch].solved != UBFM_OPEN) continue;
                double sc = ubfm_negamax_step(tree->arena[ch].val);
                if (best_ch < 0 || sc > best_sc) {
                    best_sc = sc;
                    best_ch = ch;
                    tie_cnt = 1;
                } else if (sc == best_sc) {
                    tie_cnt++;
                    if (sba_rng_below(&rng, (uint32_t)tie_cnt) == 0) {
                        best_ch = ch;
                    }
                }
            }
            if (best_ch < 0) break;
            cur = best_ch;
        }
        if (oom) break;
        if (step_expansions == 0) expansions++;

        /* --- 3. Exact negamax + solver backpropagation --- */
        int32_t bn = cur;
        while (bn >= 0) {
            tree->arena[bn].visits++;
            if (tree->arena[bn].child != -1) {
                ubfm_update_node(tree->arena, bn);
            }
            bn = tree->arena[bn].parent;
        }
    }

    UbfmNode *arena = tree->arena;
    UbfmNode *root = &arena[root_idx];
    int32_t best_idx = -1;
    if (root->best_child >= 0) {
        best_idx = arena[root->best_child].move;
    } else if (root->child != -1) {
        best_idx = arena[root->child].move;
    }

    int32_t cnt = 0;
    for (int32_t ch = root->child; ch != -1; ch = arena[ch].next) {
        double sc = ubfm_negamax_step(arena[ch].val);
        double wr = ubfm_score_to_wr(sc);
        double vis = (double)(arena[ch].visits > 0 ? arena[ch].visits : 1);
        if (out_moves) out_moves[cnt] = arena[ch].move;
        if (out_visits) out_visits[cnt] = vis;
        if (out_wins) out_wins[cnt] = wr * vis;
        if (out_mover) out_mover[cnt] = arena[ch].mover;
        if (out_draws) out_draws[cnt] = (arena[ch].solved == UBFM_SOLVED_DRAW) ? 1 : 0;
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

int32_t __stdcall sba_ubfm_search(const int32_t *cells, const int32_t *macro,
                                  int32_t player, int32_t active,
                                  int32_t iterations, uint64_t seed,
                                  const SbaSearchOpts *opts,
                                  int32_t *out_best, int32_t *out_count,
                                  int32_t *out_moves, double *out_visits,
                                  double *out_wins, int32_t *out_mover,
                                  int32_t *out_draws,
                                  SbaTreeHandle *out_tree,
                                  const SbaTreeHandle prev_tree) {
    return ubfm_search_core(cells, macro, player, active, iterations, seed, 0,
                            opts, out_best, out_count, out_moves, out_visits,
                            out_wins, out_mover, out_draws, out_tree, prev_tree);
}

int32_t __stdcall sba_descent_search(const int32_t *cells, const int32_t *macro,
                                     int32_t player, int32_t active,
                                     int32_t iterations, uint64_t seed,
                                     const SbaSearchOpts *opts,
                                     int32_t *out_best, int32_t *out_count,
                                     int32_t *out_moves, double *out_visits,
                                     double *out_wins, int32_t *out_mover,
                                     int32_t *out_draws,
                                     SbaTreeHandle *out_tree,
                                     const SbaTreeHandle prev_tree) {
    return ubfm_search_core(cells, macro, player, active, iterations, seed, 1,
                            opts, out_best, out_count, out_moves, out_visits,
                            out_wins, out_mover, out_draws, out_tree, prev_tree);
}
