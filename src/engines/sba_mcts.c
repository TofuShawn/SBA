/* Copyright (c) 2026 TofuShawn
 * SPDX-License-Identifier: GPL-3.0-or-later
 */
/*
 * sba_mcts.c — full plain MCTS in C.
 *
 * Each node stores a compact 40-byte SbaBB bitboard instead of int32_t
 * cells[81] + macro[9], cutting node size by >4x and feeding sba_rollout_*_bb
 * directly without per-iteration board conversion. Public ABI and RNG/move
 * semantics remain bit-for-bit identical.
 */

#include "sba_ultt.h"
#include "sba_tree_common.h"
#include "sba_bb_common.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>

typedef struct {
    int32_t parent, child, next;
    int32_t move;
    int32_t mover;
    int32_t visits;
    double wins;
    int32_t draws;         /* playouts through this node that ended in a draw */
    uint64_t untried[2];   /* bitmask of not-yet-expanded moves (81 bits) */
    SbaBB bb;              /* compact 40-byte bitboard state */
    int32_t player;
    int32_t active;
} MctsNode;

#define SBA_TREE_MAGIC_MCTS 0x534D4354u

typedef struct {
    MctsNode *arena;
    int32_t cap;
    int32_t n;
    uint32_t magic;
} SbaTree;

static SbaTree *tree_alloc(int32_t cap) {
    SbaTree *t = (SbaTree *)calloc(1, sizeof(SbaTree));
    if (!t) return NULL;
    if (sba_arena_init((void **)&t->arena, &t->cap, &t->n, cap,
                       sizeof(MctsNode)) != 0) {
        free(t);
        return NULL;
    }
    t->magic = SBA_TREE_MAGIC_MCTS;
    return t;
}

int32_t __stdcall sba_tree_free(SbaTreeHandle handle) {
    SbaTree *t = (SbaTree *)handle;
    if (!t) return 0;
    free(t->arena);
    free(t);
    return 0;
}

/* Recursively copy the subtree rooted at src_idx into dst (remapping
 * parent/child/next indices). Returns the new index, or -1 on overflow. */
static int32_t copy_subtree(SbaTree *dst, const SbaTree *src, int32_t src_idx,
                            int32_t dst_parent) {
    if (dst->n >= dst->cap) return -1;
    int32_t d = dst->n++;
    MctsNode *n = &dst->arena[d];
    const MctsNode *s = &src->arena[src_idx];
    *n = *s;
    n->parent = dst_parent;
    n->child = n->next = -1;
    for (int32_t ch = s->child; ch != -1; ch = src->arena[ch].next) {
        int32_t c = copy_subtree(dst, src, ch, d);
        if (c < 0) return -1;
        dst->arena[c].next = n->child;
        n->child = c;
    }
    return d;
}

int32_t __stdcall sba_mcts_search(const int32_t *cells, const int32_t *macro,
                                  int32_t player, int32_t active,
                                  int32_t iterations, uint64_t seed,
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

    SbaBB target_bb;
    sba_bb_init(&target_bb, cells, macro);

    /* 2x headroom capped at 1M nodes (~100 MB) so huge budgets never OOM. */
    int64_t cap64 = (int64_t)iterations * 2 + 64;
    if (cap64 > 1048576) cap64 = 1048576;
    SbaTree *tree = tree_alloc((int32_t)cap64);
    if (!tree) return -2;
    MctsNode *arena = tree->arena;
    int32_t max_nodes = tree->cap;
    MctsNode *root = NULL;

    /* --- tree reuse --- */
    if (prev_tree != NULL) {
        const SbaTree *prev = (const SbaTree *)prev_tree;
        if (prev->magic == SBA_TREE_MAGIC_MCTS && prev->arena && prev->n > 0) {
            const MctsNode *par = prev->arena;
            int32_t cur = 0, matched = 0;
            for (int32_t guard = 0; guard < 128; guard++) {
                if (cur < 0 || cur >= prev->n) break;
                int32_t diffs = 0, conflict = 0;
                for (int32_t m = 0; m < SBA_N_MACROS; m++) {
                    uint16_t px_a = par[cur].bb.p[0][m];
                    uint16_t po_a = par[cur].bb.p[1][m];
                    uint16_t px_b = target_bb.p[0][m];
                    uint16_t po_b = target_bb.p[1][m];
                    /* Conflict if an already-occupied cell changed or disappeared */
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
                int32_t new_root = copy_subtree(tree, prev, cur, -1);
                if (new_root >= 0 && (int64_t)tree->n + iterations + 8 <= max_nodes) {
                    root = &arena[new_root];
                    root->parent = -1;
                    root->move = -1;
                    root->mover = 0;
                } else {
                    tree->n = 0;   /* overflow: start from a fresh root */
                }
            }
        }
    }

    if (root == NULL) {
        root = &arena[tree->n++];
        root->parent = root->child = root->next = -1;
        root->move = -1;
        root->mover = 0;   /* nobody moved into the root: Python parity (None) */
        root->visits = 0;
        root->wins = 0.0;
        root->draws = 0;
        root->player = player;
        root->active = active;
        root->bb = target_bb;
        sba_bb_legal_mask(root->untried, &root->bb, root->active);
    }

    for (int32_t it = 0; it < iterations; it++) {
        /* --- selection --- */
        MctsNode *node = root;
        double scale = sba_uct_scale(opts->uct_c, opts->dynamic_uct,
                                     (double)root->visits, iterations);
        while (1) {
            if ((node->untried[0] | node->untried[1]) != 0) break;
            if (node->child == -1) break;
            double log_n = log((double)(node->visits > 0 ? node->visits : 1));
            int32_t best = -1;
            double best_val = -1e300;
            for (int32_t ch = node->child; ch != -1; ch = arena[ch].next) {
                double val;
                if (arena[ch].visits == 0) val = 1e300;
                else val = arena[ch].wins / arena[ch].visits
                           + scale * sqrt(log_n / arena[ch].visits);
                if (val > best_val) { best_val = val; best = ch; }
            }
            if (best < 0) break;
            node = &arena[best];
        }

        /* --- expansion: pop random untried moves until one is accepted --- */
        if ((node->untried[0] | node->untried[1]) != 0 && tree->n < max_nodes) {
            int32_t accepted = 0;
            while (!accepted && (node->untried[0] | node->untried[1]) != 0
                   && tree->n < max_nodes) {
                int32_t idx = sba_pop_random_untried(node->untried, &rng);
                if (idx < 0) break;

                MctsNode *child = &arena[tree->n++];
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
                        node->child = child->next;   /* unlink */
                        tree->n--;                    /* roll back the slot */
                        continue;                     /* try another move */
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
                    double val = arena[ch].visits == 0
                                     ? 1e300
                                     : arena[ch].wins / arena[ch].visits
                                           + scale * sqrt(log_n / arena[ch].visits);
                    if (val > best_val) { best_val = val; best = ch; }
                }
                if (best >= 0) node = &arena[best];
            }
        }

        /* --- rollout (direct bitboard path, zero int32[81] conversion) --- */
        int32_t result = sba_bb_result(&node->bb);
        if (result == 0) {
            uint64_t rseed = sba_rng_next(&rng);
            if (!opts->rollout_heuristic) {
                result = sba_rollout_random_bb(&node->bb, node->player,
                                               node->active, rseed);
            } else if (opts->use_pattern) {
                result = sba_rollout_pattern_bb(&node->bb, node->player,
                                                node->active, rseed);
            } else {
                result = sba_rollout_bb(&node->bb, node->player,
                                        node->active, rseed);
            }
        }

        /* --- backprop --- */
        MctsNode *bn = node;
        while (bn != NULL) {
            bn->visits++;
            if (result == 3) { bn->wins += 0.5; bn->draws += 1; }
            else if (result == bn->mover) bn->wins += 1.0;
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

    /* --- export root stats --- */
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
    if (out_tree) *out_tree = (SbaTreeHandle)tree;
    else sba_tree_free((SbaTreeHandle)tree);
    return 0;
}
