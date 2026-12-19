/* Copyright (c) 2026 TofuShawn
 * SPDX-License-Identifier: GPL-3.0-or-later
 */
/*
 * sba_rave.c — MCTS+RAVE and MCTS+GRAVE in C.
 *
 * Ports src/mcts.py's RAVENode / GraveNode trees onto the sba_mcts.c
 * skeleton: same arena ownership (opaque SbaTreeHandle + sba_tree_free),
 * same root symmetry dedup on canonical resulting positions, same
 * untried-bitmask expansion, and the trace kernel feeding AMAF.
 *
 * RAVE:  every node keeps its own AMAF table (81 slots: visits + wins);
 *        selection mixes Q with the parent's AMAF value of the move.
 * GRAVE: tables live on "reference" nodes only — a child's ref points at
 *        the nearest ancestor that already holds statistics for the move
 *        (Cazenave 2015). A ref of -1 means "this node" (the root case).
 *
 * Semantics mirrored from Python:
 *   - wins from the mover's view, draws counted separately, AMAF scored
 *     from the perspective of the player TO MOVE at the updated node
 *     (standard all-moves RAVE, not the mover-into perspective);
 *   - beta = sqrt(k / (3 * child_visits + k)) with k passed per call
 *     (cfg rave_k — the single RAVE knob);
 *   - dynamic UCT annealing identical to _uct_scale;
 *   - GRAVE updates each referenced table at most once per playout
 *     (the Python seen_refs set — here a per-node stamp);
 *   - expansion move joins the AMAF sequence before the trace moves.
 *
 * Not ported (documented, both default-off like the C UCT tree):
 *   early_stop.
 *
 * Tree reuse: copy_subtree remaps parent/child/next; refs point at
 * ancestors, so a repair pass re-points each copied node's ref into the
 * copied subtree via a src->dst map, or to itself when the referenced
 * node was above the matched root (an empty-table degradation that
 * rebuilds as the search runs).
 */

#include "sba_ultt.h"
#include "sba_tree_common.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>

typedef struct {
    int32_t parent, child, next;
    int32_t move;
    int32_t mover;
    int32_t visits;
    double wins;
    int32_t draws;
    uint64_t untried[2];
    int32_t cells[81];
    int32_t macro[SBA_N_MACROS];
    int32_t player;
    int32_t active;
    int32_t ref;           /* GRAVE: index of the reference node, -1 = self */
    int32_t stamp;         /* GRAVE per-playout ref-update dedup */
    int32_t amaf_v[81];    /* RAVE visit counts per move (GRAVE: refs only) */
    double amaf_w[81];     /* RAVE win sums per move */
} RaveNode;

#define SBA_TREE_MAGIC_RAVE  0x53524156u
#define SBA_TREE_MAGIC_GRAVE 0x53475256u

typedef struct {
    RaveNode *arena;
    int32_t cap;
    int32_t n;
    uint32_t magic;
} RaveTree;

/* The D4 table and the equivalence test live in sba_tree_common.h now —
 * sba_mcts.c had a byte-identical copy of both. */
static int32_t rave_pos_equivalent(const RaveNode *a, const RaveNode *b) {
    return sba_pos_equivalent(a->cells, a->macro, a->player, a->active,
                              b->cells, b->macro, b->player, b->active);
}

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

/* DFS parent-first: ancestors are remapped before descendants, so a
 * copied node's GRAVE ref (always an ancestor) repairs in place — refs
 * pointing above the matched root degrade to self (empty table). */
static int32_t rave_copy_subtree(RaveTree *dst, const RaveTree *src,
                                 int32_t src_idx, int32_t dst_parent,
                                 int32_t grave, int32_t *remap) {
    if (dst->n >= dst->cap) return -1;
    int32_t d = dst->n++;
    remap[src_idx] = d;
    RaveNode *n = &dst->arena[d];
    const RaveNode *s = &src->arena[src_idx];
    *n = *s;
    n->parent = dst_parent;
    n->child = n->next = -1;
    n->stamp = -1;
    if (grave) {
        n->ref = (s->ref >= 0 && s->ref < src->n && remap[s->ref] >= 0)
                     ? remap[s->ref] : -1;
    }
    for (int32_t ch = s->child; ch != -1; ch = src->arena[ch].next) {
        int32_t c = rave_copy_subtree(dst, src, ch, d, grave, remap);
        if (c < 0) return -1;
        dst->arena[c].next = n->child;
        n->child = c;
    }
    return d;
}

static void rave_legal_mask(uint64_t out[2], const RaveNode *n) {
    sba_legal_mask(out, n->cells, n->macro, n->player, n->active);
}

static void rave_node_from_state(RaveNode *n, const SbaState *st) {
    sba_node_from_state(n->cells, n->macro, &n->player, &n->active, st);
}

static void rave_state_from_node(SbaState *st, const RaveNode *n) {
    sba_state_from_node(st, n->cells, n->macro, n->player, n->active);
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
    if (iterations <= 0 || iterations > (INT32_MAX - 64) / 2) return NULL;
    if (k < 0) k = 0;

    RaveTree *tree = rave_tree_alloc(iterations * 2 + 64, grave);
    if (!tree) return NULL;
    RaveNode *arena = tree->arena;
    int32_t max_nodes = tree->cap;
    RaveNode *root = NULL;
    int32_t *remap = NULL;
    uint32_t expect_magic = grave ? SBA_TREE_MAGIC_GRAVE : SBA_TREE_MAGIC_RAVE;

    /* --- tree reuse: walk the prev root down the one differing cell --- */
    if (prev_tree != NULL) {
        const RaveTree *prev = (const RaveTree *)prev_tree;
        if (prev->magic == expect_magic && prev->arena && prev->n > 0) {
            const RaveNode *par = prev->arena;
            int32_t cur = 0, matched = 0;
            for (int32_t guard = 0; guard < 128; guard++) {
                if (cur < 0 || cur >= prev->n) break;
                int32_t diffs = 0, diff_idx = -1;
                for (int32_t i = 0; i < 81; i++) {
                    if (par[cur].cells[i] != cells[i]) { diffs++; diff_idx = i; }
                }
                if (diffs == 0) { matched = 1; break; }
                if (diffs != 1) break;
                int32_t c = -1;
                for (int32_t ch = par[cur].child; ch != -1; ch = par[ch].next) {
                    if (ch < 0 || ch >= prev->n) break;
                    if (par[ch].move == diff_idx) { c = ch; break; }
                }
                if (c < 0) break;
                cur = c;
            }
            if (matched && par[cur].player == player && par[cur].active == active) {
                int32_t macro_match = 1;
                for (int32_t m = 0; m < SBA_N_MACROS; m++) {
                    if (par[cur].macro[m] != macro[m]) { macro_match = 0; break; }
                }
                remap = macro_match
                            ? (int32_t *)malloc((size_t)prev->n * sizeof(int32_t))
                            : NULL;
                if (remap) {
                    for (int32_t i = 0; i < prev->n; i++) remap[i] = -1;
                    int32_t new_root = rave_copy_subtree(tree, prev, cur, -1,
                                                         grave, remap);
                    if (new_root >= 0 && (int64_t)tree->n + iterations + 8 <= max_nodes) {
                        root = &arena[new_root];
                        root->parent = -1;
                    } else {
                        tree->n = 0;
                    }
                    free(remap);
                    remap = NULL;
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
        root->ref = -1;
        root->stamp = -1;
        memset(root->amaf_v, 0, sizeof(root->amaf_v));
        memset(root->amaf_w, 0, sizeof(root->amaf_w));
        root->player = player;
        root->active = active;
        for (int32_t i = 0; i < 81; i++) root->cells[i] = cells[i];
        for (int32_t m = 0; m < SBA_N_MACROS; m++) root->macro[m] = macro[m];
        uint64_t mask[2];
        rave_legal_mask(mask, root);
        root->untried[0] = mask[0];
        root->untried[1] = mask[1];
    }

    for (int32_t it = 0; it < iterations; it++) {
        /* --- selection: (1-beta)*Q + beta*RAVE(ref) + c*sqrt(ln n / n) --- */
        RaveNode *node = root;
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
                if (arena[ch].visits == 0) {
                    val = 1e300;
                } else {
                    const RaveNode *ref;
                    if (grave && arena[ch].ref >= 0) ref = &arena[arena[ch].ref];
                    else ref = node;
                    double q = arena[ch].wins / arena[ch].visits;
                    int32_t an = ref->amaf_v[arena[ch].move];
                    double aw = ref->amaf_w[arena[ch].move];
                    double q_rave = an ? aw / an : q;
                    double beta = sqrt((double)k /
                                       (3.0 * arena[ch].visits + (double)k));
                    val = (1.0 - beta) * q + beta * q_rave
                          + scale * sqrt(log_n / arena[ch].visits);
                }
                if (val > best_val) { best_val = val; best = ch; }
            }
            if (best < 0) break;
            node = &arena[best];
        }

        /* --- expansion (one child, root symmetry dedup) --- */
        int32_t expansion_move = -1;
        int32_t expansion_player = 0;
        if ((node->untried[0] | node->untried[1]) != 0 && tree->n < max_nodes) {
            int32_t accepted = 0;
            while (!accepted && (node->untried[0] | node->untried[1]) != 0
                   && tree->n < max_nodes) {
                uint64_t un0 = node->untried[0], un1 = node->untried[1];
                int32_t total = 0;
                {
                    uint64_t t0 = un0, t1 = un1;
                    while (t0) { t0 &= t0 - 1; total++; }
                    while (t1) { t1 &= t1 - 1; total++; }
                }
                int32_t pick = (int32_t)sba_rng_below(&rng, (uint32_t)total);
                int32_t idx = -1, seen = 0;
                for (int32_t b = 0; b < 81; b++) {
                    uint64_t *w = b < 64 ? &un0 : &un1;
                    int32_t sh = b < 64 ? b : b - 64;
                    if ((*w >> sh) & 1) {
                        if (seen == pick) {
                            idx = b;
                            *w &= ~((uint64_t)1 << sh);
                            break;
                        }
                        seen++;
                    }
                }
                node->untried[0] = un0;
                node->untried[1] = un1;
                if (idx < 0) break;

                RaveNode *child = &arena[tree->n++];
                child->parent = (int32_t)(node - arena);
                child->child = child->next = -1;
                child->move = idx;
                child->mover = node->player;
                child->visits = 0;
                child->wins = 0.0;
                child->draws = 0;
                child->stamp = -1;
                memset(child->amaf_v, 0, sizeof(child->amaf_v));
                memset(child->amaf_w, 0, sizeof(child->amaf_w));
                if (grave) {
                    int32_t pref = node->ref >= 0 ? node->ref
                                                 : (int32_t)(node - arena);
                    /* ref = parent's ref when it shares node's side-to-move
                     * and holds this move's stats, else the parent itself. */
                    child->ref = (arena[pref].player == node->player
                                  && arena[pref].amaf_v[idx] > 0)
                                     ? pref : (int32_t)(node - arena);
                } else {
                    child->ref = -1;
                }
                for (int32_t i = 0; i < 81; i++) child->cells[i] = node->cells[i];
                for (int32_t m = 0; m < SBA_N_MACROS; m++)
                    child->macro[m] = node->macro[m];
                child->player = node->player;
                child->active = node->active;
                SbaState st;
                rave_state_from_node(&st, child);
                sba_apply(&st, idx / 9, idx % 9);
                rave_node_from_state(child, &st);
                uint64_t cmask[2];
                rave_legal_mask(cmask, child);
                child->untried[0] = cmask[0];
                child->untried[1] = cmask[1];
                child->next = node->child;
                node->child = (int32_t)(child - arena);

                if (opts->symmetry && node == root) {
                    int32_t duplicate = 0;
                    for (int32_t ch = child->next; ch != -1; ch = arena[ch].next) {
                        if (rave_pos_equivalent(&arena[ch], child)) {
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
                expansion_move = idx;
                expansion_player = child->mover;
                accepted = 1;
            }
            if (!accepted && node == root && node->child != -1) {
                double log_n = log((double)(root->visits > 0 ? root->visits : 1));
                int32_t best = -1;
                double best_val = -1e300;
                for (int32_t ch = root->child; ch != -1; ch = arena[ch].next) {
                    double val;
                    if (arena[ch].visits == 0) {
                        val = 1e300;
                    } else {
                        const RaveNode *ref = (grave && arena[ch].ref >= 0)
                                                  ? &arena[arena[ch].ref] : root;
                        double q = arena[ch].wins / arena[ch].visits;
                        int32_t an = ref->amaf_v[arena[ch].move];
                        double aw = ref->amaf_w[arena[ch].move];
                        double q_rave = an ? aw / an : q;
                        double beta = sqrt((double)k /
                                           (3.0 * arena[ch].visits + (double)k));
                        val = (1.0 - beta) * q + beta * q_rave
                              + scale * sqrt(log_n / arena[ch].visits);
                    }
                    if (val > best_val) { best_val = val; best = ch; }
                }
                if (best >= 0) node = &arena[best];
            }
        }

        /* --- rollout with trace: the sequence feeds AMAF --- */
        int32_t result;
        int32_t seq[256];
        int32_t seq_len = 0;
        int32_t rollout_start_player = node->player;
        {
            SbaState st;
            rave_state_from_node(&st, node);
            result = sba_result(&st);
            if (result == 0) {
                uint64_t rseed = sba_rng_next(&rng);
                result = sba_rollout_trace(node->cells, node->macro,
                                           node->player, node->active, rseed,
                                           seq, &seq_len, opts);
            }
        }

        int32_t moves[256];
        int32_t move_p[256];
        int32_t n_moves = 0;
        if (expansion_move >= 0) {
            moves[n_moves] = expansion_move;
            move_p[n_moves] = expansion_player;
            n_moves++;
        }
        int32_t rp = rollout_start_player;
        for (int32_t i = 0; i < seq_len && n_moves < 256; i++) {
            moves[n_moves] = seq[i];
            move_p[n_moves] = rp;
            n_moves++;
            rp = (rp == 1) ? 2 : 1;
        }

        /* --- backprop: mover-view wins + RAVE from the to-move view --- */
        RaveNode *bn = node;
        while (bn != NULL) {
            bn->visits++;
            if (result == 3) { bn->wins += 0.5; bn->draws += 1; }
            else if (result == bn->mover) bn->wins += 1.0;
            /* AMAF is scored from the perspective of the player to move AT bn,
             * crediting only moves played by that player. */
            int32_t amaf_p = bn->player;
            double amaf_win = (result == 3) ? 0.5
                            : (result == amaf_p ? 1.0 : 0.0);
            /* AMAF is stored on each node in that node's own side-to-move frame.
             * GRAVE reads an ancestor ref with ref->player == node->player during
             * selection; writing child stats directly into ref during backprop
             * polluted ref with the opposite player's moves and blocked ref's update. */
            for (int32_t i = 0; i < n_moves; i++) {
                if (move_p[i] != amaf_p) continue;
                int32_t mv = moves[i];
                bn->amaf_v[mv]++;
                bn->amaf_w[mv] += amaf_win;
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
    for (int32_t ch = root->child; ch != -1; ch = arena[ch].next) {
        if (arena[ch].visits < min_visits) continue;
        int32_t m = arena[ch].move / 9, i = arena[ch].move % 9;
        int32_t wins_game = 0;
        if (sba_wins_micro(root->cells, m, i, root->player)) {
            int32_t saved = root->macro[m];
            root->macro[m] = root->player;
            wins_game = sba_macro_line(root->macro, root->player);
            root->macro[m] = saved;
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
