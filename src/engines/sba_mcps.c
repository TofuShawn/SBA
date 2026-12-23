/* Copyright (c) 2026 TofuShawn
 * SPDX-License-Identifier: GPL-3.0-or-later
 */
/*
 * sba_mcps.c — Standalone Monte Carlo Permutation Search (MCPS) in C.
 *
 * Implements Cazenave (2025/2026) "Monte Carlo Permutation Search"
 * (arXiv:2510.06381): combines three value estimators at each selection step
 * using minimum-variance weighting with zero bias hyperparameter:
 *
 *   val(s, a) = (n * Q(s, a) + n_amaf * Q_amaf(sr, a) + n_perm * Q_perm(sr, a))
 *               / (n + n_amaf + n_perm)
 *
 * where:
 *   - Q(s, a)       is the direct Monte Carlo win rate of child a at node s,
 *   - Q_amaf(sr, a) is the GRAVE AMAF win rate from the nearest same-player
 *                   ancestor sr with visits >= MCPS_REF_THRESHOLD,
 *   - Q_perm(sr, a) is the frozen permutation prior computed via bitset
 *                   intersection over a cyclic sliding window of recent
 *                   playouts containing all move codes along root -> sr
 *                   (in any order) together with candidate move a.
 *
 * Uses the same 4-field tree header as SbaTree/RaveTree so sba_tree_free()
 * releases reused arenas cleanly without leaking; the cyclic playout window
 * is per-search and freed before returning.
 */

#include "sba_ultt.h"
#include "sba_tree_common.h"
#include "sba_bb_common.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>

/* Cazenave (2025/2026) MCPS reference threshold (rho = 30). */
#define MCPS_REF_THRESHOLD 30

/* Cyclic sliding window of recent playouts: 64 * 64 = 4096 playouts.
 * 162 move codes (2 players * 81 cells) * 64 * 8 B ~= 83 KB (fits in L2). */
#define MCPS_WIN_WORDS  64
#define MCPS_WIN_SIZE   (MCPS_WIN_WORDS * 64)
#define MCPS_MOVE_CODES 162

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
    int32_t perm_frozen;   /* 1 once permutation statistics are frozen here */
    int32_t amaf_v[81];    /* GRAVE AMAF visit counts (to-move view) */
    double amaf_w[81];     /* GRAVE AMAF win sums */
    int32_t perm_v[81];    /* frozen permutation visit counts (to-move view) */
    double perm_w[81];     /* frozen permutation win sums */
} McpsNode;

#define SBA_TREE_MAGIC_MCPS 0x534D4350u

/* Header layout matches SbaTree/RaveTree so sba_tree_free() works directly. */
typedef struct {
    McpsNode *arena;
    int32_t cap;
    int32_t n;
    uint32_t magic;
} McpsTree;

typedef struct {
    uint64_t move_bits[MCPS_MOVE_CODES][MCPS_WIN_WORDS];
    uint64_t win_bits[2][MCPS_WIN_WORDS]; /* [0]=X wins, [1]=O wins */
    uint64_t draw_bits[MCPS_WIN_WORDS];
    uint64_t valid_bits[MCPS_WIN_WORDS];
    int32_t count;        /* valid playouts in window (0..MCPS_WIN_SIZE) */
    int32_t cursor;       /* next cyclic slot (0..MCPS_WIN_SIZE - 1) */
    int32_t active_words; /* ceil(count / 64), 0..MCPS_WIN_WORDS */
    int32_t seq[256];
    int32_t p_moves[2][128];
    int32_t playout_codes[256];
} McpsWindow;

static McpsTree *mcps_tree_alloc(int32_t cap) {
    McpsTree *t = (McpsTree *)calloc(1, sizeof(McpsTree));
    if (!t) return NULL;
    if (sba_arena_init((void **)&t->arena, &t->cap, &t->n, cap,
                       sizeof(McpsNode)) != 0) {
        free(t);
        return NULL;
    }
    t->magic = SBA_TREE_MAGIC_MCPS;
    return t;
}

static int32_t mcps_copy_subtree(McpsTree *dst, const McpsTree *src,
                                 int32_t src_idx, int32_t dst_parent) {
    if (dst->n >= dst->cap) return -1;
    int32_t d = dst->n++;
    McpsNode *n = &dst->arena[d];
    const McpsNode *s = &src->arena[src_idx];
    *n = *s;
    n->parent = dst_parent;
    n->child = n->next = -1;
    /* Clear frozen permutation caches from the previous root's window so
     * reused nodes re-freeze from the new root's playout window. */
    n->perm_frozen = 0;
    memset(n->perm_v, 0, sizeof(n->perm_v));
    memset(n->perm_w, 0, sizeof(n->perm_w));
    for (int32_t ch = s->child; ch != -1; ch = src->arena[ch].next) {
        int32_t c = mcps_copy_subtree(dst, src, ch, d);
        if (c < 0) return -1;
        dst->arena[c].next = n->child;
        n->child = c;
    }
    return d;
}

/* Algorithm 2 (Cazenave 2025/2026): freeze permutation statistics at `node`
 * by intersecting the cyclic playout bitsets for all move codes on the path
 * from root to `node`, then evaluating each legal move at `node`. */
static void mcps_freeze_perm(McpsNode *node, const McpsNode *arena,
                             const McpsWindow *win) {
    node->perm_frozen = 1;
    int32_t aw = win->active_words;
    if (aw <= 0) return;

    /* Collect path move codes from `node` up to root. */
    int32_t path_codes[128];
    int32_t depth = 0;
    const McpsNode *cur = node;
    while (cur->parent >= 0 && depth < 128) {
        if (cur->move >= 0 && cur->move < 81 && cur->mover >= 1
            && cur->mover <= 2) {
            path_codes[depth++] = (cur->mover - 1) * 81 + cur->move;
        }
        cur = &arena[cur->parent];
    }
    /* At the root (depth == 0), AMAF already aggregates all root playouts;
     * skip freezing to avoid double-counting root's early playouts. */
    if (depth == 0) return;

    uint64_t mask[MCPS_WIN_WORDS];
    uint64_t any = 0;
    for (int32_t w = 0; w < aw; w++) {
        uint64_t v = win->valid_bits[w];
        for (int32_t k = 0; k < depth; k++) {
            v &= win->move_bits[path_codes[k]][w];
        }
        mask[w] = v;
        any |= v;
    }
    if (any == 0) return;

    uint64_t legal[2];
    sba_bb_legal_mask(legal, &node->bb, node->active);
    int32_t p = node->player - 1;
    int32_t base = p * 81;

    for (int32_t half = 0; half < 2; half++) {
        uint64_t bits = legal[half];
        int32_t offset = half * 64;
        while (bits != 0) {
            int32_t b = sba_ctz64(bits);
            bits &= bits - 1;
            int32_t mv = offset + b;
            int32_t code = base + mv;
            int32_t cnt = 0;
            int32_t wins = 0;
            int32_t draws = 0;
            for (int32_t w = 0; w < aw; w++) {
                uint64_t m = mask[w] & win->move_bits[code][w];
                if (m != 0) {
                    cnt += sba_popcount64(m);
                    wins += sba_popcount64(m & win->win_bits[p][w]);
                    draws += sba_popcount64(m & win->draw_bits[w]);
                }
            }
            node->perm_v[mv] = cnt;
            node->perm_w[mv] = (double)wins + 0.5 * (double)draws;
        }
    }
}

/* Record one completed playout (tree path + rollout moves) into the cyclic
 * sliding window. */
static inline void mcps_record_playout(McpsWindow *win, const int32_t *codes,
                                       int32_t n_codes, int32_t result) {
    int32_t slot = win->cursor;
    int32_t word = slot >> 6;
    uint64_t bit = (uint64_t)1 << (slot & 63);
    uint64_t clear_mask = ~bit;

    if (win->count == MCPS_WIN_SIZE) {
        /* Overwriting an older slot: clear its bit across all code bitsets. */
        for (int32_t c = 0; c < MCPS_MOVE_CODES; c++) {
            win->move_bits[c][word] &= clear_mask;
        }
        win->win_bits[0][word] &= clear_mask;
        win->win_bits[1][word] &= clear_mask;
        win->draw_bits[word] &= clear_mask;
    } else {
        win->count++;
        if (word + 1 > win->active_words) win->active_words = word + 1;
    }

    win->valid_bits[word] |= bit;
    if (result == 1) win->win_bits[0][word] |= bit;
    else if (result == 2) win->win_bits[1][word] |= bit;
    else if (result == 3) win->draw_bits[word] |= bit;

    for (int32_t i = 0; i < n_codes; i++) {
        int32_t c = codes[i];
        if (c >= 0 && c < MCPS_MOVE_CODES) {
            win->move_bits[c][word] |= bit;
        }
    }

    slot++;
    if (slot >= MCPS_WIN_SIZE) slot = 0;
    win->cursor = slot;
}

/* Minimum-variance 3-way MCPS selection score (Equation 1 of arXiv:2510.06381)
 * with light UCT exploration scaled by opts->uct_c so zero-visit / low-visit
 * lines stay well-explored on tactical Ultimate boards. */
static inline double mcps_child_score(const McpsNode *ch_node,
                                      const McpsNode *ref,
                                      const McpsNode *perm_ref,
                                      double scale, double log_n) {
    if (ch_node->visits == 0) return 1e300;
    int32_t mv = ch_node->move;
    double n = (double)ch_node->visits;
    double w = ch_node->wins;
    double an = (double)ref->amaf_v[mv];
    double aw = ref->amaf_w[mv];
    double pn = perm_ref ? (double)perm_ref->perm_v[mv] : 0.0;
    double pw = perm_ref ? perm_ref->perm_w[mv] : 0.0;

    double denom = n + an + pn;
    double val = denom > 0.0 ? (w + aw + pw) / denom : 1.0;
    return val + (scale * 0.15) * sqrt(log_n / n);
}

int32_t __stdcall sba_mcps_search(const int32_t *cells, const int32_t *macro,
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

    int64_t cap64 = (int64_t)iterations * 2 + 64;
    if (cap64 > 262144) cap64 = 262144;
    McpsTree *tree = mcps_tree_alloc((int32_t)cap64);
    if (!tree) return -2;
    McpsWindow *win = (McpsWindow *)calloc(1, sizeof(McpsWindow));
    if (!win) {
        sba_tree_free((SbaTreeHandle)tree);
        return -2;
    }

    McpsNode *arena = tree->arena;
    int32_t max_nodes = tree->cap;
    McpsNode *root = NULL;

    /* --- tree reuse: walk the prev root down the one differing cell --- */
    if (prev_tree != NULL) {
        const McpsTree *prev = (const McpsTree *)prev_tree;
        if (prev->magic == SBA_TREE_MAGIC_MCPS && prev->arena && prev->n > 0) {
            const McpsNode *par = prev->arena;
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
                int32_t new_root = mcps_copy_subtree(tree, prev, cur, -1);
                if (new_root >= 0 && (int64_t)tree->n + iterations + 8 <= max_nodes) {
                    root = &arena[new_root];
                    root->parent = -1;
                    root->move = -1;
                    root->mover = 0;
                } else {
                    memset(arena, 0, (size_t)tree->n * sizeof(McpsNode));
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
        if (sba_bb_result(&root->bb) != 0) break;
        /* --- selection: track closest same-player GRAVE & perm refs --- */
        McpsNode *node = root;
        const McpsNode *ref_by_player[3] = { NULL, NULL, NULL };
        const McpsNode *perm_ref_by_player[3] = { NULL, NULL, NULL };
        double scale = sba_uct_scale(opts->uct_c, opts->dynamic_uct,
                                     (double)root->visits, iterations);
        while (1) {
            int32_t p = node->player;
            if (ref_by_player[p] == NULL
                || node->visits >= MCPS_REF_THRESHOLD) {
                ref_by_player[p] = node;
            }
            if (!node->perm_frozen && node->visits >= MCPS_REF_THRESHOLD
                && win->count >= MCPS_REF_THRESHOLD) {
                mcps_freeze_perm(node, arena, win);
            }
            if (node->perm_frozen) {
                perm_ref_by_player[p] = node;
            }
            if ((node->untried[0] | node->untried[1]) != 0) break;
            if (node->child == -1) break;

            const McpsNode *ref = ref_by_player[p];
            const McpsNode *perm_ref = perm_ref_by_player[p];
            double log_n = log((double)(node->visits > 0 ? node->visits : 1));
            int32_t best = -1;
            double best_val = -1e300;
            for (int32_t ch = node->child; ch != -1; ch = arena[ch].next) {
                double val = mcps_child_score(&arena[ch], ref, perm_ref,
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

                McpsNode *child = &arena[tree->n++];
                child->parent = (int32_t)(node - arena);
                child->child = child->next = -1;
                child->move = idx;
                child->mover = node->player;
                child->visits = 0;
                child->wins = 0.0;
                child->draws = 0;
                child->perm_frozen = 0;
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
                    double val = mcps_child_score(&arena[ch], root, NULL,
                                                  scale, log_n);
                    if (val > best_val) { best_val = val; best = ch; }
                }
                if (best >= 0) node = &arena[best];
            }
        }

        /* --- rollout with trace (direct bitboard path) --- */
        int32_t *seq = win->seq;
        int32_t seq_len = 0;
        int32_t rollout_start_player = node->player;
        int32_t result = sba_bb_result(&node->bb);
        if (result == 0) {
            uint64_t rseed = sba_rng_next(&rng);
            result = sba_rollout_trace_bb(&node->bb, node->player, node->active,
                                          rseed, seq, &seq_len, opts);
        }

        /* Partition rollout moves by player (for AMAF) and collect all move
         * codes (tree + rollout) for the cyclic permutation window. */
        int32_t (*p_moves)[128] = win->p_moves;
        int32_t p_cnt[2] = { 0, 0 };
        int32_t *playout_codes = win->playout_codes;
        int32_t n_codes = 0;

        int32_t rp = rollout_start_player - 1;
        for (int32_t i = 0; i < seq_len; i++) {
            int32_t mv = seq[i];
            if (p_cnt[rp] < 128) p_moves[rp][p_cnt[rp]++] = mv;
            if (n_codes < 256) playout_codes[n_codes++] = rp * 81 + mv;
            rp ^= 1;
        }

        /* --- backprop: mover-view wins + to-move AMAF + tree path codes --- */
        double win_for[2];
        win_for[0] = (result == 3) ? 0.5 : (result == 1 ? 1.0 : 0.0);
        win_for[1] = (result == 3) ? 0.5 : (result == 2 ? 1.0 : 0.0);

        McpsNode *bn = node;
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
                if (n_codes < 256) playout_codes[n_codes++] = mp * 81 + bn->move;
            }
            bn = bn->parent >= 0 ? &arena[bn->parent] : NULL;
        }

        mcps_record_playout(win, playout_codes, n_codes, result);
    }

    free(win);

    /* --- best move (parity with sba_mcts.c / sba_rave.c) --- */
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
    }
    return 0;
}
