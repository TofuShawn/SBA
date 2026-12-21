/* Copyright (c) 2026 TofuShawn
 * SPDX-License-Identifier: GPL-3.0-or-later
 */
/*
 * sba_tree_common.h — the parts the UCT tree (sba_mcts.c) and the RAVE /
 * GRAVE tree (sba_rave.c) do identically.
 *
 * Both trees keep their own node struct, because RAVE carries four extra
 * per-node fields (GRAVE ref + stamp, AMAF visit/win arrays). Everything
 * else — the D4 table, the symmetry comparison, the UCT scale, the legal
 * mask, the state <-> node copy, the arena allocation — was byte-identical
 * in the two files, so a fix to one had to be remembered in the other.
 * Since D65 the C tree is the only search backend left, so that reminder
 * has no safety net any more.
 *
 * These take plain fields rather than a node pointer on purpose: no type
 * coupling, no shared struct, no ABI change. `static inline` keeps them
 * file-local so the export surface in sba_ultt.h stays exactly as it was
 * (tests/test_abi_contract.py pins that surface).
 */

#ifndef SBA_TREE_COMMON_H
#define SBA_TREE_COMMON_H

#include <limits.h>
#include <stdlib.h>

#include "sba_ultt.h"

/* The 8 D4 permutations, in cell-index form. One copy for both trees. */
static inline const int32_t (*sba_d4_table(void))[9] {
    static const int32_t D4[8][9] = {
        {0, 1, 2, 3, 4, 5, 6, 7, 8},
        {2, 5, 8, 1, 4, 7, 0, 3, 6},
        {8, 7, 6, 5, 4, 3, 2, 1, 0},
        {6, 3, 0, 7, 4, 1, 8, 5, 2},
        {6, 7, 8, 3, 4, 5, 0, 1, 2},
        {8, 5, 2, 7, 4, 1, 6, 3, 0},
        {2, 1, 0, 5, 4, 3, 8, 7, 6},
        {0, 3, 6, 1, 4, 7, 2, 5, 8},
    };
    return D4;
}

/* The options a backend uses when the caller passes NULL. Mirrors
 * ai.py's _CFG_DEFAULTS.: uct_c 1.4, dynamic_uct, heuristic rollouts,
 * the micro tablebase and symmetry all on, pattern rollout off. */
static inline const SbaSearchOpts *sba_default_opts(void) {
    static const SbaSearchOpts OPTS = {
        1.4, /* uct_c */
        1,   /* dynamic_uct */
        1,   /* rollout_heuristic */
        1,   /* micro_tablebase */
        1,   /* symmetry */
        0,   /* use_pattern */
    };
    return &OPTS;
}

/* Dynamic UCT annealing (ai.py _uct_scale):
 *   c * (0.6 + 0.4 * (1 - root_visits / iterations)) */
static inline double sba_uct_scale(double c, int32_t dynamic,
                                   double root_visits, int32_t iterations) {
    if (!dynamic) return c;
    double limit = iterations > 0 ? (double)iterations : 1.0;
    double ratio = root_visits / limit;
    if (ratio > 1.0) ratio = 1.0;
    return c * (0.6 + 0.4 * (1.0 - ratio));
}

/* Two resulting positions are equivalent iff some D4 transform maps one to
 * the other, including macro statuses, the forced next macro and the side
 * to move. Exact comparison (no hashing), so no collision risk — and the
 * dedup key is the RESULTING position, not the move's cell orbit: keying on
 * the orbit made the symmetry switch skip real wins (GRAVE missed a forced
 * win in 21/30 seeds before this). */
static inline int32_t sba_pos_equivalent(const int32_t *acells,
                                         const int32_t *amacro,
                                         int32_t aplayer, int32_t aactive,
                                         const int32_t *bcells,
                                         const int32_t *bmacro,
                                         int32_t bplayer, int32_t bactive) {
    if (aplayer != bplayer) return 0;
    const int32_t(*d4)[9] = sba_d4_table();
    for (int32_t t = 0; t < 8; t++) {
        const int32_t *p = d4[t];
        int32_t active_b = (bactive >= 0)
                               ? (bactive < SBA_N_MACROS ? p[bactive] : -2)
                               : -1;
        if (aactive != active_b) continue;
        int32_t ok = 1;
        for (int32_t m = 0; m < SBA_N_MACROS && ok; m++) {
            if (amacro[m] != bmacro[p[m]]) ok = 0;
        }
        for (int32_t m = 0; m < SBA_N_MACROS && ok; m++) {
            for (int32_t i = 0; i < 9 && ok; i++) {
                if (acells[m * 9 + i] != bcells[p[m] * 9 + p[i]]) ok = 0;
            }
        }
        if (ok) return 1;
    }
    return 0;
}

/* Bitmask of legal moves (81 bits over two words); empty on a finished
 * board, because expanding a terminal node is what makes searches wander. */
static inline void sba_legal_mask(uint64_t out[2], const int32_t *cells,
                                  const int32_t *macro, int32_t player,
                                  int32_t active) {
    SbaState st;
    for (int32_t i = 0; i < 81; i++) st.cells[i] = cells[i];
    for (int32_t m = 0; m < SBA_N_MACROS; m++) st.macro[m] = macro[m];
    st.player = player;
    st.active = active;
    out[0] = out[1] = 0;
    if (sba_result(&st) != 0) return;
    int32_t eff_active = (active >= 0 && active < SBA_N_MACROS && macro[active] == 0)
                             ? active : -1;
    for (int32_t m = 0; m < SBA_N_MACROS; m++) {
        if (eff_active >= 0 && m != eff_active) continue;
        if (macro[m] != 0) continue;
        for (int32_t i = 0; i < 9; i++) {
            if (cells[m * 9 + i] == 0) {
                int32_t b = m * 9 + i;
                if (b < 64) out[0] |= (uint64_t)1 << b;
                else out[1] |= (uint64_t)1 << (b - 64);
            }
        }
    }
}

static inline void sba_state_from_node(SbaState *st, const int32_t *cells,
                                       const int32_t *macro, int32_t player,
                                       int32_t active) {
    for (int32_t i = 0; i < 81; i++) st->cells[i] = cells[i];
    for (int32_t m = 0; m < SBA_N_MACROS; m++) st->macro[m] = macro[m];
    st->player = player;
    st->active = active;
}

static inline void sba_node_from_state(int32_t *cells, int32_t *macro,
                                       int32_t *player, int32_t *active,
                                       const SbaState *st) {
    for (int32_t i = 0; i < 81; i++) cells[i] = st->cells[i];
    for (int32_t m = 0; m < SBA_N_MACROS; m++) macro[m] = st->macro[m];
    *player = st->player;
    *active = st->active;
}

/* Allocate a tree arena of `cap` nodes, `node_size` bytes each. Returns 0
 * on success, -1 when calloc fails (callers free their own header). */
static inline int32_t sba_arena_init(void **arena, int32_t *cap_out,
                                     int32_t *n_out, int32_t cap,
                                     size_t node_size) {
    if (cap <= 0) return -1;
    void *a = calloc((size_t)cap, node_size);
    if (!a) return -1;
    *arena = a;
    *cap_out = cap;
    *n_out = 0;
    return 0;
}

#if defined(_MSC_VER)
#include <intrin.h>
#endif

static inline int32_t sba_popcount64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#elif defined(_MSC_VER) && defined(_M_X64)
    return (int32_t)__popcnt64(x);
#else
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    return (int32_t)((((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL)
                      * 0x0101010101010101ULL) >> 56);
#endif
}

static inline int32_t sba_ctz64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(x);
#elif defined(_MSC_VER) && defined(_M_X64)
    unsigned long idx;
    _BitScanForward64(&idx, x);
    return (int32_t)idx;
#else
    int32_t n = 0;
    while ((x & 1ULL) == 0ULL) { x >>= 1; n++; }
    return n;
#endif
}

/* Pop a uniformly random set bit from the 81-bit untried mask in ascending
 * bit-index order (preserves exact RNG and index parity with 0..80 scan). */
static inline int32_t sba_pop_random_untried(uint64_t untried[2],
                                             uint64_t *rng) {
    uint64_t un0 = untried[0], un1 = untried[1];
    int32_t c0 = sba_popcount64(un0);
    int32_t total = c0 + sba_popcount64(un1);
    if (total <= 0) return -1;
    int32_t pick = (int32_t)sba_rng_below(rng, (uint32_t)total);
    if (pick < c0) {
        uint64_t w = un0;
        for (int32_t k = 0; k < pick; k++) w &= w - 1;
        int32_t b = sba_ctz64(w);
        untried[0] = un0 & ~((uint64_t)1 << b);
        return b;
    } else {
        uint64_t w = un1;
        int32_t rem = pick - c0;
        for (int32_t k = 0; k < rem; k++) w &= w - 1;
        int32_t b = sba_ctz64(w);
        untried[1] = un1 & ~((uint64_t)1 << b);
        return 64 + b;
    }
}

#endif /* SBA_TREE_COMMON_H */
