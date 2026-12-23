/* Copyright (c) 2026 TofuShawn
 * SPDX-License-Identifier: GPL-3.0-or-later
 */
/*
 * sba_rollout.c — bitboard + 512-entry LUT rollout kernels for Ultimate
 * Tic-Tac-Toe.
 *
 * Internal `*_bb` entry points accept a pre-packed 40-byte `SbaBB` directly
 * from `sba_mcts.c` / `sba_rave.c` to avoid per-iteration conversion from
 * `int32_t cells[81]`. Public `__stdcall` exports preserve exact ABI and
 * RNG/move-selection parity with the reference rules.
 */
#include "sba_ultt.h"
#include "sba_bb_common.h"

/* Pick the `r`-th legal move across `macros` in ascending (m, i) order. */
static inline int32_t bb_pick_legal_nth(const SbaBB *b, uint16_t macros,
                                        int32_t r) {
    uint16_t om = macros;
    while (om) {
        int32_t m = sba_bb_ctz16(om);
        om &= (uint16_t)(om - 1u);
        uint16_t emp = (uint16_t)(~(b->p[0][m] | b->p[1][m]) & SBA_FULL9);
        int32_t cnt = SBA_LUT_POPCOUNT9[emp];
        if (r < cnt) {
            return m * 9 + sba_bb_nth_bit9(emp, r);
        }
        r -= cnt;
    }
    return -1;
}

/* Heuristic move selector shared by sba_rollout and sba_rollout_trace:
 *   1) random immediate micro win for `cur`, else
 *   2) unique block of opponent's immediate micro win, else
 *   3) uniform random legal move.
 * Returns -1 when no legal move exists. */
static inline int32_t bb_select_heuristic(const SbaBB *b, uint16_t macros,
                                          int32_t cur, uint64_t *rng) {
    int32_t opp = cur ^ 1;
    int32_t n_legal = 0;
    int32_t n_wins = 0;
    uint16_t win_masks[9];
    uint16_t win_macros = 0;

    uint16_t om = macros;
    while (om) {
        int32_t m = sba_bb_ctz16(om);
        om &= (uint16_t)(om - 1u);
        uint16_t emp = (uint16_t)(~(b->p[0][m] | b->p[1][m]) & SBA_FULL9);
        n_legal += SBA_LUT_POPCOUNT9[emp];
        uint16_t w = (uint16_t)(emp & SBA_LUT_WIN_CELLS[b->p[cur][m]]);
        if (w) {
            win_masks[m] = w;
            win_macros |= (uint16_t)(1u << m);
            n_wins += SBA_LUT_POPCOUNT9[w];
        }
    }
    if (n_legal == 0) return -1;

    if (n_wins > 0) {
        int32_t r = (int32_t)sba_rng_below(rng, (uint32_t)n_wins);
        uint16_t wm = win_macros;
        while (wm) {
            int32_t m = sba_bb_ctz16(wm);
            wm &= (uint16_t)(wm - 1u);
            uint16_t w = win_masks[m];
            int32_t cnt = SBA_LUT_POPCOUNT9[w];
            if (r < cnt) return m * 9 + sba_bb_nth_bit9(w, r);
            r -= cnt;
        }
    }

    /* 2) block the opponent's single immediate micro win */
    int32_t n_threats = 0;
    int32_t threat_pick = -1;
    om = macros;
    while (om) {
        int32_t m = sba_bb_ctz16(om);
        om &= (uint16_t)(om - 1u);
        uint16_t emp = (uint16_t)(~(b->p[0][m] | b->p[1][m]) & SBA_FULL9);
        uint16_t t = (uint16_t)(emp & SBA_LUT_WIN_CELLS[b->p[opp][m]]);
        if (t) {
            n_threats += SBA_LUT_POPCOUNT9[t];
            if (n_threats > 1) break;
            threat_pick = m * 9 + sba_bb_ctz16(t);
        }
    }
    if (n_threats == 1) return threat_pick;

    int32_t r = (int32_t)sba_rng_below(rng, (uint32_t)n_legal);
    return bb_pick_legal_nth(b, macros, r);
}

/* Game-aware tactical pattern move selector shared by sba_rollout_pattern
 * and sba_rollout_trace.
 *
 * Extends bb_select_heuristic with macro-level tactical awareness while
 * preserving uniform rollout diversity (avoiding deterministic positional
 * argmax collapse that degrades MCTS value estimates):
 *   1) Immediate game win (100% forced).
 *   2) Immediate micro win (preferring micro wins that do not hand the
 *      opponent an immediate game win; ties broken uniformly).
 *   3) Block opponent's immediate game-winning micro (100% forced).
 *   4) Block opponent's unique immediate micro win (100% forced).
 *   5) Avoid sending the opponent to a macro where they have an immediate
 *      game win (when opponent has any macro-level win threat), otherwise
 *      uniform random legal move. */
static inline int32_t bb_select_pattern(const SbaBB *b, uint16_t macros,
                                        int32_t cur, uint64_t *rng,
                                        int32_t *is_game_win) {
    int32_t opp = cur ^ 1;
    uint16_t my_macro_wins = (uint16_t)(b->macro_open
                                        & SBA_LUT_WIN_CELLS[b->macro_won[cur]]);
    uint16_t opp_macro_wins = (uint16_t)(b->macro_open
                                         & SBA_LUT_WIN_CELLS[b->macro_won[opp]]);
    *is_game_win = 0;

    int32_t n_legal = 0;
    int32_t win_picks[81];
    int32_t n_wins = 0;

    uint16_t om = macros;
    while (om) {
        int32_t m = sba_bb_ctz16(om);
        om &= (uint16_t)(om - 1u);
        uint16_t emp = (uint16_t)(~(b->p[0][m] | b->p[1][m]) & SBA_FULL9);
        n_legal += SBA_LUT_POPCOUNT9[emp];
        uint16_t w = (uint16_t)(emp & SBA_LUT_WIN_CELLS[b->p[cur][m]]);
        if (w) {
            if ((my_macro_wins >> m) & 1u) {
                *is_game_win = 1;
                return m * 9 + sba_bb_ctz16(w);
            }
            while (w) {
                int32_t i = sba_bb_ctz16(w);
                w &= (uint16_t)(w - 1u);
                win_picks[n_wins++] = m * 9 + i;
            }
        }
    }
    if (n_legal == 0) return -1;

    /* Compute opponent fatal game-winning macros only when opp has a macro
     * 2-in-a-row threat (zero extra work for the first ~60% of every game). */
    uint16_t opp_fatal_macros = 0;
    uint16_t opp_fatal_cells[9];
    if (opp_macro_wins) {
        uint16_t fm = opp_macro_wins;
        while (fm) {
            int32_t jm = sba_bb_ctz16(fm);
            fm &= (uint16_t)(fm - 1u);
            uint16_t emp_jm = (uint16_t)(~(b->p[0][jm] | b->p[1][jm]) & SBA_FULL9);
            uint16_t ow = (uint16_t)(emp_jm & SBA_LUT_WIN_CELLS[b->p[opp][jm]]);
            opp_fatal_cells[jm] = ow;
            if (ow) opp_fatal_macros |= (uint16_t)(1u << jm);
        }
    }

    if (n_wins > 0) {
        if (!opp_fatal_macros) {
            return win_picks[sba_rng_below(rng, (uint32_t)n_wins)];
        }
        int32_t safe_wins[81];
        int32_t n_safe = 0;
        for (int32_t k = 0; k < n_wins; k++) {
            int32_t m = win_picks[k] / 9;
            int32_t i = win_picks[k] % 9;
            uint16_t mbit = (uint16_t)(1u << m);
            uint16_t next_open = (uint16_t)(b->macro_open & ~mbit);
            uint16_t rem_fatal = (uint16_t)(opp_fatal_macros & ~mbit);
            int32_t gives_free = ((next_open >> i) & 1u) == 0;
            int32_t fatal = gives_free ? (rem_fatal != 0)
                                       : (((rem_fatal >> i) & 1u) != 0);
            if (!fatal) safe_wins[n_safe++] = win_picks[k];
        }
        if (n_safe > 0) {
            return safe_wins[sba_rng_below(rng, (uint32_t)n_safe)];
        }
        return win_picks[sba_rng_below(rng, (uint32_t)n_wins)];
    }

    /* 3) Block opponent's game-winning micro, or unique micro threat. */
    int32_t n_threats = 0;
    int32_t threat_pick = -1;
    int32_t crit_picks[81];
    int32_t n_crit = 0;
    om = macros;
    while (om) {
        int32_t m = sba_bb_ctz16(om);
        om &= (uint16_t)(om - 1u);
        uint16_t emp = (uint16_t)(~(b->p[0][m] | b->p[1][m]) & SBA_FULL9);
        uint16_t t = (uint16_t)(emp & SBA_LUT_WIN_CELLS[b->p[opp][m]]);
        if (t) {
            if ((opp_macro_wins >> m) & 1u) {
                uint16_t tt = t;
                while (tt) {
                    int32_t i = sba_bb_ctz16(tt);
                    tt &= (uint16_t)(tt - 1u);
                    crit_picks[n_crit++] = m * 9 + i;
                }
            }
            n_threats += SBA_LUT_POPCOUNT9[t];
            if (n_threats == 1) threat_pick = m * 9 + sba_bb_ctz16(t);
        }
    }
    if (n_crit > 0) return crit_picks[sba_rng_below(rng, (uint32_t)n_crit)];
    if (n_threats == 1) return threat_pick;

    /* 4) If opponent has no fatal game-win threat, uniform random legal move. */
    if (!opp_fatal_macros) {
        int32_t r = (int32_t)sba_rng_below(rng, (uint32_t)n_legal);
        return bb_pick_legal_nth(b, macros, r);
    }

    /* 5) Filter out moves that send opponent to an immediate game win. */
    int32_t safe_picks[81];
    int32_t n_safe = 0;
    om = macros;
    while (om) {
        int32_t m = sba_bb_ctz16(om);
        uint16_t mbit = (uint16_t)(1u << m);
        om &= (uint16_t)(om - 1u);
        uint16_t emp = (uint16_t)(~(b->p[0][m] | b->p[1][m]) & SBA_FULL9);
        uint16_t other_fatal = (uint16_t)(opp_fatal_macros & ~mbit);
        uint16_t m_fatal_cells = ((opp_fatal_macros >> m) & 1u)
                                     ? opp_fatal_cells[m] : 0u;
        uint16_t e = emp;
        while (e) {
            int32_t i = sba_bb_ctz16(e);
            uint16_t bit = (uint16_t)(1u << i);
            e &= (uint16_t)(e - 1u);
            uint16_t new_emp = (uint16_t)(emp ^ bit);
            uint16_t next_open = (new_emp == 0u)
                                     ? (uint16_t)(b->macro_open & ~mbit)
                                     : b->macro_open;
            int32_t gives_free = ((next_open >> i) & 1u) == 0;
            int32_t opp_m_still_fatal = (new_emp != 0u)
                                        && ((m_fatal_cells & (uint16_t)~bit) != 0u);
            int32_t fatal;
            if (gives_free) {
                fatal = (other_fatal != 0u) || opp_m_still_fatal;
            } else if (i == m) {
                fatal = opp_m_still_fatal;
            } else {
                fatal = ((opp_fatal_macros >> i) & 1u) != 0;
            }
            if (!fatal) safe_picks[n_safe++] = m * 9 + i;
        }
    }
    if (n_safe > 0) {
        return safe_picks[sba_rng_below(rng, (uint32_t)n_safe)];
    }
    int32_t r = (int32_t)sba_rng_below(rng, (uint32_t)n_legal);
    return bb_pick_legal_nth(b, macros, r);
}

int32_t sba_rollout_bb(const SbaBB *bb_in, int32_t player, int32_t active,
                       uint64_t seed) {
    SbaBB b = *bb_in;
    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
    if (player != 1 && player != 2) return -2;
    int32_t terminal = sba_bb_result(&b);
    if (terminal) return terminal;
    int32_t cur = (player == 1) ? 0 : 1;
    for (;;) {
        uint16_t macros = sba_bb_active_macros(&b, active);
        int32_t pick = bb_select_heuristic(&b, macros, cur, &rng);
        if (pick < 0) return 3;

        int32_t done = sba_bb_apply(&b, pick / 9, pick % 9, cur, &active);
        if (done) return done;
        cur ^= 1;
    }
}

int32_t sba_rollout_pattern_bb(const SbaBB *bb_in, int32_t player,
                               int32_t active, uint64_t seed) {
    SbaBB b = *bb_in;
    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
    if (player != 1 && player != 2) return -2;
    int32_t terminal = sba_bb_result(&b);
    if (terminal) return terminal;
    int32_t cur = (player == 2) ? 1 : 0;
    for (;;) {
        uint16_t macros = sba_bb_active_macros(&b, active);
        int32_t is_game_win = 0;
        int32_t pick = bb_select_pattern(&b, macros, cur, &rng, &is_game_win);
        if (pick < 0) return 3;
        if (is_game_win) return cur + 1;

        int32_t done = sba_bb_apply(&b, pick / 9, pick % 9, cur, &active);
        if (done) return done;
        cur ^= 1;
    }
}

int32_t sba_rollout_trace_bb(const SbaBB *bb_in, int32_t player, int32_t active,
                             uint64_t seed, int32_t *out_moves,
                             int32_t *out_len, const SbaSearchOpts *opts) {
    SbaBB b = *bb_in;
    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
    int32_t use_pattern = opts ? opts->use_pattern : 0;
    int32_t random_policy = opts ? !opts->rollout_heuristic : 0;

    if (out_len) *out_len = 0;
    if (player != 1 && player != 2) return -2;
    int32_t terminal = sba_bb_result(&b);
    if (terminal) return terminal;
    int32_t cur = (player == 2) ? 1 : 0;
    int32_t n_out = 0;

    for (;;) {
        uint16_t macros = sba_bb_active_macros(&b, active);
        int32_t pick;
        if (random_policy) {
            int32_t n_legal = 0;
            uint16_t om = macros;
            while (om) {
                int32_t m = sba_bb_ctz16(om);
                om &= (uint16_t)(om - 1u);
                n_legal += SBA_LUT_POPCOUNT9[~(b.p[0][m] | b.p[1][m]) & SBA_FULL9];
            }
            if (n_legal == 0) break;
            int32_t r = (int32_t)sba_rng_below(&rng, (uint32_t)n_legal);
            pick = bb_pick_legal_nth(&b, macros, r);
        } else if (use_pattern) {
            int32_t is_game_win = 0;
            pick = bb_select_pattern(&b, macros, cur, &rng, &is_game_win);
        } else {
            pick = bb_select_heuristic(&b, macros, cur, &rng);
        }
        if (pick < 0) break;

        if (n_out < 256) {
            if (out_moves) out_moves[n_out] = pick;
            n_out++;
        }

        int32_t done = sba_bb_apply(&b, pick / 9, pick % 9, cur, &active);
        if (done) {
            if (out_len) *out_len = n_out;
            return done;
        }
        cur ^= 1;
    }
    if (out_len) *out_len = n_out;
    return 3;
}

int32_t sba_rollout_random_bb(const SbaBB *bb_in, int32_t player,
                              int32_t active, uint64_t seed) {
    SbaBB b = *bb_in;
    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
    if (player != 1 && player != 2) return -2;
    int32_t terminal = sba_bb_result(&b);
    if (terminal) return terminal;
    int32_t cur = (player == 2) ? 1 : 0;
    for (;;) {
        uint16_t macros = sba_bb_active_macros(&b, active);
        int32_t n_legal = 0;
        uint16_t om = macros;
        while (om) {
            int32_t m = sba_bb_ctz16(om);
            om &= (uint16_t)(om - 1u);
            n_legal += SBA_LUT_POPCOUNT9[~(b.p[0][m] | b.p[1][m]) & SBA_FULL9];
        }
        if (n_legal == 0) return 3;

        int32_t r = (int32_t)sba_rng_below(&rng, (uint32_t)n_legal);
        int32_t pick = bb_pick_legal_nth(&b, macros, r);
        int32_t done = sba_bb_apply(&b, pick / 9, pick % 9, cur, &active);
        if (done) return done;
        cur ^= 1;
    }
}

/* Public __stdcall exports (ABI pinned in sba_ultt.h). */
int32_t __stdcall sba_rollout(const int32_t *cells_in, const int32_t *macro_in,
                              int32_t player, int32_t active, uint64_t seed) {
    if (!cells_in || !macro_in) return -2;
    if (player != 1 && player != 2) return -2;
    SbaBB b;
    int32_t terminal = sba_bb_init(&b, cells_in, macro_in);
    if (terminal) return terminal;
    return sba_rollout_bb(&b, player, active, seed);
}

int32_t __stdcall sba_rollout_pattern(const int32_t *cells_in,
                                      const int32_t *macro_in,
                                      int32_t player, int32_t active,
                                      uint64_t seed) {
    if (!cells_in || !macro_in) return -2;
    if (player != 1 && player != 2) return -2;
    SbaBB b;
    int32_t terminal = sba_bb_init(&b, cells_in, macro_in);
    if (terminal) return terminal;
    return sba_rollout_pattern_bb(&b, player, active, seed);
}

int32_t __stdcall sba_rollout_trace(const int32_t *cells_in,
                                    const int32_t *macro_in, int32_t player,
                                    int32_t active, uint64_t seed,
                                    int32_t *out_moves, int32_t *out_len,
                                    const SbaSearchOpts *opts) {
    if (out_len) *out_len = 0;
    if (!cells_in || !macro_in) return -2;
    if (player != 1 && player != 2) return -2;
    SbaBB b;
    int32_t terminal = sba_bb_init(&b, cells_in, macro_in);
    if (terminal) return terminal;
    return sba_rollout_trace_bb(&b, player, active, seed, out_moves, out_len, opts);
}

int32_t __stdcall sba_rollout_random(const int32_t *cells_in,
                                     const int32_t *macro_in, int32_t player,
                                     int32_t active, uint64_t seed) {
    if (!cells_in || !macro_in) return -2;
    if (player != 1 && player != 2) return -2;
    SbaBB b;
    int32_t terminal = sba_bb_init(&b, cells_in, macro_in);
    if (terminal) return terminal;
    return sba_rollout_random_bb(&b, player, active, seed);
}
