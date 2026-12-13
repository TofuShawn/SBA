/* Copyright (c) 2026 TofuShawn
 * SPDX-License-Identifier: GPL-3.0-or-later
 */
#include "sba_ultt.h"

/* The Python rules reject moves on a decided board; the C kernels must
 * report the same verdict when handed one instead of playing on (otherwise
 * sba_macro_line() in the loop credits the side to move). */
static int32_t terminal_result(const int32_t *cells, const int32_t *macro) {
    SbaState st;
    for (int32_t i = 0; i < 81; i++) st.cells[i] = cells[i];
    for (int32_t m = 0; m < SBA_N_MACROS; m++) st.macro[m] = macro[m];
    st.player = 1;
    st.active = -1;
    return sba_result(&st);
}

static int32_t rollout_legal_list(const int32_t *cells, const int32_t *macro,
                                  int32_t active, int32_t *legal_m,
                                  int32_t *legal_i) {
    int32_t n_legal = 0;
    int32_t eff_active = (active >= 0 && active < SBA_N_MACROS
                          && macro[active] == 0)
                             ? active : -1;
    for (int32_t m = 0; m < SBA_N_MACROS; m++) {
        if (eff_active >= 0 && m != eff_active) continue;
        if (macro[m] != 0) continue;
        for (int32_t i = 0; i < 9; i++) {
            if (cells[m * 9 + i] == 0) {
                legal_m[n_legal] = m;
                legal_i[n_legal] = i;
                n_legal++;
            }
        }
    }
    return n_legal;
}

/*
 * cells : 81 ints, 0 empty / 1 X / 2 O
 * macro : 9 ints,  0 open / 1 X / 2 O / 3 full-draw
 * player: 1 X, 2 O — side to move at the rollout start
 * active: macro the mover is confined to, or -1 for any open macro
 * returns: 1 X wins, 2 O wins, 3 draw
 */
int32_t __stdcall sba_rollout(const int32_t *cells_in, const int32_t *macro_in,
                              int32_t player, int32_t active, uint64_t seed) {
    int32_t cells[81];
    int32_t macro[SBA_N_MACROS];
    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;

    for (int32_t i = 0; i < 81; i++) cells[i] = cells_in[i];
    for (int32_t i = 0; i < SBA_N_MACROS; i++) macro[i] = macro_in[i];
    {
        int32_t terminal = terminal_result(cells, macro);
        if (terminal) return terminal;  /* Python: no legal moves here */
    }

    for (;;) {
        /* collect legal (m, i) pairs — macro cells with macro[m] == 0 */
        int32_t legal_m[81], legal_i[81];
        int32_t n_legal = rollout_legal_list(cells, macro, active,
                                             legal_m, legal_i);
        if (n_legal == 0) return 3; /* defensive: no open macro -> draw */

        int32_t pick = -1;

        if (player >= 1 && player <= 2) {
            /* 1) immediate micro win for the mover */
            int32_t wins_m[81], wins_i[81];
            int32_t n_wins = 0;
            for (int32_t k = 0; k < n_legal; k++) {
                if (sba_wins_micro(cells, legal_m[k], legal_i[k], player)) {
                    wins_m[n_wins] = legal_m[k];
                    wins_i[n_wins] = legal_i[k];
                    n_wins++;
                }
            }
            if (n_wins > 0) {
                int32_t w = sba_rng_below(&rng, (uint32_t)n_wins);
                pick = wins_m[w] * 9 + wins_i[w];
            } else {
                /* 2) block the opponent's single immediate micro win */
                int32_t opp = player == 1 ? 2 : 1;
                int32_t threats_m[81], threats_i[81];
                int32_t n_threats = 0;
                for (int32_t k = 0; k < n_legal; k++) {
                    if (sba_wins_micro(cells, legal_m[k], legal_i[k], opp)) {
                        threats_m[n_threats] = legal_m[k];
                        threats_i[n_threats] = legal_i[k];
                        n_threats++;
                    }
                }
                if (n_threats == 1) {
                    pick = threats_m[0] * 9 + threats_i[0];
                } else {
                    /* multiple threats or none: uniform random legal */
                    int32_t r = sba_rng_below(&rng, (uint32_t)n_legal);
                    pick = legal_m[r] * 9 + legal_i[r];
                }
            }
        } else {
            pick = legal_m[0] * 9 + legal_i[0]; /* unreachable via Python */
        }

        int32_t m = pick / 9;
        int32_t i = pick % 9;

        /* apply */
        cells[m * 9 + i] = player;
        if (sba_wins_micro(cells, m, i, player)) {
            macro[m] = player;
        } else {
            int32_t full = 1;
            for (int32_t k = 0; k < 9; k++) {
                if (cells[m * 9 + k] == 0) { full = 0; break; }
            }
            if (full) macro[m] = 3;
        }

        /* terminal checks */
        if (sba_macro_line(macro, player)) return player;
        int32_t any_open = 0;
        for (int32_t k = 0; k < SBA_N_MACROS; k++) {
            if (macro[k] == 0) { any_open = 1; break; }
        }
        if (!any_open) return 3;

        /* route the opponent: the referenced macro if still open, else any */
        active = macro[i] == 0 ? i : -1;
        player = player == 1 ? 2 : 1;
    }
}

/* ---------------------------------------------------------------------------
 * Pattern rollout: a stronger policy with fork creation, safe routing
 * (never hand the opponent a macro where they can win immediately), blocking
 * and positional bias. Same signature and RNG contract as sba_rollout so the
 * two kernels can be A/B benched (c_rollout_pattern in config.toml).
 *
 * Policy, in order:
 *   0. a move that wins the GAME immediately (micro win completing the macro
 *      line) is played outright;
 *   1. otherwise an immediate micro win (claims a macro) at random;
 *   2. otherwise every remaining move is scored:
 *        +6 creates a fork (>=2 micro winning cells for us in that macro)
 *        +4 occupies a cell that was an opponent immediate win (block)
 *        +3 safe routing (the macro our cell points to gives the opponent
 *            no immediate win; free routing counts as safe only when the
 *            opponent has no immediate win anywhere)
 *        +1 center cell, +0.5 corner cell
 *      highest score wins, ties broken by the RNG.
 * ------------------------------------------------------------------------- */

static int32_t opp_win_in_macro(const int32_t *cells, int32_t m, int32_t opp) {
    for (int32_t i = 0; i < 9; i++) {
        if (cells[m * 9 + i] == 0 && sba_wins_micro(cells, m, i, opp)) return 1;
    }
    return 0;
}

/* count our immediate winning cells inside macro m for the CURRENT cells */
static int32_t my_win_cells(const int32_t *cells, int32_t m, int32_t player) {
    int32_t n = 0;
    for (int32_t i = 0; i < 9; i++) {
        if (cells[m * 9 + i] == 0 && sba_wins_micro(cells, m, i, player)) n++;
    }
    return n;
}

int32_t __stdcall sba_rollout_pattern(const int32_t *cells_in,
                                      const int32_t *macro_in,
                                      int32_t player, int32_t active,
                                      uint64_t seed) {
    int32_t cells[81];
    int32_t macro[SBA_N_MACROS];
    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;

    for (int32_t i = 0; i < 81; i++) cells[i] = cells_in[i];
    for (int32_t i = 0; i < SBA_N_MACROS; i++) macro[i] = macro_in[i];
    {
        int32_t terminal = terminal_result(cells, macro);
        if (terminal) return terminal;  /* Python: no legal moves here */
    }

    for (;;) {
        int32_t legal_m[81], legal_i[81];
        int32_t n_legal = rollout_legal_list(cells, macro, active,
                                             legal_m, legal_i);
        if (n_legal == 0) return 3;

        int32_t opp = player == 1 ? 2 : 1;
        int32_t pick = -1;

        /* tier 0: immediate game win; tier 1: plain micro win */
        /* game_win_i is not needed here: a completed macro line returns
         * the winner immediately instead of picking a move. */
        int32_t win_m = -1, win_i = -1, game_win_m = -1;
        for (int32_t k = 0; k < n_legal; k++) {
            int32_t m = legal_m[k], i = legal_i[k];
            if (!sba_wins_micro(cells, m, i, player)) continue;
            if (game_win_m < 0) {
                /* does claiming macro m complete the macro line? */
                int32_t saved = macro[m];
                macro[m] = player;  /* hypothetical claim */
                if (sba_macro_line(macro, player)) {
                    game_win_m = m;
                }
                macro[m] = saved;
            }
            if (win_m < 0) { win_m = m; win_i = i; }
        }
        if (game_win_m >= 0) return player;  /* ending now = this side wins */
        if (win_m >= 0) {
            pick = win_m * 9 + win_i;  /* a claimed macro is always strong */
        } else {
            /* tier 2: composite scoring (precompute opp immediate wins per open macro) */
            int32_t base_opp_win[SBA_N_MACROS];
            int32_t any_other_opp_win = 0;
            for (int32_t jm = 0; jm < SBA_N_MACROS; jm++) {
                base_opp_win[jm] = (macro[jm] == 0) ? opp_win_in_macro(cells, jm, opp) : 0;
                if (base_opp_win[jm]) any_other_opp_win++;
            }
            double best = -1.0;
            int32_t best_m[81], best_i[81];
            int32_t n_best = 0;
            for (int32_t k = 0; k < n_legal; k++) {
                int32_t m = legal_m[k], i = legal_i[k];
                double score = 0.0;
                int32_t blocks = sba_wins_micro(cells, m, i, opp);
                /* place, evaluate, undo */
                cells[m * 9 + i] = player;
                int32_t fork = (my_win_cells(cells, m, player) >= 2
                                && macro[m] == 0) ? 1 : 0;
                int32_t safe;
                if (macro[i] != 0) {
                    int32_t opp_in_m = blocks ? opp_win_in_macro(cells, m, opp) : base_opp_win[m];
                    int32_t total_opp = any_other_opp_win - base_opp_win[m] + opp_in_m;
                    safe = (total_opp == 0);
                } else if (i == m) {
                    safe = blocks ? !opp_win_in_macro(cells, m, opp) : !base_opp_win[m];
                } else {
                    safe = !base_opp_win[i];
                }
                cells[m * 9 + i] = 0;

                if (fork) score += 6.0;
                if (blocks) score += 4.0;
                if (safe) score += 3.0;
                if (i == 4) score += 1.0;
                else if (i == 0 || i == 2 || i == 6 || i == 8) score += 0.5;

                if (score > best + 1e-9) {
                    best = score;
                    n_best = 0;
                    best_m[n_best] = m;
                    best_i[n_best] = i;
                    n_best++;
                } else if (score > best - 1e-9) {
                    best_m[n_best] = m;
                    best_i[n_best] = i;
                    n_best++;
                }
            }
            int32_t r = sba_rng_below(&rng, (uint32_t)n_best);
            pick = best_m[r] * 9 + best_i[r];
        }

        int32_t m = pick / 9;
        int32_t i = pick % 9;

        cells[m * 9 + i] = player;
        if (sba_wins_micro(cells, m, i, player)) {
            macro[m] = player;
        } else {
            int32_t full = 1;
            for (int32_t k = 0; k < 9; k++) {
                if (cells[m * 9 + k] == 0) { full = 0; break; }
            }
            if (full) macro[m] = 3;
        }

        if (sba_macro_line(macro, player)) return player;
        int32_t any_open = 0;
        for (int32_t k = 0; k < SBA_N_MACROS; k++) {
            if (macro[k] == 0) { any_open = 1; break; }
        }
        if (!any_open) return 3;

        active = macro[i] == 0 ? i : -1;
        player = player == 1 ? 2 : 1;
    }
}

/* Trace variant: records every move so the RAVE/GRAVE backends can
 * maintain their AMAF statistics. The playout policy is driven by
 * SbaSearchOpts: uniform random when rollout_heuristic is off, otherwise the
 * plain heuristic or the pattern kernel (use_pattern). */
int32_t __stdcall sba_rollout_trace(const int32_t *cells_in,
                                    const int32_t *macro_in, int32_t player,
                                    int32_t active, uint64_t seed,
                                    int32_t *out_moves, int32_t *out_len,
                                    const SbaSearchOpts *opts) {
    int32_t cells[81];
    int32_t macro[SBA_N_MACROS];
    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
    int32_t use_pattern = opts ? opts->use_pattern : 0;
    int32_t random_policy = opts ? !opts->rollout_heuristic : 0;

    if (out_len) *out_len = 0;
    for (int32_t i = 0; i < 81; i++) cells[i] = cells_in[i];
    for (int32_t i = 0; i < SBA_N_MACROS; i++) macro[i] = macro_in[i];
    {
        int32_t terminal = terminal_result(cells, macro);
        if (terminal) return terminal;  /* Python: no legal moves here */
    }
    int32_t n_out = 0;

    for (;;) {
        int32_t legal_m[81], legal_i[81];
        int32_t n_legal = rollout_legal_list(cells, macro, active,
                                             legal_m, legal_i);
        if (n_legal == 0) break;

        int32_t pick;
        if (random_policy) {
            int32_t r = sba_rng_below(&rng, (uint32_t)n_legal);
            pick = legal_m[r] * 9 + legal_i[r];
        } else if (use_pattern) {
            /* policy, mirroring sba_rollout_pattern (tier 0/1/2) */
            int32_t opp = player == 1 ? 2 : 1;
            int32_t win_m = -1, win_i = -1, game_win_m = -1, game_win_i = -1;
            for (int32_t k = 0; k < n_legal; k++) {
                int32_t m = legal_m[k], i = legal_i[k];
                if (!sba_wins_micro(cells, m, i, player)) continue;
                if (game_win_m < 0) {
                    /* does claiming macro m complete the macro line? */
                    int32_t saved = macro[m];
                    macro[m] = player;  /* hypothetical claim */
                    if (sba_macro_line(macro, player)) {
                        game_win_m = m;
                        game_win_i = i;
                    }
                    macro[m] = saved;
                }
                if (win_m < 0) { win_m = m; win_i = i; }
            }
            if (game_win_m >= 0) {
                pick = game_win_m * 9 + game_win_i;  /* the line check below
                                                        ends the rollout here */
            } else if (win_m >= 0) {
                pick = win_m * 9 + win_i;  /* a claimed macro is always strong */
            } else {
                /* tier 2: composite scoring (precompute opp immediate wins) */
                int32_t base_opp_win[SBA_N_MACROS];
                int32_t any_other_opp_win = 0;
                for (int32_t jm = 0; jm < SBA_N_MACROS; jm++) {
                    base_opp_win[jm] = (macro[jm] == 0) ? opp_win_in_macro(cells, jm, opp) : 0;
                    if (base_opp_win[jm]) any_other_opp_win++;
                }
                double best = -1.0;
                int32_t best_m[81], best_i[81];
                int32_t n_best = 0;
                for (int32_t k = 0; k < n_legal; k++) {
                    int32_t m = legal_m[k], i = legal_i[k];
                    double score = 0.0;
                    int32_t blocks = sba_wins_micro(cells, m, i, opp);
                    /* place, evaluate, undo */
                    cells[m * 9 + i] = player;
                    int32_t fork = (my_win_cells(cells, m, player) >= 2
                                    && macro[m] == 0) ? 1 : 0;
                    int32_t safe;
                    if (macro[i] != 0) {
                        int32_t opp_in_m = blocks ? opp_win_in_macro(cells, m, opp) : base_opp_win[m];
                        int32_t total_opp = any_other_opp_win - base_opp_win[m] + opp_in_m;
                        safe = (total_opp == 0);
                    } else if (i == m) {
                        safe = blocks ? !opp_win_in_macro(cells, m, opp) : !base_opp_win[m];
                    } else {
                        safe = !base_opp_win[i];
                    }
                    cells[m * 9 + i] = 0;

                    if (fork) score += 6.0;
                    if (blocks) score += 4.0;
                    if (safe) score += 3.0;
                    if (i == 4) score += 1.0;
                    else if (i == 0 || i == 2 || i == 6 || i == 8) score += 0.5;

                    if (score > best + 1e-9) {
                        best = score;
                        best_m[0] = m;
                        best_i[0] = i;
                        n_best = 1;
                    } else if (score > best - 1e-9) {
                        best_m[n_best] = m;
                        best_i[n_best] = i;
                        n_best++;
                    }
                }
                int32_t r = sba_rng_below(&rng, (uint32_t)n_best);
                pick = best_m[r] * 9 + best_i[r];
            }
        } else {
            int32_t wins_m[81], wins_i[81], n_wins = 0;
            for (int32_t k = 0; k < n_legal; k++) {
                if (sba_wins_micro(cells, legal_m[k], legal_i[k], player)) {
                    wins_m[n_wins] = legal_m[k];
                    wins_i[n_wins] = legal_i[k];
                    n_wins++;
                }
            }
            if (n_wins > 0) {
                int32_t w = sba_rng_below(&rng, (uint32_t)n_wins);
                pick = wins_m[w] * 9 + wins_i[w];
            } else {
                int32_t opp = player == 1 ? 2 : 1;
                int32_t tm[81], ti[81], nt = 0;
                for (int32_t k = 0; k < n_legal; k++) {
                    if (sba_wins_micro(cells, legal_m[k], legal_i[k], opp)) {
                        tm[nt] = legal_m[k]; ti[nt] = legal_i[k]; nt++;
                    }
                }
                if (nt == 1) {
                    pick = tm[0] * 9 + ti[0];
                } else {
                    int32_t r = sba_rng_below(&rng, (uint32_t)n_legal);
                    pick = legal_m[r] * 9 + legal_i[r];
                }
            }
        }

        int32_t m = pick / 9, i = pick % 9;
        cells[m * 9 + i] = player;
        if (out_moves && n_out < 256) out_moves[n_out] = pick;
        n_out++;
        if (sba_wins_micro(cells, m, i, player)) {
            macro[m] = player;
        } else {
            int32_t full = 1;
            for (int32_t k = 0; k < 9; k++) {
                if (cells[m * 9 + k] == 0) { full = 0; break; }
            }
            if (full) macro[m] = 3;
        }
        if (sba_macro_line(macro, player)) {
            if (out_len) *out_len = n_out;
            return player;
        }
        int32_t any_open = 0;
        for (int32_t k = 0; k < SBA_N_MACROS; k++) {
            if (macro[k] == 0) { any_open = 1; break; }
        }
        if (!any_open) break;
        active = macro[i] == 0 ? i : -1;
        player = player == 1 ? 2 : 1;
    }
    if (out_len) *out_len = n_out;
    return 3;
}

/* ---------------------------------------------------------------------------
 * Uniform-random playout: rollout_heuristic = false. Same rules and
 * terminal bookkeeping as sba_rollout, but the move is drawn uniformly from
 * the legal list instead of preferring an immediate win / blocking a single
 * threat. Kept as a separate exported kernel so the ABI of the two benched
 * kernels stays untouched.
 * ------------------------------------------------------------------------- */
int32_t __stdcall sba_rollout_random(const int32_t *cells_in,
                                     const int32_t *macro_in, int32_t player,
                                     int32_t active, uint64_t seed) {
    int32_t cells[81];
    int32_t macro[SBA_N_MACROS];
    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;

    for (int32_t i = 0; i < 81; i++) cells[i] = cells_in[i];
    for (int32_t i = 0; i < SBA_N_MACROS; i++) macro[i] = macro_in[i];
    {
        int32_t terminal = terminal_result(cells, macro);
        if (terminal) return terminal;
    }

    for (;;) {
        int32_t legal_m[81], legal_i[81];
        int32_t n_legal = rollout_legal_list(cells, macro, active,
                                             legal_m, legal_i);
        if (n_legal == 0) return 3;

        int32_t r = (int32_t)sba_rng_below(&rng, (uint32_t)n_legal);
        int32_t m = legal_m[r], i = legal_i[r];
        cells[m * 9 + i] = player;
        if (sba_wins_micro(cells, m, i, player)) {
            macro[m] = player;
        } else {
            int32_t full = 1;
            for (int32_t k = 0; k < 9; k++) {
                if (cells[m * 9 + k] == 0) { full = 0; break; }
            }
            if (full) macro[m] = 3;
        }
        if (sba_macro_line(macro, player)) return player;
        int32_t any_open = 0;
        for (int32_t k = 0; k < SBA_N_MACROS; k++) {
            if (macro[k] == 0) { any_open = 1; break; }
        }
        if (!any_open) return 3;
        active = macro[i] == 0 ? i : -1;
        player = player == 1 ? 2 : 1;
    }
}
