/* Copyright (c) 2026 TofuShawn
 * SPDX-License-Identifier: GPL-3.0-or-later
 */
/*
 * sba_minimax.c — Minimax family backends in C:
 *   - sba_minimax_normal : full alpha-beta solve of 3x3 (negamax form)
 *   - sba_minimax_ultimate : depth-limited alpha-beta with the heuristic
 *     eval (fork / threat / occupancy / macro-pair terms) plus the exact
 *     micro tablebase, matching ai.py's eval_ultimate when the switch is on
 *   - sba_flat_mcts : root-level independent playouts per legal move
 *   - sba_minimax_pro : negamax + TT + killers + LMR + ID + aspiration
 *
 * All Ultimate search paths run on the compact 40-byte SbaBB bitboard and
 * shared 512-entry lookup tables from sba_bb_common.h while preserving the
 * exact public C ABI in sba_ultt.h and bit-for-bit move/score parity.
 */

#include "sba_bb_common.h"
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Wall-clock milliseconds on Windows (mingw clock() is wall time at 1 ms
 * granularity); CPU time on POSIX hosts — fine for the time cap, which the
 * Linux CI leg only exercises at shallow depths. clock() deliberately
 * replaces clock_gettime: winpthreads would become a dynamic DLL dependency
 * that plain installs cannot resolve. */
static double pro_elapsed_ms(clock_t t0) {
    return (double)(clock() - t0) * 1000.0 / (double)CLOCKS_PER_SEC;
}

/* ------------------------------------------------------------------ */
/* Exact 3x3 micro tablebase (mirrors ai.py build_tablebase)            */
/* ------------------------------------------------------------------ */
#define TB_SIZE 19683   /* 3^9 */
static int8_t g_tb[TB_SIZE];
static uint16_t g_tb_pow3[512];
/* was a plain int32_t — two threads running their first search at once
 * could both pass the ready check and wipe the table under each other
 * (C11 UB + a cache wipe). The atomic CAS below makes init single-shot even
 * without a mutex; the DLL-load-time sba_minimax_tb_init() call keeps the
 * race window out of the search hot path entirely. */
static atomic_int g_tb_ready = 0;

static int32_t tb_key(const int32_t *c) {
    int32_t k = 0;
    for (int32_t i = 0; i < 9; i++)
        k = k * 3 + (c[i] == 1 ? 1 : (c[i] == 2 ? 2 : 0));
    return k;
}

static inline int32_t tb_key_bb(uint16_t x, uint16_t o) {
    return (int32_t)g_tb_pow3[x] + 2 * (int32_t)g_tb_pow3[o];
}

static int32_t tb_winner(const int32_t *c) {
    for (int32_t l = 0; l < 8; l++) {
        const int32_t *ln = SBA_LINES[l];
        if (c[ln[0]] != 0 && c[ln[0]] == c[ln[1]] && c[ln[0]] == c[ln[2]])
            return c[ln[0]];
    }
    return 0;
}

static int32_t tb_solve(int32_t *c, int32_t cur) {
    int32_t k = tb_key(c);
    if (g_tb[k] != 127) return g_tb[k];
    int32_t w = tb_winner(c);
    if (w) { g_tb[k] = (int8_t)(w == cur ? 1 : -1); return g_tb[k]; }
    int32_t any = 0;
    for (int32_t i = 0; i < 9; i++) if (c[i] == 0) any = 1;
    if (!any) { g_tb[k] = 0; return 0; }
    int32_t best = -1;
    for (int32_t i = 0; i < 9; i++) {
        if (c[i] != 0) continue;
        c[i] = cur;
        int32_t v = -tb_solve(c, cur == 1 ? 2 : 1);
        c[i] = 0;
        if (v > best) best = v;
    }
    g_tb[k] = (int8_t)best;
    return best;
}

static void tb_init(void) {
    /* single-shot init: 0 = uninit, 1 = building, 2 = ready.
     * Any concurrent caller waits until state reaches 2 so it never
     * observes a partially populated g_tb. */
    if (atomic_load(&g_tb_ready) == 2) return;
    int expected = 0;
    if (atomic_compare_exchange_strong(&g_tb_ready, &expected, 1)) {
        static const uint16_t POW3[9] = {
            6561, 2187, 729, 243, 81, 27, 9, 3, 1
        };
        for (int32_t mask = 0; mask < 512; mask++) {
            uint16_t acc = 0;
            for (int32_t i = 0; i < 9; i++) {
                if ((mask >> i) & 1) acc = (uint16_t)(acc + POW3[i]);
            }
            g_tb_pow3[mask] = acc;
        }
        for (int32_t i = 0; i < TB_SIZE; i++) g_tb[i] = 127;
        int32_t c[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        tb_solve(c, 1);
        atomic_store(&g_tb_ready, 2);
        return;
    }
    while (atomic_load(&g_tb_ready) != 2) {
        /* spin briefly until the initializer publishes g_tb */
    }
}

/* export: cengine._load calls this once right after binding, so the
 * lazy eval_ultt_bb() call below stays a no-op fallback on the hot path. */
int32_t __stdcall sba_minimax_tb_init(void) {
    tb_init();
    return atomic_load(&g_tb_ready) == 2 ? 1 : 0;
}

/* ------------------------------------------------------------------ */
/* 3x3 normal board: 9 cells, 1 X / 2 O / 0 empty                      */
/* ------------------------------------------------------------------ */

static int32_t negamax_normal_bb(uint16_t my, uint16_t op, int32_t alpha,
                                 int32_t beta) {
    if (SBA_LUT_IS_WIN[op]) return -10;   /* previous mover just won */
    uint16_t emp = (uint16_t)(~(my | op) & SBA_FULL9);
    if (emp == 0) return 0;

    int32_t best = -100;
    while (emp) {
        int32_t i = sba_bb_ctz16(emp);
        emp &= (uint16_t)(emp - 1u);
        int32_t v = -negamax_normal_bb(op, (uint16_t)(my | (1u << i)),
                                       -beta, -alpha);
        if (v > best) best = v;
        if (v > alpha) alpha = v;
        if (alpha >= beta) break;
    }
    return best;
}

int32_t __stdcall sba_minimax_normal(const int32_t *board9, int32_t player,
                                     int32_t *out_best, double *out_score) {
    if (!board9) {
        if (out_best) *out_best = -1;
        if (out_score) *out_score = 0.0;
        return -1;
    }
    if (player != 1 && player != 2) {
        if (out_best) *out_best = -1;
        if (out_score) *out_score = 0.0;
        return -2;
    }
    uint16_t x = 0, o = 0;
    for (int32_t i = 0; i < 9; i++) {
        if (board9[i] == 1) x |= (uint16_t)(1u << i);
        else if (board9[i] == 2) o |= (uint16_t)(1u << i);
    }
    if (SBA_LUT_IS_WIN[x] || SBA_LUT_IS_WIN[o] || (((x | o) & SBA_FULL9) == SBA_FULL9)) {
        if (out_best) *out_best = -1;
        if (out_score) *out_score = 0.0;
        return 0;
    }
    uint16_t my = (player == 1) ? x : o;
    uint16_t op = (player == 1) ? o : x;
    uint16_t occ = (uint16_t)(my | op);
    /* center first, then corners/edges — matches the Python tie-break order */
    static const int32_t ORDER[9] = {4, 0, 2, 6, 8, 1, 3, 5, 7};
    int32_t best_score = -1000;
    int32_t best_move = -1;
    for (int32_t k = 0; k < 9; k++) {
        int32_t i = ORDER[k];
        if ((occ >> i) & 1u) continue;
        uint16_t my2 = (uint16_t)(my | (1u << i));
        int32_t v;
        if (SBA_LUT_IS_WIN[my2]) v = 10;
        else v = -negamax_normal_bb(op, my2, -1000, 1000);
        if (v > best_score) {
            best_score = v;
            best_move = i;
        }
    }
    if (out_best) *out_best = best_move;
    if (out_score) *out_score = (double)best_score;
    return 0;
}

/* ------------------------------------------------------------------ */
/* Ultimate: bitboard heuristic eval + alpha-beta                      */
/* ------------------------------------------------------------------ */

/* Positional macro weights: center sits on 4 macro lines, corners on 3,
 * edges on 2. */
static const double MACRO_WIN_W[9] = {
    1080.0, 920.0, 1080.0,
     920.0, 1220.0, 920.0,
    1080.0, 920.0, 1080.0
};
#define SBA_CORNER_MASK 0x145u /* bits 0, 2, 6, 8 */

/* Heuristic score from `player`'s perspective with live-line awareness and
 * active-board tempo. Uses O(1) bitboard LUT lookups (zero 8-line micro scan). */
static double eval_ultt_bb(const SbaBB *bb, int32_t player, int32_t to_move,
                           int32_t active, int32_t use_tb) {
    int32_t me = player - 1;
    int32_t op = me ^ 1;
    if (use_tb) tb_init();

    uint16_t mw_me = bb->macro_won[me];
    uint16_t mw_op = bb->macro_won[op];
    uint16_t mopen = bb->macro_open;
    uint16_t alive_me_mask = (uint16_t)(mw_me | mopen);
    uint16_t alive_op_mask = (uint16_t)(mw_op | mopen);
    double score = 0.0;

    /* 1. Positional macro ownership */
    uint16_t w = mw_me;
    while (w) {
        int32_t m = sba_bb_ctz16(w);
        w &= (uint16_t)(w - 1u);
        score += MACRO_WIN_W[m];
    }
    w = mw_op;
    while (w) {
        int32_t m = sba_bb_ctz16(w);
        w &= (uint16_t)(w - 1u);
        score -= MACRO_WIN_W[m];
    }

    /* 2. Live macro lines: score 2-in-a-row threats, 1-in-a-row alignment,
     * macro forks, and compute per-open-macro live-line importance. */
    int32_t mth_me = 0, mth_op = 0;
    uint8_t live_cnt[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    uint16_t crit_mask = 0u;
    for (int32_t l = 0; l < 8; l++) {
        uint16_t lm = SBA_LINE_MASKS[l];
        int32_t me_alive = ((alive_me_mask & lm) == lm);
        int32_t op_alive = ((alive_op_mask & lm) == lm);
        if (me_alive) {
            int32_t n_me = SBA_LUT_POPCOUNT9[mw_me & lm];
            uint16_t op_on = (uint16_t)(mopen & lm);
            if (n_me == 2) {
                score += 240.0;
                mth_me++;
                crit_mask |= op_on;
            } else if (n_me == 1) {
                score += 45.0;
            }
            uint16_t t = op_on;
            while (t) {
                int32_t m = sba_bb_ctz16(t);
                t &= (uint16_t)(t - 1u);
                live_cnt[m]++;
            }
        }
        if (op_alive) {
            int32_t n_op = SBA_LUT_POPCOUNT9[mw_op & lm];
            uint16_t op_on = (uint16_t)(mopen & lm);
            if (n_op == 2) {
                score -= 240.0;
                mth_op++;
                crit_mask |= op_on;
            } else if (n_op == 1) {
                score -= 45.0;
            }
            uint16_t t = op_on;
            while (t) {
                int32_t m = sba_bb_ctz16(t);
                t &= (uint16_t)(t - 1u);
                live_cnt[m]++;
            }
        }
    }
    if (mth_me >= 2) score += 320.0;
    if (mth_op >= 2) score -= 320.0;

    /* 3. Open micro-boards weighted by live-line participation (dead macros
     * that sit on zero live lines get minimal weight so we don't waste moves
     * fighting over them). */
    uint16_t om = mopen;
    while (om) {
        int32_t m = sba_bb_ctz16(om);
        om &= (uint16_t)(om - 1u);
        uint16_t my = bb->p[me][m];
        uint16_t th = bb->p[op][m];
        uint16_t emp = (uint16_t)(~(my | th) & SBA_FULL9);
        int32_t n_emp = SBA_LUT_POPCOUNT9[emp];
        int32_t n_my = SBA_LUT_POPCOUNT9[my];
        int32_t n_th = SBA_LUT_POPCOUNT9[th];

        double mw = (live_cnt[m] == 0)
                        ? 0.15
                        : (0.65 + 0.15 * (double)live_cnt[m]
                           + (((crit_mask >> m) & 1u) ? 0.65 : 0.0));

        if (use_tb && n_emp <= 2 && (bb->p[0][m] & bb->p[1][m]) == 0u) {
            int32_t tbk = tb_key_bb(bb->p[0][m], bb->p[1][m]);
            int32_t v = (tbk >= 0 && tbk < TB_SIZE) ? g_tb[tbk] : 127;
            if (v != 127) {
                int32_t tb_cur = ((n_my + n_th) & 1) ? 2 : 1;
                int32_t sign = (tb_cur == player) ? 1 : -1;
                score += 180.0 * mw * (double)(v * sign);
                continue;
            }
        }
        int32_t f_me = SBA_LUT_POPCOUNT9[SBA_LUT_FORK_CELLS[my] & emp];
        int32_t f_op = SBA_LUT_POPCOUNT9[SBA_LUT_FORK_CELLS[th] & emp];
        int32_t t_me = SBA_LUT_POPCOUNT9[SBA_LUT_WIN_CELLS[my] & emp];
        int32_t t_op = SBA_LUT_POPCOUNT9[SBA_LUT_WIN_CELLS[th] & emp];
        int32_t ctr = (int32_t)((my >> 4) & 1u) - (int32_t)((th >> 4) & 1u);
        int32_t crn = SBA_LUT_POPCOUNT9[my & SBA_CORNER_MASK]
                    - SBA_LUT_POPCOUNT9[th & SBA_CORNER_MASK];
        double sub = 50.0 * (double)(f_me - f_op)
                   + 16.0 * (double)(t_me - t_op)
                   + 10.0 * (double)ctr
                   + 3.0 * (double)crn
                   + 1.0 * (double)(n_my - n_th);
        score += sub * mw;
    }

    /* 4. Tempo & free-move awareness at horizon */
    double tempo = (to_move == player) ? 1.0 : -1.0;
    if (active < 0 || active >= SBA_N_MACROS || !(mopen & (uint16_t)(1u << active))) {
        score += 100.0 * tempo;
    } else {
        int32_t tm = to_move - 1;
        uint16_t emp_a = (uint16_t)(~(bb->p[0][active] | bb->p[1][active])
                                    & SBA_FULL9);
        if ((SBA_LUT_WIN_CELLS[bb->p[tm][active]] & emp_a) != 0u) {
            score += 120.0 * tempo;
        }
    }
    return score;
}

static inline int32_t legal_list_bb(const SbaBB *bb, int32_t active,
                                    int32_t *moves) {
    int32_t n = 0;
    uint16_t om = sba_bb_active_macros(bb, active);
    while (om) {
        int32_t m = sba_bb_ctz16(om);
        om &= (uint16_t)(om - 1u);
        uint16_t emp = (uint16_t)(~(bb->p[0][m] | bb->p[1][m]) & SBA_FULL9);
        int32_t base = m * 9;
        while (emp) {
            int32_t i = sba_bb_ctz16(emp);
            emp &= (uint16_t)(emp - 1u);
            moves[n++] = base + i;
        }
    }
    return n;
}

/* Fast O(1) move ordering score on SbaBB (no state copy). */
static inline double fast_order_score_bb(const SbaBB *bb, int32_t move,
                                         int32_t player) {
    static const double CELL_BONUS[9] = {
        10000.0, 0.0, 10000.0, 0.0, 30000.0, 0.0, 10000.0, 0.0, 10000.0
    };
    static const double MACRO_BONUS[9] = {
        5000.0, 0.0, 5000.0, 0.0, 20000.0, 0.0, 5000.0, 0.0, 5000.0
    };
    int32_t mm = move / 9;
    int32_t mi = move % 9;
    int32_t me = player - 1;
    int32_t op = me ^ 1;
    uint16_t bit = (uint16_t)(1u << mi);
    int32_t wins_micro = (SBA_LUT_WIN_CELLS[bb->p[me][mm]] & bit) != 0u;
    if (wins_micro) {
        if (SBA_LUT_IS_WIN[bb->macro_won[me] | (uint16_t)(1u << mm)]) {
            return 1000000000.0; /* immediate game win */
        }
        return 2000000.0 + MACRO_BONUS[mm]; /* immediate micro win */
    }
    if ((SBA_LUT_WIN_CELLS[bb->p[op][mm]] & bit) != 0u) {
        return 1000000.0 + MACRO_BONUS[mm]; /* block opponent micro win */
    }
    double s = CELL_BONUS[mi] + MACRO_BONUS[mm];
    /* Penalize routing opponent to a closed/decided macro (free move). */
    if (!(bb->macro_open & (uint16_t)(1u << mi))) {
        s -= 200000.0;
    }
    return s;
}

static void sort_moves_desc(int32_t *moves, double *scores, int32_t n) {
    for (int32_t i = 1; i < n; i++) {
        int32_t mv = moves[i];
        double s = scores[i];
        int32_t j = i - 1;
        while (j >= 0 && scores[j] < s) {
            moves[j + 1] = moves[j];
            scores[j + 1] = scores[j];
            j--;
        }
        moves[j + 1] = mv;
        scores[j + 1] = s;
    }
}

static double ab_ultt_bb(const SbaBB *bb, int32_t player, int32_t active,
                         int32_t depth, double alpha, double beta,
                         int32_t maximizing, int32_t ai_player,
                         int32_t use_tb) {
    int32_t result = sba_bb_result(bb);
    if (result != 0) {
        if (result == 3) return 0.0;
        return result == ai_player ? 100000.0 + (double)depth
                                   : -100000.0 - (double)depth;
    }
    if (depth <= 0) return eval_ultt_bb(bb, ai_player, player, active, use_tb);

    int32_t moves[81];
    int32_t n = legal_list_bb(bb, active, moves);
    if (depth >= 2 && n > 1) {
        double sc[81];
        for (int32_t k = 0; k < n; k++) {
            sc[k] = fast_order_score_bb(bb, moves[k], player);
        }
        sort_moves_desc(moves, sc, n);
    }
    int32_t cur = player - 1;
    int32_t next_player = (player == 1) ? 2 : 1;
    if (maximizing) {
        double best = -1e300;
        for (int32_t k = 0; k < n; k++) {
            SbaBB child = *bb;
            int32_t next_active = -1;
            sba_bb_apply(&child, moves[k] / 9, moves[k] % 9, cur, &next_active);
            double v = ab_ultt_bb(&child, next_player, next_active, depth - 1,
                                  alpha, beta, 0, ai_player, use_tb);
            if (v > best) best = v;
            if (v > alpha) alpha = v;
            if (beta <= alpha) break;
        }
        return best;
    }
    double best = 1e300;
    for (int32_t k = 0; k < n; k++) {
        SbaBB child = *bb;
        int32_t next_active = -1;
        sba_bb_apply(&child, moves[k] / 9, moves[k] % 9, cur, &next_active);
        double v = ab_ultt_bb(&child, next_player, next_active, depth - 1,
                              alpha, beta, 1, ai_player, use_tb);
        if (v < best) best = v;
        if (v < beta) beta = v;
        if (beta <= alpha) break;
    }
    return best;
}

int32_t __stdcall sba_minimax_ultimate(const int32_t *cells,
                                       const int32_t *macro, int32_t player,
                                       int32_t active, int32_t depth,
                                       const SbaSearchOpts *opts,
                                       int32_t *out_best) {
    if (out_best) *out_best = -1;
    if (!cells || !macro || (player != 1 && player != 2) || depth <= 0) return -2;
    int32_t use_tb = opts ? opts->micro_tablebase : 1;
    SbaBB bb;
    if (sba_bb_init(&bb, cells, macro) != 0) return -1;

    int32_t moves[81];
    int32_t n = legal_list_bb(&bb, active, moves);
    if (n <= 0) return -1;
    if (n <= 6) depth += 1;              /* dynamic depth (parity) */

    int32_t cur = player - 1;
    int32_t next_player = (player == 1) ? 2 : 1;

    /* root ordering by eval */
    double order[81];
    for (int32_t k = 0; k < n; k++) {
        SbaBB child = bb;
        int32_t next_active = -1;
        sba_bb_apply(&child, moves[k] / 9, moves[k] % 9, cur, &next_active);
        order[k] = eval_ultt_bb(&child, player, next_player, next_active, use_tb);
    }
    sort_moves_desc(moves, order, n);

    double best_score = -1e300;
    int32_t best_move = moves[0];
    for (int32_t k = 0; k < n; k++) {
        SbaBB child = bb;
        int32_t next_active = -1;
        sba_bb_apply(&child, moves[k] / 9, moves[k] % 9, cur, &next_active);
        double v = ab_ultt_bb(&child, next_player, next_active, depth - 1,
                              best_score, 1e300, 0, player, use_tb);
        if (v > best_score) {
            best_score = v;
            best_move = moves[k];
            if (best_score >= 99000.0) break;
        }
    }
    if (out_best) *out_best = best_move;
    return 0;
}

/* ------------------------------------------------------------------ */
/* Flat MCTS: independent root playouts per legal move                  */
/* ------------------------------------------------------------------ */

int32_t __stdcall sba_flat_mcts(const int32_t *cells, const int32_t *macro,
                                int32_t player, int32_t active,
                                int32_t per_move, uint64_t seed,
                                const SbaSearchOpts *opts, int32_t *out_best) {
    if (out_best) *out_best = -1;
    if (!cells || !macro || (player != 1 && player != 2) || per_move <= 0)
        return -2;
    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
    int32_t use_pattern = opts ? opts->use_pattern : 0;
    int32_t heuristic = opts ? opts->rollout_heuristic : 1;

    SbaBB bb;
    if (sba_bb_init(&bb, cells, macro) != 0) return -1;

    int32_t moves[81];
    int32_t n = legal_list_bb(&bb, active, moves);
    if (n == 0) {
        if (out_best) *out_best = -1;
        return 0;
    }
    int32_t cur = player - 1;
    int32_t next_player = (player == 1) ? 2 : 1;
    double best_wr = -1.0;
    int32_t best_move = moves[0];
    int32_t best_is_win = 0;
    for (int32_t k = 0; k < n; k++) {
        double score = 0.0;
        SbaBB child = bb;
        int32_t next_active = -1;
        int32_t child_res = sba_bb_apply(&child, moves[k] / 9, moves[k] % 9,
                                         cur, &next_active);
        /* Python flat_mcts_move breaks ties toward an immediate game win. */
        int32_t immediate_win = (child_res == player);
        for (int32_t r = 0; r < per_move; r++) {
            int32_t res = child_res;
            if (res == 0) {
                uint64_t rseed = sba_rng_next(&rng);
                if (!heuristic) {
                    res = sba_rollout_random_bb(&child, next_player,
                                                next_active, rseed);
                } else if (use_pattern) {
                    res = sba_rollout_pattern_bb(&child, next_player,
                                                 next_active, rseed);
                } else {
                    res = sba_rollout_bb(&child, next_player,
                                         next_active, rseed);
                }
            }
            /* Python _flat_playout: win 1.0 / draw 0.5 / loss 0.0. */
            if (res == player) score += 1.0;
            else if (res == 3) score += 0.5;
        }
        double wr = score / (double)per_move;
        if (wr > best_wr + 1e-9 ||
            (wr >= best_wr - 1e-9 && immediate_win && !best_is_win)) {
            best_wr = wr;
            best_move = moves[k];
            best_is_win = immediate_win;
        }
    }
    if (out_best) *out_best = best_move;
    return 0;
}

/* ------------------------------------------------------------------ */
/* Minimax Pro: negamax + TT + killers + LMR + ID + aspiration. */
/* Ports ai.py minimax_pro_move / _negamax_tt / _order_moves.           */
/* ------------------------------------------------------------------ */

static inline uint64_t pro_hash(const uint64_t k[4]) {
    uint64_t h = 14695981039346656037ULL;
    h ^= k[0]; h *= 1099511628211ULL;
    h ^= k[1]; h *= 1099511628211ULL;
    h ^= k[2]; h *= 1099511628211ULL;
    h ^= k[3]; h *= 1099511628211ULL;
    return h;
}

/* Exact 4-word key packed directly from SbaBB (195 bits total):
 * zero loops and no hash collisions can produce wrong TT hits. */
static inline void pro_key_bb(const SbaBB *bb, int32_t player, int32_t active,
                              uint64_t k[4]) {
    k[0] = (uint64_t)bb->p[0][0]
         | ((uint64_t)bb->p[0][1] << 9)
         | ((uint64_t)bb->p[0][2] << 18)
         | ((uint64_t)bb->p[0][3] << 27)
         | ((uint64_t)bb->p[0][4] << 36)
         | ((uint64_t)bb->p[0][5] << 45)
         | ((uint64_t)bb->p[0][6] << 54);
    k[1] = (uint64_t)bb->p[0][7]
         | ((uint64_t)bb->p[0][8] << 9)
         | ((uint64_t)bb->p[1][0] << 18)
         | ((uint64_t)bb->p[1][1] << 27)
         | ((uint64_t)bb->p[1][2] << 36)
         | ((uint64_t)bb->p[1][3] << 45)
         | ((uint64_t)bb->p[1][4] << 54);
    k[2] = (uint64_t)bb->p[1][5]
         | ((uint64_t)bb->p[1][6] << 9)
         | ((uint64_t)bb->p[1][7] << 18)
         | ((uint64_t)bb->p[1][8] << 27)
         | ((uint64_t)bb->macro_won[0] << 36)
         | ((uint64_t)bb->macro_won[1] << 45)
         | ((uint64_t)bb->macro_open << 54);
    k[3] = (uint64_t)(player & 3)
         | ((uint64_t)((active + 1) & 15) << 2);
}

/* Compact 40-byte TT entry (down from 56B): zero hash collisions + higher
 * L2/L3 cache density. */
typedef struct {
    uint64_t k[4];
    float score;
    int8_t depth;
    int8_t flag;      /* 0 exact, -1 lower bound, 1 upper bound */
    int8_t move;
    uint8_t used;
} ProEntry;

typedef struct {
    ProEntry *slots;
    int32_t cap;       /* power of two */
    int32_t used;
    int32_t tt_max;
    int32_t killers[64][2];
    int32_t history[2][81];
    clock_t t0;
    int32_t time_limit_ms;
    int32_t timed_out;
    uint32_t nodes;
} ProSearch;

static ProEntry *pro_lookup(ProSearch *ps, const uint64_t k[4]) {
    uint32_t idx = (uint32_t)(pro_hash(k) & (uint64_t)(ps->cap - 1));
    for (int32_t guard = 0; guard < 64; guard++) {
        ProEntry *e = &ps->slots[idx];
        if (!e->used) return NULL;
        if (e->k[0] == k[0] && e->k[1] == k[1]
            && e->k[2] == k[2] && e->k[3] == k[3]) return e;
        idx = (idx + 1) & (uint32_t)(ps->cap - 1);
    }
    return NULL;
}

/* Store with depth-preferred replacement. */
static void pro_store(ProSearch *ps, const uint64_t k[4], int32_t depth,
                      int32_t flag, double score, int32_t move) {
    uint32_t idx = (uint32_t)(pro_hash(k) & (uint64_t)(ps->cap - 1));
    uint32_t victim = 0;
    int32_t victim_depth = 0;
    int32_t have_victim = 0;
    int8_t d8 = (int8_t)(depth > 127 ? 127 : depth);
    int8_t f8 = (int8_t)flag;
    int8_t m8 = (int8_t)(move >= -1 && move < 81 ? move : -1);
    float sf = (float)score;

    for (int32_t guard = 0; guard < 64; guard++) {
        ProEntry *e = &ps->slots[idx];
        if (!e->used) {
            if (ps->used < ps->tt_max) {
                ps->used++;
                e->used = 1;
                e->depth = d8;
                e->flag = f8;
                e->score = sf;
                e->move = m8;
                e->k[0] = k[0]; e->k[1] = k[1];
                e->k[2] = k[2]; e->k[3] = k[3];
                return;
            }
            break;
        }
        if (e->k[0] == k[0] && e->k[1] == k[1]
            && e->k[2] == k[2] && e->k[3] == k[3]) {
            if (e->depth > d8) return;
            e->depth = d8;
            e->flag = f8;
            e->score = sf;
            e->move = m8;
            return;
        }
        if (!have_victim || e->depth < victim_depth) {
            victim_depth = e->depth;
            victim = idx;
            have_victim = 1;
        }
        idx = (idx + 1) & (uint32_t)(ps->cap - 1);
    }
    if (have_victim && d8 > victim_depth) {
        ProEntry *e = &ps->slots[victim];
        e->depth = d8;
        e->flag = f8;
        e->score = sf;
        e->move = m8;
        e->k[0] = k[0]; e->k[1] = k[1];
        e->k[2] = k[2]; e->k[3] = k[3];
    }
}

/* Order moves: TT/PV move > tactical (game-win, micro-win, block) > killers >
 * history + positional. depth < 0 = root call (eval ordering applies). */
static int32_t pro_order_moves_bb(const SbaBB *bb, int32_t player,
                                  int32_t active, int32_t depth,
                                  int32_t tt_move, const ProSearch *ps,
                                  const SbaProOpts *o, int32_t use_tb,
                                  int32_t *moves, double *scores) {
    int32_t n = legal_list_bb(bb, active, moves);
    if (n <= 1) return n;
    int32_t cur = player - 1;
    int32_t next_player = (player == 1) ? 2 : 1;

    if (depth < 0 && o->use_eval_ordering) {
        for (int32_t i = 0; i < n; i++) {
            SbaBB child = *bb;
            int32_t next_active = -1;
            sba_bb_apply(&child, moves[i] / 9, moves[i] % 9, cur, &next_active);
            scores[i] = eval_ultt_bb(&child, player, next_player, next_active,
                                     use_tb);
        }
    } else {
        for (int32_t i = 0; i < n; i++) {
            scores[i] = fast_order_score_bb(bb, moves[i], player)
                      + (double)ps->history[cur][moves[i]];
        }
    }
    if (depth >= 0 && depth < 64 && o->use_killers) {
        int32_t k0 = ps->killers[depth][0];
        int32_t k1 = ps->killers[depth][1];
        for (int32_t i = 0; i < n; i++) {
            if (moves[i] == k1) scores[i] += 500000.0;
            else if (moves[i] == k0) scores[i] += 400000.0;
        }
    }
    if (tt_move >= 0) {
        for (int32_t i = 0; i < n; i++) {
            if (moves[i] == tt_move) {
                scores[i] = 1e12;
                break;
            }
        }
    }
    sort_moves_desc(moves, scores, n);
    return n;
}

static inline void pro_bump_history(ProSearch *ps, int32_t cur, int32_t move,
                                    int32_t depth) {
    if (move < 0 || move >= 81) return;
    int32_t v = ps->history[cur][move] + depth * depth;
    if (v > 100000) {
        for (int32_t i = 0; i < 81; i++) ps->history[cur][i] >>= 1;
        v = ps->history[cur][move] + depth * depth;
    }
    ps->history[cur][move] = v;
}

/* Negamax + TT + PVS + tactical-aware LMR + killers + history heuristic. */
static double pro_negamax_bb(const SbaBB *bb, int32_t player, int32_t active,
                             int32_t depth, double alpha, double beta,
                             ProSearch *ps, const SbaProOpts *o,
                             int32_t use_tb) {
    if (ps->timed_out) return 0.0;
    if (ps->time_limit_ms > 0 && (++ps->nodes & 1023u) == 0u) {
        if (pro_elapsed_ms(ps->t0) > ps->time_limit_ms) {
            ps->timed_out = 1;
            return 0.0;
        }
    }
    int32_t result = sba_bb_result(bb);
    if (result != 0) {
        if (result == 3) return 0.0;
        return result == player ? 100000.0 + (double)depth
                                : -100000.0 - (double)depth;
    }
    if (depth <= 0) return eval_ultt_bb(bb, player, player, active, use_tb);

    uint64_t key[4];
    pro_key_bb(bb, player, active, key);
    ProEntry *entry = pro_lookup(ps, key);
    if (entry && (int32_t)entry->depth >= depth) {
        double es = (double)entry->score;
        if (entry->flag == 0) return es;
        if (entry->flag == -1 && es > alpha) alpha = es;
        else if (entry->flag == 1 && es < beta) beta = es;
        if (alpha >= beta) return es;
    }
    double alpha_eff = alpha;
    double beta_eff = beta;
    int32_t tt_move = entry ? (int32_t)entry->move : -1;
    int32_t is_pv = (beta - alpha > 1.0);

    /* Reverse Futility Pruning (static null move) at shallow non-PV nodes.
     * Margins exceed eval_ultt_bb's max tempo/micro swing (~500) so tactical
     * threats are not pruned away. */
    double static_eval = 0.0;
    int32_t have_static = 0;
    if (!is_pv && depth <= 2 && fabs(beta) < 90000.0 && fabs(alpha) < 90000.0) {
        static_eval = eval_ultt_bb(bb, player, player, active, use_tb);
        have_static = 1;
        double rfp_margin = (depth == 1) ? 650.0 : 1100.0;
        if (static_eval - rfp_margin >= beta) {
            return static_eval;
        }
    }

    int32_t moves[81];
    double scores[81];
    int32_t n = pro_order_moves_bb(bb, player, active, depth, tt_move, ps, o,
                                   use_tb, moves, scores);
    double best = -1e300;
    int32_t best_move = -1;
    int32_t cur = player - 1;
    int32_t next_player = (player == 1) ? 2 : 1;

    for (int32_t i = 0; i < n; i++) {
        int32_t is_tactical = (scores[i] >= 400000.0);
        /* Frontier futility pruning: skip quiet moves that cannot raise alpha */
        if (!is_pv && depth == 1 && i >= 1 && !is_tactical
            && have_static && static_eval + 650.0 <= alpha) {
            continue;
        }
        SbaBB child = *bb;
        int32_t next_active = -1;
        sba_bb_apply(&child, moves[i] / 9, moves[i] % 9, cur, &next_active);
        double val;
        if (i == 0) {
            val = -pro_negamax_bb(&child, next_player, next_active, depth - 1,
                                  -beta, -alpha, ps, o, use_tb);
        } else {
            int32_t r = 0;
            /* Only apply LMR at depth >= 5 on non-PV quiet moves, using an even
             * reduction (r = 2) so eval_ultt_bb's ±100..220 tempo bonus never
             * flips turn parity at the leaf horizon. */
            if (o->use_lmr && !is_pv && depth >= 5 && i >= 4 && !is_tactical) {
                r = 2;
            }
            /* PVS null-window probe (with optional LMR depth reduction).
             * Scale epsilon with |alpha| so float TT rounding (ULP >= 1.2e-4
             * at |score| >= 2048) never causes spurious fail-highs. */
            double nw_eps = fmax(1e-3, fabs(alpha) * 1e-5);
            double nw_beta = alpha + nw_eps;
            if (nw_beta > beta) nw_beta = beta;
            val = -pro_negamax_bb(&child, next_player, next_active,
                                  depth - 1 - r, -nw_beta, -alpha, ps, o,
                                  use_tb);
            if (!ps->timed_out && r > 0 && val > alpha) {
                /* LMR fail-high: verify at full depth with null window first */
                val = -pro_negamax_bb(&child, next_player, next_active,
                                      depth - 1, -nw_beta, -alpha, ps, o,
                                      use_tb);
            }
            if (!ps->timed_out && val > alpha && val < beta) {
                /* PVS fail-high inside (alpha, beta): full-window re-search */
                val = -pro_negamax_bb(&child, next_player, next_active,
                                      depth - 1, -beta, -alpha, ps, o, use_tb);
            }
        }
        if (ps->timed_out) return 0.0;
        if (val > best) { best = val; best_move = moves[i]; }
        if (val > alpha) alpha = val;
        if (alpha >= beta) {
            if (o->use_killers && depth >= 2 && depth < 64 && best_move >= 0
                && best_move != tt_move) {
                int32_t *ks = ps->killers[depth];
                if (ks[0] != best_move && ks[1] != best_move) {
                    ks[0] = ks[1];
                    ks[1] = best_move;
                }
            }
            pro_bump_history(ps, cur, best_move, depth);
            break;
        }
    }
    int32_t flag = 0;
    if (best <= alpha_eff) flag = 1;
    else if (best >= beta_eff) flag = -1;
    pro_store(ps, key, depth, flag, best, best_move);
    return best;
}

int32_t __stdcall sba_minimax_pro(const int32_t *cells, const int32_t *macro,
                                  int32_t player, int32_t active, int32_t depth,
                                  int32_t time_limit_ms,
                                  const SbaProOpts *opts_in, int32_t *out_best,
                                  double *out_score) {
    static const SbaProOpts PRO_DEFAULTS = {1, 1, 1, 1, 1, 300000};
    const SbaProOpts *o = opts_in ? opts_in : &PRO_DEFAULTS;
    if (out_best) *out_best = -1;
    if (out_score) *out_score = 0.0;
    if (!cells || !macro || (player != 1 && player != 2) || depth <= 0) return -2;

    SbaBB bb;
    if (sba_bb_init(&bb, cells, macro) != 0) return -1; /* terminal */
    int32_t use_tb = o->micro_tablebase;

    ProSearch ps;
    int32_t tt_cap_req = o->tt_max > 0 ? o->tt_max : 4096;
    if (depth <= 4 && tt_cap_req > 8192) tt_cap_req = 8192;
    else if (depth == 5 && tt_cap_req > 32768) tt_cap_req = 32768;
    else if (depth == 6 && tt_cap_req > 65536) tt_cap_req = 65536;
    else if (depth == 7 && tt_cap_req > 131072) tt_cap_req = 131072;
    int64_t target_cap = (int64_t)tt_cap_req * 2;
    int32_t cap = 4096;
    while ((int64_t)cap < target_cap && cap < (1 << 20)) cap <<= 1;
    ps.slots = (ProEntry *)calloc((size_t)cap, sizeof(ProEntry));
    if (!ps.slots) return -2;
    ps.cap = cap;
    ps.used = 0;
    int32_t max_fill = (cap / 4) * 3;
    ps.tt_max = tt_cap_req < max_fill ? tt_cap_req : max_fill;
    for (int32_t d = 0; d < 64; d++) {
        ps.killers[d][0] = -1;
        ps.killers[d][1] = -1;
    }
    memset(ps.history, 0, sizeof(ps.history));

    clock_t t0 = clock();
    ps.t0 = t0;
    ps.time_limit_ms = time_limit_ms;
    ps.timed_out = 0;
    ps.nodes = 0;

    /* fallback move: center preference, deterministic */
    int32_t legal[81];
    int32_t n_legal = legal_list_bb(&bb, active, legal);
    if (n_legal == 0) {
        free(ps.slots);
        return -1;
    }
    int32_t best_move = legal[0];
    for (int32_t i = 0; i < n_legal; i++) {
        if (legal[i] == 40) { best_move = 40; break; }
    }

    double prev_val = 0.0;
    int32_t have_prev = 0;
    double final_score = 0.0;
    int32_t searched = 0;
    int32_t cur = player - 1;
    int32_t next_player = (player == 1) ? 2 : 1;

    for (int32_t d = 1; d <= depth && !ps.timed_out; d++) {
        double alpha = -1e300, beta = 1e300;
        if (o->use_aspiration && d > 1 && have_prev) {
            double margin = fabs(prev_val) * 0.1;
            if (margin < 200.0) margin = 200.0;
            alpha = prev_val - margin;
            beta = prev_val + margin;
        }
        /* Root ordering: previous ID PV move first, then eval ordering */
        int32_t moves[81];
        double scores[81];
        int32_t pv_hint = have_prev ? best_move : -1;
        int32_t n = pro_order_moves_bb(&bb, player, active, -1, pv_hint, &ps,
                                       o, use_tb, moves, scores);
        double bv = -1e300;
        int32_t bm = -1;
        double root_alpha = alpha;
        for (int32_t i = 0; i < n; i++) {
            SbaBB child = bb;
            int32_t next_active = -1;
            sba_bb_apply(&child, moves[i] / 9, moves[i] % 9, cur, &next_active);
            double val;
            if (i == 0) {
                val = -pro_negamax_bb(&child, next_player, next_active,
                                      d - 1, -beta, -root_alpha, &ps, o,
                                      use_tb);
            } else {
                double nw_eps = fmax(1e-3, fabs(root_alpha) * 1e-5);
                double nw_beta = root_alpha + nw_eps;
                if (nw_beta > beta) nw_beta = beta;
                val = -pro_negamax_bb(&child, next_player, next_active,
                                      d - 1, -nw_beta, -root_alpha, &ps, o,
                                      use_tb);
                if (!ps.timed_out && val > root_alpha && val < beta) {
                    val = -pro_negamax_bb(&child, next_player, next_active,
                                          d - 1, -beta, -root_alpha, &ps, o,
                                          use_tb);
                }
            }
            if (ps.timed_out) break;
            if (val > bv) { bv = val; bm = moves[i]; }
            if (val > root_alpha) root_alpha = val;
            if (root_alpha >= beta) break;
            if (time_limit_ms > 0 && pro_elapsed_ms(t0) > time_limit_ms) {
                ps.timed_out = 1;
                break;
            }
        }
        if (ps.timed_out) break;
        if (bm < 0) break;
        if (o->use_aspiration && d > 1 && have_prev
            && (bv <= alpha || bv >= beta)) {
            bv = -1e300;
            bm = -1;
            double full_alpha = -1e300;
            for (int32_t i = 0; i < n; i++) {
                SbaBB child = bb;
                int32_t next_active = -1;
                sba_bb_apply(&child, moves[i] / 9, moves[i] % 9, cur,
                             &next_active);
                double val = -pro_negamax_bb(&child, next_player, next_active,
                                             d - 1, -1e300, -full_alpha, &ps, o,
                                             use_tb);
                if (ps.timed_out) break;
                if (val > bv) { bv = val; bm = moves[i]; }
                if (val > full_alpha) full_alpha = val;
                if (time_limit_ms > 0 && pro_elapsed_ms(t0) > time_limit_ms) {
                    ps.timed_out = 1;
                    break;
                }
            }
            if (ps.timed_out || bm < 0) break;
        }
        prev_val = bv;
        have_prev = 1;
        best_move = bm;
        final_score = bv;
        searched = 1;
        if (fabs(bv) >= 99000.0) break;
        if (time_limit_ms > 0 && pro_elapsed_ms(t0) > time_limit_ms) break;
    }

    free(ps.slots);
    if (out_best) *out_best = best_move;
    if (out_score && searched) *out_score = final_score;
    return 0;
}

double sba_eval_ultt_bb(const SbaBB *bb, int32_t player, int32_t to_move,
                        int32_t active, int32_t use_tb) {
    return eval_ultt_bb(bb, player, to_move, active, use_tb);
}
