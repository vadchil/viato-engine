#ifndef VIATO_STRATEGY_H
#define VIATO_STRATEGY_H

#include "chess.h"
#include "features.h"

// Context-Aware Strategy Layer Modes
#define STRAT_NEUTRAL     0
#define STRAT_SIMPLIFY    1  // Winning (>= +150 cp): trade pieces, reduce tension, avoid chaos
#define STRAT_COMPLICATE  2  // Losing  (<= -150 cp): keep pieces, create imbalances, active counterplay
#define STRAT_ENDGAME     3  // Endgame (phase <= 0.30): king activation, passed pawns, key squares

typedef struct {
    int   mode;
    float eval_cp;
    float material_cp;
    float phase;
    int   promoted_idx;    // index of most promoted move (or -1)
    int   demoted_idx;     // index of most demoted move (or -1)
    float delta[256];      // strategy score adjustment applied to each root candidate
    int   rank_before[256];
    int   rank_after[256];
} StrategyReport;

static inline const char *strategy_mode_name(int mode) {
    switch (mode) {
        case STRAT_SIMPLIFY:   return "simplify";
        case STRAT_COMPLICATE: return "complicate";
        case STRAT_ENDGAME:    return "endgame";
        default:               return "neutral";
    }
}

static inline const char *strategy_mode_reason(int mode) {
    switch (mode) {
        case STRAT_SIMPLIFY:
            return "Winning advantage: prioritizing piece trades, tension reduction, and low-risk conversion";
        case STRAT_COMPLICATE:
            return "Behind in position: keeping pieces on board, creating imbalances and active counterplay";
        case STRAT_ENDGAME:
            return "Endgame phase: activating king toward center/passed pawns and pushing key pawns";
        default:
            return "Balanced middlegame: following natural human neural + PUCT priorities";
    }
}

// Re-rank competitive candidate scores based on game context (winning / losing / endgame).
// Safety-bounded: never promotes a blunder over a winning move; only nudges practical choices!
static void apply_strategy_layer(
    const Board *b,
    const Move *moves,
    const float *qvals,
    int n_moves,
    float root_eval_cp,
    float elo,
    float *scores,
    StrategyReport *rep
) {
    PosTacCache tc;
    build_pos_tac_cache(b, &tc);

    rep->eval_cp = root_eval_cp;
    rep->material_cp = (float)tc.material_cp;
    rep->phase = tc.phase;
    rep->promoted_idx = -1;
    rep->demoted_idx = -1;
    for (int i = 0; i < n_moves; i++) rep->delta[i] = 0.0f;

    // Record pre-strategy rank
    for (int i = 0; i < n_moves; i++) {
        int r = 1;
        for (int j = 0; j < n_moves; j++) {
            if (scores[j] > scores[i]) r++;
        }
        rep->rank_before[i] = r;
        rep->rank_after[i] = r;
    }

    // Determine context mode
    int mode = STRAT_NEUTRAL;
    int winning = (root_eval_cp >= 145.0f) || (tc.material_cp >= 200 && root_eval_cp >= 85.0f);
    int losing  = (root_eval_cp <= -145.0f) || (tc.material_cp <= -200 && root_eval_cp <= -85.0f);

    if (tc.phase <= 0.30f) {
        mode = STRAT_ENDGAME;
    } else if (winning) {
        mode = STRAT_SIMPLIFY;
    } else if (losing) {
        mode = STRAT_COMPLICATE;
    }
    rep->mode = mode;

    if (mode == STRAT_NEUTRAL || n_moves <= 1) return;

    // Find best Q among candidates so we never promote a move that throws away a win
    float best_q = -1.0f;
    for (int i = 0; i < n_moves; i++) {
        if (qvals[i] > best_q) best_q = qvals[i];
    }

    // Strength of strategic awareness scales smoothly across 1000..3000 Elo (1000=subtle, 1800+=strong, 2700+=GM)
    float t_elo = v_clampf((elo - 1000.0f) / 2000.0f, 0.0f, 1.0f);
    float gain = 0.55f + 0.70f * t_elo;

    float best_pos_d = 0.0f, worst_neg_d = 0.0f;
    int us = b->side;
    int them = us ^ 1;

    for (int i = 0; i < n_moves; i++) {
        // Practical safety floor: don't promote moves that drop >0.14 expected win prob vs best Q
        float q_gap = best_q - qvals[i];
        if (q_gap > 0.14f) continue;
        float safety_scale = (q_gap < 0.05f) ? 1.0f : (1.0f - (q_gap - 0.05f) / 0.10f);
        if (safety_scale < 0.1f) safety_scale = 0.1f;

        Move m = moves[i];
        float mf[MOVE_FEAT_DIM];
        extract_move_features(b, m, &tc, mf);

        int pc = move_piece(m);
        int cap = move_cap(m);
        int to = move_to(m);
        int from = move_from(m);
        int rto = rel_sq(to, us);
        int tr = rto >> 3, tf = rto & 7;
        float d = 0.0f;

        if (mode == STRAT_SIMPLIFY) {
            // 1. Trade pieces when winning (especially queens & equal non-pawn trades!)
            if (mf[46] > 0.5f) d += 1.35f;          // Queen trade while ahead -> gold!
            else if (mf[45] > 0.5f) d += 0.95f;     // Equal minor/rook piece trade
            else if (cap >= KNIGHT && cap <= QUEEN && mf[23] > 0.5f) d += 0.80f; // Winning capture
            else if (cap >= KNIGHT && cap <= QUEEN && mf[24] > 0.5f) d += 0.55f;

            // 2. Reduce pawn tension & simplify structure
            if (mf[47] > 0.5f) d += 0.45f;
            if (mf[48] > 0.5f) d -= 0.25f;          // Avoid adding new pawn tension

            // 3. Safe consolidation (castling, defended squares, avoid hanging/sharp chaos)
            if (mf[17] > 0.5f || mf[18] > 0.5f) d += 0.40f;
            if (mf[28] > 0.5f && mf[26] < 0.5f) d += 0.22f;
            if (mf[27] > 0.1f || mf[25] > 0.5f) d -= 0.70f; // Penalize risky/hanging moves
            // Demote flashy non-capturing queen sorties into enemy territory when simpler trades exist
            if (pc == QUEEN && cap == NO_PIECE && mf[29] < 0.5f && tr >= 4) d -= 0.35f;
        } else if (mode == STRAT_COMPLICATE) {
            // 1. Keep pieces on the board! Avoid simplifying trades when losing
            if (mf[46] > 0.5f) d -= 1.30f;          // Never trade queens voluntarily when losing
            else if (mf[45] > 0.5f) d -= 0.85f;     // Avoid equal piece trades
            else if (cap == PAWN && mf[47] > 0.5f) d -= 0.20f;

            // 2. Create imbalances, king attacks, open files, active counterplay
            if (mf[33] > 0.5f) d += 0.75f;          // Attack enemy king zone
            if (mf[29] > 0.5f) d += 0.45f;          // Active check
            if (mf[32] > 0.5f) d += 0.65f;          // Double threat / fork
            if (mf[31] > 0.5f) d += 0.45f;          // Active threat on higher/undefended piece
            if (mf[48] > 0.5f) d += 0.45f;          // Create pawn tension / imbalance
            if (mf[39] > 0.5f) d += 0.35f;          // Open file rook activity
            if (mf[36] > 0.25f && pc != KING) d += 0.25f; // Forward active play vs passive retreat
            if (mf[36] < -0.25f && mf[21] < 0.1f) d -= 0.35f; // Penalize passive retreat
        } else if (mode == STRAT_ENDGAME) {
            // 1. King activation toward center & passed pawns + opposition / key squares
            if (pc == KING) {
                d += 0.85f * mf[49];                // Move king toward center
                d += 0.75f * mf[50];                // Approach passed pawns
                // Key square / opposition bonus (king directly opposing enemy king at distance 2)
                int d_k = sq_cheb_dist(to, tc.enemy_ksq);
                int same_fr = ((to & 7) == (tc.enemy_ksq & 7)) || ((to >> 3) == (tc.enemy_ksq >> 3));
                if (d_k == 2 && same_fr) d += 0.45f;
            }
            // 2. Passed pawn pushing & promotions
            if (pc == PAWN) {
                if (mf[13] > 0.5f) d += 1.40f;      // Queen promotion
                if (mf[38] > 0.5f) {
                    d += 0.85f + 0.50f * mf[51];    // Push passed pawn!
                    // Extra bonus if enemy king is far from the passed pawn
                    if (sq_cheb_dist(to, tc.enemy_ksq) >= 3) d += 0.40f;
                } else if (mf[51] > 0.5f) {
                    d += 0.35f;
                }
            }
            // 3. Also respect winning-simplify / losing-complicate inside endgame
            if (winning && (mf[45] > 0.5f || mf[46] > 0.5f)) d += 0.55f;
            if (losing && (mf[45] > 0.5f || mf[46] > 0.5f))  d -= 0.55f;
            // Suppress unused warning
            (void)from; (void)them; (void)tf;
        }

        float adj = d * gain * safety_scale;
        rep->delta[i] = adj;
        scores[i] += adj;

        if (adj > best_pos_d) { best_pos_d = adj; rep->promoted_idx = i; }
        if (adj < worst_neg_d) { worst_neg_d = adj; rep->demoted_idx = i; }
    }

    // Record post-strategy rank
    for (int i = 0; i < n_moves; i++) {
        int r = 1;
        for (int j = 0; j < n_moves; j++) {
            if (scores[j] > scores[i]) r++;
        }
        rep->rank_after[i] = r;
    }
}

#endif // VIATO_STRATEGY_H
