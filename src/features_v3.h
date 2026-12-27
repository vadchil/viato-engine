#ifndef VIATO_FEATURES_V3_H
#define VIATO_FEATURES_V3_H

#include "chess.h"
#include "features.h"
#include "v3_format.h"

// Canonical V3 Elo RBF centers matching train/v3_gpu/model_v3.py (ELO_CENTERS_V3)
static const float V3_ELO_CENTERS[V3_ELO_BRACKETS] = {
    1050.0f, 1250.0f, 1450.0f, 1650.0f, 1850.0f,
    2050.0f, 2250.0f, 2500.0f, 2750.0f, 3000.0f
};

static inline void v3_compute_elo_rbf(float elo, float out[V3_ELO_BRACKETS]) {
    float e = v_clampf(elo, 900.0f, 3200.0f);
    const float inv_2sig2 = 1.0f / (2.0f * 220.0f * 220.0f);
    float sum = 0.0f;
    for (int i = 0; i < V3_ELO_BRACKETS; i++) {
        float d = e - V3_ELO_CENTERS[i];
        float w = v_expf(-d * d * inv_2sig2);
        out[i] = w;
        sum += w;
    }
    if (sum > 1e-6f) {
        float inv = 1.0f / sum;
        for (int i = 0; i < V3_ELO_BRACKETS; i++) out[i] *= inv;
    } else {
        for (int i = 0; i < V3_ELO_BRACKETS; i++) out[i] = 0.1f;
    }
}

// Exact equivalent of python-chess board.is_pinned(us, sq)
static inline int v3_is_pinned(const Board *b, int us, int sq) {
    uint64_t kbb = b->bb[us][KING];
    if (!kbb) return 0;
    int ksq = lsb64(kbb);
    if (sq == ksq) return 0;
    uint64_t line = LINE_BB[ksq][sq];
    if (!line) return 0;

    int them = us ^ 1;
    int ortho = ((ksq >> 3) == (sq >> 3)) || ((ksq & 7) == (sq & 7));
    uint64_t sliders = ortho
        ? (b->bb[them][ROOK] | b->bb[them][QUEEN])
        : (b->bb[them][BISHOP] | b->bb[them][QUEEN]);
    uint64_t cand = sliders & line;
    if (!cand) return 0;

    uint64_t sq_bit = 1ULL << sq;
    uint64_t occ_no_sq = b->occ[2] & ~sq_bit;
    while (cand) {
        int ssq = pop_lsb(&cand);
        uint64_t between = BETWEEN_BB[ksq][ssq];
        if ((between & sq_bit) && ((between & occ_no_sq) == 0ULL)) {
            return 1;
        }
    }
    return 0;
}

// Canonical V3 position encoder matching train/v3_gpu/dataset_v3.py::encode_position
// Outputs:
//   sq_feats:   [64 * 48] row-major (rsq * 48 + ch), side-to-move perspective (rank 0 = mover back rank)
//   glob_feats: [32]
//   elo_rbf:    [10]
static void v3_encode_position(
    const Board *b,
    const uint8_t prev_piece[64],
    int has_prev,
    float mover_elo,
    int tc_class,
    int platform,
    float clk_sec,
    float sq_feats[V3_NUM_SQUARES * V3_SQ_FEAT_DIM],
    float glob_feats[V3_GLOBAL_DIM],
    float elo_rbf[V3_ELO_BRACKETS]
) {
    for (int i = 0; i < V3_NUM_SQUARES * V3_SQ_FEAT_DIM; i++) sq_feats[i] = 0.0f;
    for (int i = 0; i < V3_GLOBAL_DIM; i++) glob_feats[i] = 0.0f;

    int us = b->side;
    int them = us ^ 1;
    uint64_t occ = b->occ[2];

    uint64_t our_pawns = b->bb[us][PAWN];
    uint64_t their_pawns = b->bb[them][PAWN];
    uint64_t our_pawn_atk = side_pawn_attacks(b, us);
    uint64_t their_pawn_atk = side_pawn_attacks(b, them);
    uint64_t our_atk = side_all_attacks(b, us, occ);
    uint64_t their_atk = side_all_attacks(b, them, occ);

    int our_ksq = b->bb[us][KING] ? lsb64(b->bb[us][KING]) : -1;
    int their_ksq = b->bb[them][KING] ? lsb64(b->bb[them][KING]) : -1;
    // Matches python-chess BB_KING_ATTACKS (8 adjacent squares only, excluding king square)
    uint64_t our_king_ring = (our_ksq >= 0) ? KING_ATK[our_ksq] : 0ULL;
    uint64_t their_king_ring = (their_ksq >= 0) ? KING_ATK[their_ksq] : 0ULL;

    int has_last = (b->last_from >= 0 && b->last_from < 64 && b->last_to >= 0 && b->last_to < 64);
    uint64_t last_atk = 0ULL;
    if (has_last && b->piece[b->last_to] < 12) {
        uint8_t lpc = b->piece[b->last_to];
        last_atk = piece_attacks_at(lpc % 6, lpc / 6, b->last_to, occ);
    }

    int our_passed_cnt = 0;
    int their_passed_cnt = 0;

    for (int sq = 0; sq < 64; sq++) {
        int rsq = rel_sq(sq, us);
        int r = rsq >> 3;
        int f = rsq & 7;
        uint64_t bit = 1ULL << sq;
        float *sf = &sq_feats[rsq * V3_SQ_FEAT_DIM];

        uint8_t pc = b->piece[sq];
        if (pc < 12) {
            int color = pc / 6;
            int pt = pc % 6;
            sf[pt + (color == us ? 0 : 6)] = 1.0f;

            // Channel 29: hanging (matches dataset_v3.py: all pieces except KING, including pawns)
            if (color == us && (their_atk & bit) && !(our_atk & bit) && pt != KING) {
                sf[29] = 1.0f;
            } else if (color == them && (our_atk & bit) && !(their_atk & bit) && pt != KING) {
                sf[29] = -1.0f;
            }
            if ((their_atk & bit) && (our_atk & bit)) {
                sf[28] = 1.0f;
            }
            if (color == us && v3_is_pinned(b, us, sq)) {
                sf[32] = 1.0f;
            }
            if (pt == PAWN) {
                uint64_t own_bb = (color == us) ? our_pawns : their_pawns;
                uint64_t opp_bb = (color == us) ? their_pawns : our_pawns;
                int sfile = sq & 7;
                if (popcount64(own_bb & FILE_MASK[sfile]) >= 2) sf[36] = 1.0f;
                if ((own_bb & ADJ_FILES[sfile]) == 0ULL) sf[35] = 1.0f;
                if ((PASSED_MASK[color][sq] & opp_bb) == 0ULL) {
                    if (color == us) { sf[34] = 1.0f; our_passed_cnt++; }
                    else             { sf[34] = -1.0f; their_passed_cnt++; }
                }
            }
            if (color == us && (pt == KNIGHT || pt == BISHOP) && r == 0) {
                sf[41] = 1.0f;
            }
        }

        if (has_prev && prev_piece && prev_piece[sq] < 12) {
            uint8_t pp = prev_piece[sq];
            int pcolor = pp / 6;
            int ppt = pp % 6;
            sf[12 + ppt + (pcolor == us ? 0 : 6)] = 1.0f;
        }

        if (our_atk & bit) sf[24] = 1.0f;
        if (their_atk & bit) sf[25] = 1.0f;
        if (our_pawn_atk & bit) sf[26] = 1.0f;
        if (their_pawn_atk & bit) sf[27] = 1.0f;

        if (has_last) {
            if (sq == b->last_from) sf[30] = 1.0f;
            if (sq == b->last_to) sf[31] = 1.0f;
            if (last_atk & bit) sf[46] = 1.0f;
        }
        if (b->ep_sq == sq) sf[33] = 1.0f;
        if (our_king_ring & bit) sf[37] = 1.0f;
        if (their_king_ring & bit) sf[38] = 1.0f;
        if (r >= 3 && r <= 4 && f >= 3 && f <= 4) sf[39] = 1.0f;
        if (r >= 2 && r <= 5 && f >= 2 && f <= 5) sf[40] = 1.0f;
        sf[42] = (float)r / 7.0f;
        sf[43] = (float)f / 7.0f;
        if (r == 0 && (f == 0 || f == 4 || f == 7)) sf[44] = 1.0f;
        if (r == 7 && (f == 0 || f == 4 || f == 7)) sf[45] = 1.0f;
        sf[47] = 1.0f;
    }

    if (us == WHITE) {
        glob_feats[0] = (b->castle & 1) ? 1.0f : 0.0f;
        glob_feats[1] = (b->castle & 2) ? 1.0f : 0.0f;
        glob_feats[2] = (b->castle & 4) ? 1.0f : 0.0f;
        glob_feats[3] = (b->castle & 8) ? 1.0f : 0.0f;
    } else {
        glob_feats[0] = (b->castle & 4) ? 1.0f : 0.0f;
        glob_feats[1] = (b->castle & 8) ? 1.0f : 0.0f;
        glob_feats[2] = (b->castle & 1) ? 1.0f : 0.0f;
        glob_feats[3] = (b->castle & 2) ? 1.0f : 0.0f;
    }
    glob_feats[4] = in_check(b, us) ? 1.0f : 0.0f;

    int up = popcount64(our_pawns),            tp = popcount64(their_pawns);
    int un = popcount64(b->bb[us][KNIGHT]),    tn = popcount64(b->bb[them][KNIGHT]);
    int ub = popcount64(b->bb[us][BISHOP]),    tb = popcount64(b->bb[them][BISHOP]);
    int ur = popcount64(b->bb[us][ROOK]),      tr = popcount64(b->bb[them][ROOK]);
    int uq = popcount64(b->bb[us][QUEEN]),     tq = popcount64(b->bb[them][QUEEN]);

    float npm = (float)((un + tn) * 320 + (ub + tb) * 330 + (ur + tr) * 500 + (uq + tq) * 900);
    float mat_cp = (float)((up - tp) * 100 + (un - tn) * 320 + (ub - tb) * 330 + (ur - tr) * 500 + (uq - tq) * 900);
    glob_feats[5] = npm < 6200.0f ? (npm / 6200.0f) : 1.0f;
    glob_feats[6] = (float)(up - tp) * 0.25f;
    glob_feats[7] = (float)(un - tn) * 0.5f;
    glob_feats[8] = (float)(ub - tb) * 0.5f;
    glob_feats[9] = (float)(ur - tr) * 0.5f;
    glob_feats[10] = (float)(uq - tq);
    glob_feats[11] = v_tanhf(mat_cp / 500.0f);
    glob_feats[12] = (ub >= 2) ? 1.0f : 0.0f;
    glob_feats[13] = (tb >= 2) ? 1.0f : 0.0f;
    glob_feats[14] = (float)our_passed_cnt * 0.25f;
    glob_feats[15] = (float)their_passed_cnt * 0.25f;
    glob_feats[16] = (float)popcount64(our_king_ring & our_pawns) * 0.333f;
    glob_feats[17] = (float)popcount64(their_king_ring & their_pawns) * 0.333f;
    glob_feats[18] = (float)popcount64(our_king_ring & their_atk) * 0.125f;
    glob_feats[19] = (float)popcount64(their_king_ring & our_atk) * 0.125f;
    glob_feats[20] = (float)popcount64(our_atk & 0x0000001818000000ULL) * 0.25f;
    glob_feats[21] = (float)popcount64(their_atk & 0x0000001818000000ULL) * 0.25f;
    float hmc = (float)b->halfmove * 0.02f;
    glob_feats[22] = hmc < 1.0f ? hmc : 1.0f;

    int tc_i = tc_class < 0 ? 0 : (tc_class > 2 ? 2 : tc_class);
    int pl_i = platform < 0 ? 0 : (platform > 2 ? 2 : platform);
    glob_feats[23 + tc_i] = 1.0f;
    glob_feats[26 + pl_i] = 1.0f;

    float cs = clk_sec > 0.0f ? clk_sec : 0.0f;
    glob_feats[29] = (cs < 8.0f) ? 1.0f : 0.0f;
    glob_feats[30] = (cs >= 8.0f && cs <= 30.0f) ? 1.0f : 0.0f;
    float lclk = v_logf(1.0f + cs) / 6.5f;
    glob_feats[31] = lclk < 1.0f ? lclk : 1.0f;

    v3_compute_elo_rbf(mover_elo, elo_rbf);
}

#endif // VIATO_FEATURES_V3_H
