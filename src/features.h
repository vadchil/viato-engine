#ifndef VIATO_FEATURES_H
#define VIATO_FEATURES_H

#include "chess.h"

#define PSQ_DIM       768
#define CTX_DIM       40
#define ELO_RBF_DIM   8
#define MOVE_FEAT_DIM 56

// Time control classes
#define TC_BULLET 0
#define TC_BLITZ  1
#define TC_RAPID  2

// Rating platform calibration (Chess.com vs Lichess vs FIDE)
#define PLAT_LICHESS  0
#define PLAT_CHESSCOM 1
#define PLAT_FIDE     2

static const float ELO_CENTERS[ELO_RBF_DIM] = {
    1050.0f, 1250.0f, 1450.0f, 1650.0f, 1850.0f, 2050.0f, 2250.0f, 2500.0f
};

// Dependency-free fast math for wasm32 -nostdlib & native parity
static inline float v_expf(float x) {
    if (x < -20.0f) return 0.0f;
    if (x > 20.0f) x = 20.0f;
    const float inv_ln2 = 1.4426950408889634f;
    const float ln2 = 0.6931471805599453f;
    float kf = x * inv_ln2;
    int k = (kf >= 0.0f) ? (int)(kf + 0.5f) : (int)(kf - 0.5f);
    float r = x - (float)k * ln2;
    float poly = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.04166667f + r * 0.00833333f))));
    union { float f; uint32_t u; } scale;
    int exp_bits = (k + 127);
    if (exp_bits <= 0) return 0.0f;
    if (exp_bits >= 255) return 1e30f;
    scale.u = (uint32_t)exp_bits << 23;
    return poly * scale.f;
}

static inline float v_tanhf(float x) {
    if (x > 9.0f) return 1.0f;
    if (x < -9.0f) return -1.0f;
    float e2 = v_expf(2.0f * x);
    return (e2 - 1.0f) / (e2 + 1.0f);
}

static inline float v_sqrtf(float x) {
    if (x <= 0.0f) return 0.0f;
    return __builtin_sqrtf(x);
}

static inline float v_logf(float x) {
    if (x <= 1e-30f) return -69.0f;
    union { float f; uint32_t u; } v;
    v.f = x;
    int e = (int)((v.u >> 23) & 0xFFu) - 127;
    v.u = (v.u & 0x007FFFFFu) | 0x3F800000u;
    float m = v.f;
    float z = (m - 1.0f) / (m + 1.0f);
    float z2 = z * z;
    float ln_m = 2.0f * z * (1.0f + z2 * (0.33333333f + z2 * (0.2f + z2 * (0.14285714f + z2 * 0.11111111f))));
    return ln_m + (float)e * 0.6931471805599453f;
}

static inline float v_clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline float v_absf(float x) {
    return x < 0.0f ? -x : x;
}

static inline const char *platform_name(int platform) {
    switch (platform) {
        case PLAT_CHESSCOM: return "chesscom";
        case PLAT_FIDE:     return "fide";
        default:            return "lichess";
    }
}

// Smooth empirical cross-platform rating calibration -> internal Lichess-equivalent Elo (1000..3000)
// Empirically tuned on 141,834 unseen Chess.com turns (2026/10-2026/11):
// strong +200..+300 lift in 1000-1400, tapering smoothly to near-parity by 1600+.
static inline float platform_to_internal_elo(float elo, int platform) {
    elo = v_clampf(elo, 1000.0f, 3000.0f);
    if (platform == PLAT_CHESSCOM) {
        static const float cx[6] = { 1000.0f, 1200.0f, 1400.0f, 1600.0f, 2200.0f, 3000.0f };
        static const float ly[6] = { 1280.0f, 1420.0f, 1540.0f, 1630.0f, 2200.0f, 3000.0f };
        for (int i = 0; i < 5; i++) {
            if (elo <= cx[i + 1]) {
                float u = (elo - cx[i]) / (cx[i + 1] - cx[i]);
                return ly[i] + u * (ly[i + 1] - ly[i]);
            }
        }
        return 3000.0f;
    } else if (platform == PLAT_FIDE) {
        static const float fx[5] = { 1000.0f, 1500.0f, 2000.0f, 2500.0f, 3000.0f };
        static const float ly[5] = { 1280.0f, 1760.0f, 2180.0f, 2620.0f, 3000.0f };
        for (int i = 0; i < 4; i++) {
            if (elo <= fx[i + 1]) {
                float u = (elo - fx[i]) / (fx[i + 1] - fx[i]);
                return ly[i] + u * (ly[i + 1] - ly[i]);
            }
        }
        return 3000.0f;
    }
    return elo;
}

static inline void compute_elo_rbf(float elo, float out[ELO_RBF_DIM]) {
    elo = v_clampf(elo, 900.0f, 3000.0f);
    float sum = 0.0f;
    const float inv_2sig2 = 1.0f / (2.0f * 220.0f * 220.0f);
    for (int i = 0; i < ELO_RBF_DIM; i++) {
        float d = elo - ELO_CENTERS[i];
        float w = v_expf(-d * d * inv_2sig2);
        out[i] = w;
        sum += w;
    }
    if (sum > 1e-6f) {
        float inv = 1.0f / sum;
        for (int i = 0; i < ELO_RBF_DIM; i++) out[i] *= inv;
    }
}

static inline int rel_sq(int sq, int us) {
    return (us == WHITE) ? sq : (sq ^ 56);
}

// Precomputed per-position tactical cache
typedef struct {
    uint64_t enemy_pawn_atk;
    uint64_t our_pawn_atk;
    uint64_t enemy_atk;
    uint64_t our_atk;
    uint64_t last_to_atk;      // squares attacked by opponent's last moved piece
    uint64_t our_hanging;      // our non-pawn pieces attacked and undefended
    uint64_t enemy_hanging;    // enemy non-pawn pieces attacked by us and undefended
    uint64_t enemy_king_ring;
    uint64_t all_pawns;
    uint64_t our_pawns;
    uint64_t enemy_pawns;
    uint64_t our_passed_bb;
    uint64_t enemy_passed_bb;
    int      us_ksq;
    int      enemy_ksq;
    int      material_cp;      // side-to-move material balance in cp
    float    phase;            // 1.0 opening -> 0.0 endgame
} PosTacCache;

static inline uint64_t side_pawn_attacks(const Board *b, int side) {
    uint64_t p = b->bb[side][PAWN];
    if (side == WHITE) {
        return ((p & ~FILE_MASK[0]) << 7) | ((p & ~FILE_MASK[7]) << 9);
    } else {
        return ((p & ~FILE_MASK[0]) >> 9) | ((p & ~FILE_MASK[7]) >> 7);
    }
}

static uint64_t side_all_attacks(const Board *b, int side, uint64_t occ) {
    uint64_t atk = side_pawn_attacks(b, side);
    uint64_t bb;
    bb = b->bb[side][KNIGHT]; while (bb) atk |= KNIGHT_ATK[pop_lsb(&bb)];
    bb = b->bb[side][KING];   while (bb) atk |= KING_ATK[pop_lsb(&bb)];
    bb = b->bb[side][BISHOP] | b->bb[side][QUEEN];
    while (bb) atk |= bishop_attacks(pop_lsb(&bb), occ);
    bb = b->bb[side][ROOK] | b->bb[side][QUEEN];
    while (bb) atk |= rook_attacks(pop_lsb(&bb), occ);
    return atk;
}

static inline uint64_t piece_attacks_at(int pt, int side, int sq, uint64_t occ) {
    switch (pt) {
        case PAWN:   return PAWN_ATK[side][sq];
        case KNIGHT: return KNIGHT_ATK[sq];
        case BISHOP: return bishop_attacks(sq, occ);
        case ROOK:   return rook_attacks(sq, occ);
        case QUEEN:  return queen_attacks(sq, occ);
        case KING:   return KING_ATK[sq];
        default:     return 0ULL;
    }
}

static void build_pos_tac_cache(const Board *b, PosTacCache *tc) {
    int us = b->side;
    int them = us ^ 1;
    uint64_t occ = b->occ[2];
    tc->enemy_pawn_atk = side_pawn_attacks(b, them);
    tc->our_pawn_atk   = side_pawn_attacks(b, us);
    tc->enemy_atk      = side_all_attacks(b, them, occ);
    tc->our_atk        = side_all_attacks(b, us, occ);
    tc->us_ksq         = b->bb[us][KING] ? lsb64(b->bb[us][KING]) : 0;
    tc->enemy_ksq      = b->bb[them][KING] ? lsb64(b->bb[them][KING]) : 0;
    tc->enemy_king_ring = KING_ATK[tc->enemy_ksq] | (1ULL << tc->enemy_ksq);
    tc->our_pawns      = b->bb[us][PAWN];
    tc->enemy_pawns    = b->bb[them][PAWN];
    tc->all_pawns      = tc->our_pawns | tc->enemy_pawns;

    tc->our_hanging   = (b->occ[us] & ~b->bb[us][PAWN] & ~b->bb[us][KING]) & tc->enemy_atk & ~tc->our_atk;
    tc->enemy_hanging = (b->occ[them] & ~b->bb[them][PAWN] & ~b->bb[them][KING]) & tc->our_atk & ~tc->enemy_atk;

    tc->last_to_atk = 0ULL;
    if (b->last_to >= 0 && b->last_to < 64 && b->piece[b->last_to] < 12) {
        int lpc = b->piece[b->last_to];
        tc->last_to_atk = piece_attacks_at(lpc % 6, lpc / 6, b->last_to, occ);
    }

    tc->our_passed_bb = 0ULL;
    uint64_t up = tc->our_pawns;
    while (up) {
        int sq = pop_lsb(&up);
        if (!(PASSED_MASK[us][sq] & tc->enemy_pawns)) tc->our_passed_bb |= (1ULL << sq);
    }
    tc->enemy_passed_bb = 0ULL;
    uint64_t tp = tc->enemy_pawns;
    while (tp) {
        int sq = pop_lsb(&tp);
        if (!(PASSED_MASK[them][sq] & tc->our_pawns)) tc->enemy_passed_bb |= (1ULL << sq);
    }

    int dp = popcount64(b->bb[us][PAWN])   - popcount64(b->bb[them][PAWN]);
    int dn = popcount64(b->bb[us][KNIGHT]) - popcount64(b->bb[them][KNIGHT]);
    int db = popcount64(b->bb[us][BISHOP]) - popcount64(b->bb[them][BISHOP]);
    int dr = popcount64(b->bb[us][ROOK])   - popcount64(b->bb[them][ROOK]);
    int dq = popcount64(b->bb[us][QUEEN])  - popcount64(b->bb[them][QUEEN]);
    tc->material_cp = dp * 100 + dn * 320 + db * 330 + dr * 500 + dq * 900;

    int npm = (popcount64(b->bb[0][KNIGHT] | b->bb[1][KNIGHT]) * 320) +
              (popcount64(b->bb[0][BISHOP] | b->bb[1][BISHOP]) * 330) +
              (popcount64(b->bb[0][ROOK]   | b->bb[1][ROOK])   * 500) +
              (popcount64(b->bb[0][QUEEN]  | b->bb[1][QUEEN])  * 900);
    tc->phase = v_clampf((float)npm / 6200.0f, 0.0f, 1.0f);
}

static int extract_board_features(
    const Board *b,
    float elo,
    int tc_class,         // 0=bullet, 1=blitz, 2=rapid
    int time_left_ms,     // 0=untimed (treated as normal >60s), else ms remaining
    const PosTacCache *tc,
    int psq_idx[32],
    float ctx[CTX_DIM],
    float elo_rbf[ELO_RBF_DIM]
) {
    int us = b->side;
    int them = us ^ 1;
    compute_elo_rbf(elo, elo_rbf);

    int n_active = 0;
    uint64_t occ = b->occ[2];
    while (occ && n_active < 32) {
        int sq = pop_lsb(&occ);
        uint8_t pc = b->piece[sq];
        int color = pc / 6;
        int pt = pc % 6;
        int rs = (color == us) ? 0 : 1;
        int rsq = rel_sq(sq, us);
        psq_idx[n_active++] = (rs * 6 + pt) * 64 + rsq;
    }

    for (int i = 0; i < CTX_DIM; i++) ctx[i] = 0.0f;

    if (us == WHITE) {
        ctx[0] = (b->castle & 1) ? 1.0f : 0.0f;
        ctx[1] = (b->castle & 2) ? 1.0f : 0.0f;
        ctx[2] = (b->castle & 4) ? 1.0f : 0.0f;
        ctx[3] = (b->castle & 8) ? 1.0f : 0.0f;
    } else {
        ctx[0] = (b->castle & 4) ? 1.0f : 0.0f;
        ctx[1] = (b->castle & 8) ? 1.0f : 0.0f;
        ctx[2] = (b->castle & 1) ? 1.0f : 0.0f;
        ctx[3] = (b->castle & 2) ? 1.0f : 0.0f;
    }

    ctx[4] = (tc->enemy_atk & (1ULL << tc->us_ksq)) ? 1.0f : 0.0f;
    ctx[5] = tc->phase;

    int dp = popcount64(b->bb[us][PAWN])   - popcount64(b->bb[them][PAWN]);
    int dn = popcount64(b->bb[us][KNIGHT]) - popcount64(b->bb[them][KNIGHT]);
    int db = popcount64(b->bb[us][BISHOP]) - popcount64(b->bb[them][BISHOP]);
    int dr = popcount64(b->bb[us][ROOK])   - popcount64(b->bb[them][ROOK]);
    int dq = popcount64(b->bb[us][QUEEN])  - popcount64(b->bb[them][QUEEN]);
    ctx[6]  = (float)dp * 0.25f;
    ctx[7]  = (float)dn * 0.5f;
    ctx[8]  = (float)db * 0.5f;
    ctx[9]  = (float)dr * 0.5f;
    ctx[10] = (float)dq;
    ctx[11] = v_tanhf((float)tc->material_cp / 500.0f);

    ctx[12] = (popcount64(b->bb[us][BISHOP]) >= 2) ? 1.0f : 0.0f;
    ctx[13] = (popcount64(b->bb[them][BISHOP]) >= 2) ? 1.0f : 0.0f;
    ctx[14] = (float)popcount64(tc->our_passed_bb) * 0.25f;
    ctx[15] = (float)popcount64(tc->enemy_passed_bb) * 0.25f;

    uint64_t us_ring = KING_ATK[tc->us_ksq];
    ctx[16] = (float)popcount64(us_ring & b->bb[us][PAWN]) * 0.333f;
    ctx[17] = (float)popcount64(KING_ATK[tc->enemy_ksq] & b->bb[them][PAWN]) * 0.333f;
    ctx[18] = (float)popcount64(us_ring & tc->enemy_atk) * 0.125f;
    ctx[19] = (float)popcount64(KING_ATK[tc->enemy_ksq] & tc->our_atk) * 0.125f;

    const uint64_t CENTER4  = 0x0000001818000000ULL;
    const uint64_t CENTER16 = 0x00003C3C3C3C0000ULL;
    ctx[20] = (float)(popcount64(tc->our_atk & CENTER4) * 2 + popcount64(tc->our_atk & CENTER16)) * 0.0625f;
    ctx[21] = (float)(popcount64(tc->enemy_atk & CENTER4) * 2 + popcount64(tc->enemy_atk & CENTER16)) * 0.0625f;

    ctx[22] = (b->last_cap != NO_PIECE) ? 1.0f : 0.0f;
    ctx[23] = v_clampf((float)b->halfmove * 0.02f, 0.0f, 1.0f);

    for (int i = 0; i < ELO_RBF_DIM; i++) ctx[24 + i] = elo_rbf[i];

    // V2 Time Control & Clock Pressure & Hanging Context (32..39)
    int tcc = (tc_class >= 0 && tc_class <= 2) ? tc_class : TC_BLITZ;
    ctx[32 + tcc] = 1.0f; // 32=bullet, 33=blitz, 34=rapid

    float clk_s = (time_left_ms > 0) ? ((float)time_left_ms * 0.001f) : 180.0f;
    ctx[35] = (clk_s < 8.0f) ? 1.0f : 0.0f;                         // Panic (<8s)
    ctx[36] = (clk_s >= 8.0f && clk_s <= 30.0f) ? 1.0f : 0.0f;      // Stress (8-30s)
    ctx[37] = v_clampf(v_logf(clk_s + 1.0f) / 6.5f, 0.0f, 1.0f);    // Smooth log clock
    ctx[38] = v_clampf((float)popcount64(tc->our_hanging) * 0.5f, 0.0f, 1.5f);
    ctx[39] = v_clampf((float)popcount64(tc->enemy_hanging) * 0.5f, 0.0f, 1.5f);

    return n_active;
}

static const float PIECE_VAL_NORM[7] = {0.11f, 0.35f, 0.36f, 0.55f, 1.0f, 1.0f, 0.0f};

static inline int sq_cheb_dist(int a, int b) {
    int dr = (a >> 3) - (b >> 3); if (dr < 0) dr = -dr;
    int df = (a & 7) - (b & 7);   if (df < 0) df = -df;
    return dr > df ? dr : df;
}

static void extract_move_features(
    const Board *b,
    Move m,
    const PosTacCache *tc,
    float f[MOVE_FEAT_DIM]
) {
    for (int i = 0; i < MOVE_FEAT_DIM; i++) f[i] = 0.0f;

    int us = b->side;
    int them = us ^ 1;
    int from = move_from(m);
    int to = move_to(m);
    int pc = move_piece(m);
    int cap = move_cap(m);
    int promo = move_promo(m);
    int flags = move_flags(m);

    int rfrom = rel_sq(from, us);
    int rto = rel_sq(to, us);
    int fr = rfrom >> 3, ff = rfrom & 7;
    int tr = rto >> 3, tf = rto & 7;

    // 0..5 piece moved
    f[pc] = 1.0f;
    // 6..12 captured piece (6=none, 7..12 = P..K)
    f[6 + (cap == NO_PIECE ? 0 : (cap + 1))] = 1.0f;
    // 13..16 promotion
    if (promo == QUEEN) f[13] = 1.0f;
    else if (promo == ROOK) f[14] = 1.0f;
    else if (promo == BISHOP) f[15] = 1.0f;
    else if (promo == KNIGHT) f[16] = 1.0f;
    // 17..19 castling / ep
    if (flags == MF_CASTLE) {
        if (tf == 6) f[17] = 1.0f;
        else f[18] = 1.0f;
    } else if (flags == MF_EP) {
        f[19] = 1.0f;
    }

    // 20 recapture
    if (b->last_to == to && cap != NO_PIECE) f[20] = 1.0f;

    // 21 escaping attacked piece
    uint64_t from_bb = 1ULL << from;
    uint64_t to_bb = 1ULL << to;
    if (tc->enemy_atk & from_bb) {
        int undef = !(tc->our_atk & from_bb);
        f[21] = PIECE_VAL_NORM[pc] * (undef ? 1.5f : 0.7f);
    }

    // 22..25 SEE
    int see = 0;
    if (cap != NO_PIECE || promo != NO_PIECE || (tc->enemy_atk & to_bb)) {
        see = see_eval(b, m);
    }
    f[22] = v_clampf((float)see / 500.0f, -2.0f, 2.0f);
    if (see > 50) f[23] = 1.0f;
    else if (cap != NO_PIECE && see >= -30) f[24] = 1.0f;
    else if (see < -60) f[25] = 1.0f;

    // 26..28 destination safety
    if (tc->enemy_pawn_atk & to_bb) f[26] = 1.0f;
    if ((tc->enemy_atk & to_bb) && !(tc->our_atk & to_bb)) f[27] = PIECE_VAL_NORM[pc];
    if (tc->our_atk & to_bb) f[28] = 1.0f;

    // Post-move piece attacks
    int placed = (promo != NO_PIECE) ? promo : pc;
    uint64_t new_occ = (b->occ[2] ^ from_bb) | to_bb;
    if (flags == MF_EP) {
        int csq = (us == WHITE) ? (to - 8) : (to + 8);
        new_occ ^= (1ULL << csq);
    }
    uint64_t post_atk = piece_attacks_at(placed, us, to, new_occ);

    // 29..30 Direct / discovered check & mate-in-1
    int gives_chk = (post_atk & b->bb[them][KING]) ? 1 : 0;
    if (!gives_chk && b->bb[them][KING]) {
        if (LINE_BB[tc->enemy_ksq][from] & from_bb) {
            uint64_t our_rq = (b->bb[us][ROOK] | b->bb[us][QUEEN]) & ~from_bb;
            uint64_t our_bq = (b->bb[us][BISHOP] | b->bb[us][QUEEN]) & ~from_bb;
            if ((rook_attacks(tc->enemy_ksq, new_occ) & our_rq) ||
                (bishop_attacks(tc->enemy_ksq, new_occ) & our_bq)) {
                gives_chk = 1;
            }
        }
    }
    if (gives_chk) {
        f[29] = 1.0f;
        Board nb = *b;
        board_make_move(&nb, m);
        Move opp_m[256];
        if (gen_legal_moves(&nb, opp_m) == 0) f[30] = 1.0f;
    }

    // 31..32 threat / fork creation
    uint64_t enemy_targets = post_atk & (b->occ[them] & ~to_bb);
    int threat_cnt = 0;
    int higher_threat = 0;
    while (enemy_targets) {
        int esq = pop_lsb(&enemy_targets);
        int ept = b->piece[esq] % 6;
        if (ept == KING) { threat_cnt++; continue; }
        if (SEE_VAL[ept] > SEE_VAL[placed] || !(tc->enemy_atk & (1ULL << esq))) {
            higher_threat = 1;
            threat_cnt++;
        } else if (ept >= KNIGHT) {
            threat_cnt++;
        }
    }
    if (higher_threat) f[31] = 1.0f;
    if (threat_cnt >= 2) f[32] = 1.0f;

    // 33 king zone attack
    if (post_atk & tc->enemy_king_ring) f[33] = 1.0f;

    // 34 center square
    if ((tf == 3 || tf == 4) && (tr == 3 || tr == 4)) f[34] = 1.0f;
    else if ((tf >= 2 && tf <= 5) && (tr >= 2 && tr <= 5)) f[34] = 0.5f;

    // 35 development from back rank
    if ((pc == KNIGHT || pc == BISHOP) && fr == 0 && tr > 0 && tc->phase > 0.4f) f[35] = 1.0f;

    // 36 forward progress & 37 move distance
    f[36] = (float)(tr - fr) / 7.0f;
    f[37] = (float)sq_cheb_dist(rfrom, rto) / 7.0f;

    // 38 passed pawn / advanced pawn
    if (pc == PAWN) {
        if (!(PASSED_MASK[us][to] & tc->enemy_pawns)) f[38] = (tr >= 5) ? 1.0f : 0.6f;
        else if (tr >= 5) f[38] = 0.4f;
    }

    // 39 rook to open/semi-open file
    if (pc == ROOK) {
        if (!(tc->all_pawns & FILE_MASK[tf])) f[39] = 1.0f;
        else if (!(tc->our_pawns & FILE_MASK[tf])) f[39] = 0.5f;
    }

    // ================= V2 HIGH-SIGNAL HUMAN RELATIONAL FEATURES (40..55) =================
    if (b->last_to >= 0 && b->last_to < 64) {
        // 40: attacks opponent's just-moved piece (chasing / counter-attacking last_to)
        if (post_atk & (1ULL << b->last_to)) f[40] = 1.0f;
        // 41: escaping a piece that opponent's last move just attacked!
        if (tc->last_to_atk & from_bb) f[41] = PIECE_VAL_NORM[pc];
        // 42: visual proximity of destination square to opponent's last move
        int d_last = sq_cheb_dist(to, b->last_to);
        f[42] = 1.0f - (float)d_last / 7.0f;
        // 43: intercepts/blocks ray or aligns on same file/rank with last_to
        if ((to & 7) == (b->last_to & 7) || (to >> 3) == (b->last_to >> 3)) f[43] = 1.0f;
    }

    // 44: defends one of our currently hanging pieces
    if (tc->our_hanging && (post_atk & (tc->our_hanging & ~from_bb))) f[44] = 1.0f;

    // 45..46: piece trading & queen trade
    if (cap != NO_PIECE && pc >= KNIGHT && pc <= QUEEN && cap >= KNIGHT && cap <= QUEEN) {
        int diff = SEE_VAL[pc] - SEE_VAL[cap];
        if (diff < 0) diff = -diff;
        if (diff <= 40 && see >= -40) f[45] = 1.0f;
        if (pc == QUEEN && cap == QUEEN) f[46] = 1.0f;
    }

    // 47..48: pawn tension resolution vs tension creation
    if (pc == PAWN) {
        if (cap == PAWN) f[47] = 1.0f;
        else if (PAWN_ATK[us][from] & tc->enemy_pawns) f[47] = 0.6f; // push past pawn tension
        if (cap == NO_PIECE && (PAWN_ATK[us][to] & tc->enemy_pawns)) f[48] = 1.0f;
    }

    // 49..50: Endgame king activation & passed pawn pursuit
    if (pc == KING && tc->phase < 0.40f) {
        float c_from = v_absf((float)fr - 3.5f) + v_absf((float)ff - 3.5f);
        float c_to   = v_absf((float)tr - 3.5f) + v_absf((float)tf - 3.5f);
        f[49] = v_clampf((c_from - c_to) * 0.5f, -1.0f, 1.0f);
        uint64_t all_pass = tc->our_passed_bb | tc->enemy_passed_bb;
        if (all_pass) {
            int psq = lsb64(all_pass);
            int d0 = sq_cheb_dist(from, psq);
            int d1 = sq_cheb_dist(to, psq);
            f[50] = (float)(d0 - d1) * 0.5f;
        }
    }

    // 51: pawn pushing to 6th or 7th rank
    if (pc == PAWN && tr >= 5) f[51] = (tr == 6) ? 1.0f : 0.6f;

    // 52: bishop on long diagonal / fianchetto
    if (pc == BISHOP && (tr == tf || tr + tf == 7)) f[52] = 1.0f;

    // 53: knight outpost (rank 4-6, defended by own pawn, safe from enemy pawn)
    if (pc == KNIGHT && tr >= 3 && tr <= 5 && (tc->our_pawn_atk & to_bb) && !(tc->enemy_pawn_atk & to_bb))
        f[53] = 1.0f;

    // 54: connects rooks (back-rank clearance or rook alignment)
    if (pc == ROOK && (post_atk & (b->bb[us][ROOK] & ~from_bb))) f[54] = 1.0f;

    // 55: destination square protected by our pawn
    if (tc->our_pawn_atk & to_bb) f[55] = 1.0f;
}

#endif // VIATO_FEATURES_H
