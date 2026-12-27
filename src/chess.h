#ifndef VIATO_CHESS_H
#define VIATO_CHESS_H

#include <stdint.h>
#include <stddef.h>

#define WHITE 0
#define BLACK 1

#define PAWN   0
#define KNIGHT 1
#define BISHOP 2
#define ROOK   3
#define QUEEN  4
#define KING   5
#define NO_PIECE 6

// Move encoding (uint32_t):
// bits 0..5   : from (0..63)
// bits 6..11  : to (0..63)
// bits 12..14 : piece moved (0..5)
// bits 15..17 : captured piece (0..5, 6=none)
// bits 18..20 : promo piece (0..5, 6=none)
// bits 21..23 : flags (1=ep, 2=castle, 4=double_push)
#define MF_NONE   0
#define MF_EP     1
#define MF_CASTLE 2
#define MF_DPUSH  4

typedef uint32_t Move;

static inline Move make_move(int from, int to, int piece, int cap, int promo, int flags) {
    return (uint32_t)(from | (to << 6) | (piece << 12) | (cap << 15) | (promo << 18) | (flags << 21));
}
static inline int move_from(Move m)  { return (int)(m & 63u); }
static inline int move_to(Move m)    { return (int)((m >> 6) & 63u); }
static inline int move_piece(Move m) { return (int)((m >> 12) & 7u); }
static inline int move_cap(Move m)   { return (int)((m >> 15) & 7u); }
static inline int move_promo(Move m) { return (int)((m >> 18) & 7u); }
static inline int move_flags(Move m) { return (int)((m >> 21) & 7u); }

static inline int popcount64(uint64_t x) { return __builtin_popcountll(x); }
static inline int lsb64(uint64_t x) { return __builtin_ctzll(x); }
static inline int msb64(uint64_t x) { return 63 - __builtin_clzll(x); }
static inline int pop_lsb(uint64_t *x) {
    int s = __builtin_ctzll(*x);
    *x &= *x - 1;
    return s;
}

typedef struct {
    uint64_t bb[2][6];
    uint64_t occ[3]; // 0=white, 1=black, 2=both
    uint8_t  piece[64]; // 0..5=white P..K, 6..11=black P..K, 12=empty
    uint8_t  side;      // 0=white, 1=black
    uint8_t  castle;    // 1=WK, 2=WQ, 4=BK, 8=BQ
    int8_t   ep_sq;     // -1 or 0..63
    uint8_t  halfmove;
    uint16_t fullmove;
    int8_t   last_from;
    int8_t   last_to;
    uint8_t  last_cap;  // 0..5 or 6=none
    uint8_t  pad_;
    uint64_t hash;
} Board;

static uint64_t KNIGHT_ATK[64];
static uint64_t KING_ATK[64];
static uint64_t PAWN_ATK[2][64];
static uint64_t RAY_ATK[8][64]; // 0:N,1:S,2:E,3:W,4:NE,5:NW,6:SE,7:SW
static uint64_t BETWEEN_BB[64][64];
static uint64_t LINE_BB[64][64];
static uint64_t FILE_MASK[8];
static uint64_t RANK_MASK[8];
static uint64_t PASSED_MASK[2][64];
static uint64_t ADJ_FILES[8];

static uint64_t ZOB_PIECE[12][64];
static uint64_t ZOB_SIDE;
static uint64_t ZOB_CASTLE[16];
static uint64_t ZOB_EP[9]; // 0..7 file, 8=none

static int viato_tables_ready = 0;

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void chess_init(void) {
    if (viato_tables_ready) return;
    viato_tables_ready = 1;

    for (int f = 0; f < 8; f++) {
        FILE_MASK[f] = 0x0101010101010101ULL << f;
        RANK_MASK[f] = 0xFFULL << (f * 8);
    }
    for (int f = 0; f < 8; f++) {
        uint64_t m = 0;
        if (f > 0) m |= FILE_MASK[f - 1];
        if (f < 7) m |= FILE_MASK[f + 1];
        ADJ_FILES[f] = m;
    }

    static const int kn_dr[8] = {-2,-2,-1,-1, 1, 1, 2, 2};
    static const int kn_df[8] = {-1, 1,-2, 2,-2, 2,-1, 1};
    static const int ki_dr[8] = {-1,-1,-1, 0, 0, 1, 1, 1};
    static const int ki_df[8] = {-1, 0, 1,-1, 1,-1, 0, 1};
    // 0:N(+8), 1:S(-8), 2:E(+1), 3:W(-1), 4:NE(+9), 5:NW(+7), 6:SE(-7), 7:SW(-9)
    static const int r_dr[8]  = { 1,-1, 0, 0, 1, 1,-1,-1};
    static const int r_df[8]  = { 0, 0, 1,-1, 1,-1, 1,-1};

    for (int sq = 0; sq < 64; sq++) {
        int r = sq >> 3, f = sq & 7;
        uint64_t ka = 0, kia = 0;
        for (int i = 0; i < 8; i++) {
            int nr = r + kn_dr[i], nf = f + kn_df[i];
            if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) ka |= 1ULL << (nr * 8 + nf);
            int kr = r + ki_dr[i], kf = f + ki_df[i];
            if (kr >= 0 && kr < 8 && kf >= 0 && kf < 8) kia |= 1ULL << (kr * 8 + kf);
        }
        KNIGHT_ATK[sq] = ka;
        KING_ATK[sq] = kia;

        uint64_t wpa = 0, bpa = 0;
        if (r < 7) {
            if (f > 0) wpa |= 1ULL << ((r + 1) * 8 + f - 1);
            if (f < 7) wpa |= 1ULL << ((r + 1) * 8 + f + 1);
        }
        if (r > 0) {
            if (f > 0) bpa |= 1ULL << ((r - 1) * 8 + f - 1);
            if (f < 7) bpa |= 1ULL << ((r - 1) * 8 + f + 1);
        }
        PAWN_ATK[WHITE][sq] = wpa;
        PAWN_ATK[BLACK][sq] = bpa;

        for (int d = 0; d < 8; d++) {
            uint64_t ray = 0;
            int cr = r + r_dr[d], cf = f + r_df[d];
            while (cr >= 0 && cr < 8 && cf >= 0 && cf < 8) {
                ray |= 1ULL << (cr * 8 + cf);
                cr += r_dr[d];
                cf += r_df[d];
            }
            RAY_ATK[d][sq] = ray;
        }

        uint64_t wp = 0, bp = 0;
        uint64_t fspan = FILE_MASK[f] | ADJ_FILES[f];
        for (int rr = r + 1; rr < 8; rr++) wp |= RANK_MASK[rr] & fspan;
        for (int rr = r - 1; rr >= 0; rr--) bp |= RANK_MASK[rr] & fspan;
        PASSED_MASK[WHITE][sq] = wp;
        PASSED_MASK[BLACK][sq] = bp;
    }

    for (int a = 0; a < 64; a++) {
        for (int b = 0; b < 64; b++) {
            BETWEEN_BB[a][b] = 0;
            LINE_BB[a][b] = 0;
            if (a == b) continue;
            int ra = a >> 3, fa = a & 7;
            int rb = b >> 3, fb = b & 7;
            int dr = rb - ra, df = fb - fa;
            int sr = (dr > 0) - (dr < 0);
            int sf = (df > 0) - (df < 0);
            if (dr == 0 || df == 0 || (dr == df) || (dr == -df)) {
                uint64_t between = 0;
                int cr = ra + sr, cf = fa + sf;
                while (cr != rb || cf != fb) {
                    between |= 1ULL << (cr * 8 + cf);
                    cr += sr; cf += sf;
                }
                BETWEEN_BB[a][b] = between;
                uint64_t line = (1ULL << a) | (1ULL << b) | between;
                cr = ra - sr; cf = fa - sf;
                while (cr >= 0 && cr < 8 && cf >= 0 && cf < 8) {
                    line |= 1ULL << (cr * 8 + cf);
                    cr -= sr; cf -= sf;
                }
                cr = rb + sr; cf = fb + sf;
                while (cr >= 0 && cr < 8 && cf >= 0 && cf < 8) {
                    line |= 1ULL << (cr * 8 + cf);
                    cr += sr; cf += sf;
                }
                LINE_BB[a][b] = line;
            }
        }
    }

    uint64_t seed = 0x564941544F434853ULL; // "VIATOCHS"
    for (int p = 0; p < 12; p++)
        for (int sq = 0; sq < 64; sq++)
            ZOB_PIECE[p][sq] = splitmix64_next(&seed);
    ZOB_SIDE = splitmix64_next(&seed);
    for (int i = 0; i < 16; i++) ZOB_CASTLE[i] = splitmix64_next(&seed);
    for (int i = 0; i < 9; i++)  ZOB_EP[i] = splitmix64_next(&seed);
}

// Positive rays: N(0), E(2), NE(4), NW(5) -> use lsb
// Negative rays: S(1), W(3), SE(6), SW(7) -> use msb
static inline uint64_t rook_attacks(int sq, uint64_t occ) {
    uint64_t atk = 0, b;
    b = RAY_ATK[0][sq] & occ; atk |= RAY_ATK[0][sq] ^ (b ? RAY_ATK[0][lsb64(b)] : 0ULL);
    b = RAY_ATK[2][sq] & occ; atk |= RAY_ATK[2][sq] ^ (b ? RAY_ATK[2][lsb64(b)] : 0ULL);
    b = RAY_ATK[1][sq] & occ; atk |= RAY_ATK[1][sq] ^ (b ? RAY_ATK[1][msb64(b)] : 0ULL);
    b = RAY_ATK[3][sq] & occ; atk |= RAY_ATK[3][sq] ^ (b ? RAY_ATK[3][msb64(b)] : 0ULL);
    return atk;
}

static inline uint64_t bishop_attacks(int sq, uint64_t occ) {
    uint64_t atk = 0, b;
    b = RAY_ATK[4][sq] & occ; atk |= RAY_ATK[4][sq] ^ (b ? RAY_ATK[4][lsb64(b)] : 0ULL);
    b = RAY_ATK[5][sq] & occ; atk |= RAY_ATK[5][sq] ^ (b ? RAY_ATK[5][lsb64(b)] : 0ULL);
    b = RAY_ATK[6][sq] & occ; atk |= RAY_ATK[6][sq] ^ (b ? RAY_ATK[6][msb64(b)] : 0ULL);
    b = RAY_ATK[7][sq] & occ; atk |= RAY_ATK[7][sq] ^ (b ? RAY_ATK[7][msb64(b)] : 0ULL);
    return atk;
}

static inline uint64_t queen_attacks(int sq, uint64_t occ) {
    return rook_attacks(sq, occ) | bishop_attacks(sq, occ);
}

static inline uint64_t attackers_to(const Board *b, int sq, uint64_t occ) {
    return (PAWN_ATK[BLACK][sq] & b->bb[WHITE][PAWN]) |
           (PAWN_ATK[WHITE][sq] & b->bb[BLACK][PAWN]) |
           (KNIGHT_ATK[sq]      & (b->bb[WHITE][KNIGHT] | b->bb[BLACK][KNIGHT])) |
           (KING_ATK[sq]        & (b->bb[WHITE][KING]   | b->bb[BLACK][KING])) |
           (bishop_attacks(sq, occ) & (b->bb[WHITE][BISHOP] | b->bb[BLACK][BISHOP] | b->bb[WHITE][QUEEN] | b->bb[BLACK][QUEEN])) |
           (rook_attacks(sq, occ)   & (b->bb[WHITE][ROOK]   | b->bb[BLACK][ROOK]   | b->bb[WHITE][QUEEN] | b->bb[BLACK][QUEEN]));
}

static inline int is_sq_attacked(const Board *b, int sq, int by_side) {
    if (PAWN_ATK[by_side ^ 1][sq] & b->bb[by_side][PAWN]) return 1;
    if (KNIGHT_ATK[sq] & b->bb[by_side][KNIGHT]) return 1;
    if (KING_ATK[sq]   & b->bb[by_side][KING]) return 1;
    uint64_t bq = b->bb[by_side][BISHOP] | b->bb[by_side][QUEEN];
    if (bq && (bishop_attacks(sq, b->occ[2]) & bq)) return 1;
    uint64_t rq = b->bb[by_side][ROOK] | b->bb[by_side][QUEEN];
    if (rq && (rook_attacks(sq, b->occ[2]) & rq)) return 1;
    return 0;
}

static inline int in_check(const Board *b, int side) {
    if (!b->bb[side][KING]) return 0;
    return is_sq_attacked(b, lsb64(b->bb[side][KING]), side ^ 1);
}

static uint64_t compute_hash(const Board *b) {
    uint64_t h = 0;
    for (int sq = 0; sq < 64; sq++) {
        if (b->piece[sq] < 12) h ^= ZOB_PIECE[b->piece[sq]][sq];
    }
    if (b->side == BLACK) h ^= ZOB_SIDE;
    h ^= ZOB_CASTLE[b->castle & 15];
    h ^= ZOB_EP[b->ep_sq >= 0 ? (b->ep_sq & 7) : 8];
    return h;
}

static void board_clear(Board *b) {
    for (int c = 0; c < 2; c++)
        for (int p = 0; p < 6; p++) b->bb[c][p] = 0;
    b->occ[0] = b->occ[1] = b->occ[2] = 0;
    for (int sq = 0; sq < 64; sq++) b->piece[sq] = 12;
    b->side = WHITE;
    b->castle = 0;
    b->ep_sq = -1;
    b->halfmove = 0;
    b->fullmove = 1;
    b->last_from = -1;
    b->last_to = -1;
    b->last_cap = NO_PIECE;
    b->hash = 0;
}

static int board_from_fen(Board *b, const char *fen) {
    chess_init();
    board_clear(b);
    int r = 7, f = 0;
    const char *p = fen;
    while (*p == ' ') p++;
    while (*p && *p != ' ') {
        char c = *p++;
        if (c == '/') { r--; f = 0; continue; }
        if (c >= '1' && c <= '8') { f += (c - '0'); continue; }
        int side = (c >= 'a') ? BLACK : WHITE;
        int pt = -1;
        switch (c | 32) {
            case 'p': pt = PAWN; break;
            case 'n': pt = KNIGHT; break;
            case 'b': pt = BISHOP; break;
            case 'r': pt = ROOK; break;
            case 'q': pt = QUEEN; break;
            case 'k': pt = KING; break;
            default: return 0;
        }
        if (r < 0 || r > 7 || f < 0 || f > 7) return 0;
        int sq = r * 8 + f;
        b->bb[side][pt] |= (1ULL << sq);
        b->occ[side] |= (1ULL << sq);
        b->piece[sq] = (uint8_t)(side * 6 + pt);
        f++;
    }
    b->occ[2] = b->occ[0] | b->occ[1];
    while (*p == ' ') p++;
    b->side = (*p == 'b') ? BLACK : WHITE;
    if (*p) p++;
    while (*p == ' ') p++;
    while (*p && *p != ' ') {
        char c = *p++;
        if (c == 'K') b->castle |= 1;
        else if (c == 'Q') b->castle |= 2;
        else if (c == 'k') b->castle |= 4;
        else if (c == 'q') b->castle |= 8;
    }
    while (*p == ' ') p++;
    if (*p >= 'a' && *p <= 'h' && p[1] >= '1' && p[1] <= '8') {
        b->ep_sq = (int8_t)((p[1] - '1') * 8 + (*p - 'a'));
        p += 2;
    } else {
        b->ep_sq = -1;
        while (*p && *p != ' ') p++;
    }
    while (*p == ' ') p++;
    int hm = 0;
    while (*p >= '0' && *p <= '9') { hm = hm * 10 + (*p - '0'); p++; }
    b->halfmove = (uint8_t)(hm > 255 ? 255 : hm);
    while (*p == ' ') p++;
    int fm = 0;
    while (*p >= '0' && *p <= '9') { fm = fm * 10 + (*p - '0'); p++; }
    b->fullmove = (uint16_t)(fm > 0 ? fm : 1);
    b->hash = compute_hash(b);
    return 1;
}

static void board_startpos(Board *b) {
    board_from_fen(b, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
}

static int board_to_fen(const Board *b, char *out) {
    static const char PC[12] = {'P','N','B','R','Q','K','p','n','b','r','q','k'};
    char *q = out;
    for (int r = 7; r >= 0; r--) {
        int empty = 0;
        for (int f = 0; f < 8; f++) {
            uint8_t pc = b->piece[r * 8 + f];
            if (pc == 12) { empty++; }
            else {
                if (empty) { *q++ = (char)('0' + empty); empty = 0; }
                *q++ = PC[pc];
            }
        }
        if (empty) *q++ = (char)('0' + empty);
        if (r > 0) *q++ = '/';
    }
    *q++ = ' ';
    *q++ = (b->side == WHITE) ? 'w' : 'b';
    *q++ = ' ';
    if (!b->castle) *q++ = '-';
    else {
        if (b->castle & 1) *q++ = 'K';
        if (b->castle & 2) *q++ = 'Q';
        if (b->castle & 4) *q++ = 'k';
        if (b->castle & 8) *q++ = 'q';
    }
    *q++ = ' ';
    if (b->ep_sq < 0) *q++ = '-';
    else {
        *q++ = (char)('a' + (b->ep_sq & 7));
        *q++ = (char)('1' + (b->ep_sq >> 3));
    }
    *q++ = ' ';
    // halfmove
    int v = b->halfmove;
    char tmp[8]; int n = 0;
    if (v == 0) *q++ = '0';
    else { while (v) { tmp[n++] = (char)('0' + (v % 10)); v /= 10; } while (n--) *q++ = tmp[n]; }
    *q++ = ' ';
    v = b->fullmove; n = 0;
    if (v == 0) *q++ = '1';
    else { while (v) { tmp[n++] = (char)('0' + (v % 10)); v /= 10; } while (n--) *q++ = tmp[n]; }
    *q = '\0';
    return (int)(q - out);
}

static const uint8_t CASTLE_MASK[64] = {
    13,15,15,15,12,15,15,14,
    15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,
     7,15,15,15, 3,15,15,11
};

static inline void board_make_move(Board *b, Move m) {
    int us = b->side;
    int them = us ^ 1;
    int from = move_from(m);
    int to = move_to(m);
    int pc = move_piece(m);
    int cap = move_cap(m);
    int promo = move_promo(m);
    int flags = move_flags(m);

    uint64_t h = b->hash;
    h ^= ZOB_CASTLE[b->castle & 15];
    h ^= ZOB_EP[b->ep_sq >= 0 ? (b->ep_sq & 7) : 8];

    uint64_t from_bb = 1ULL << from;
    uint64_t to_bb = 1ULL << to;

    b->bb[us][pc] ^= from_bb;
    b->occ[us] ^= from_bb;
    b->piece[from] = 12;
    h ^= ZOB_PIECE[us * 6 + pc][from];

    if (flags == MF_EP) {
        int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
        uint64_t cap_bb = 1ULL << cap_sq;
        b->bb[them][PAWN] ^= cap_bb;
        b->occ[them] ^= cap_bb;
        b->piece[cap_sq] = 12;
        h ^= ZOB_PIECE[them * 6 + PAWN][cap_sq];
    } else if (cap != NO_PIECE) {
        b->bb[them][cap] ^= to_bb;
        b->occ[them] ^= to_bb;
        h ^= ZOB_PIECE[them * 6 + cap][to];
    }

    int placed = (promo != NO_PIECE) ? promo : pc;
    b->bb[us][placed] |= to_bb;
    b->occ[us] |= to_bb;
    b->piece[to] = (uint8_t)(us * 6 + placed);
    h ^= ZOB_PIECE[us * 6 + placed][to];

    if (flags == MF_CASTLE) {
        int rfrom, rto;
        if (to == 6)       { rfrom = 7;  rto = 5;  }
        else if (to == 2)  { rfrom = 0;  rto = 3;  }
        else if (to == 62) { rfrom = 63; rto = 61; }
        else               { rfrom = 56; rto = 59; }
        uint64_t rbb = (1ULL << rfrom) | (1ULL << rto);
        b->bb[us][ROOK] ^= rbb;
        b->occ[us] ^= rbb;
        b->piece[rfrom] = 12;
        b->piece[rto] = (uint8_t)(us * 6 + ROOK);
        h ^= ZOB_PIECE[us * 6 + ROOK][rfrom];
        h ^= ZOB_PIECE[us * 6 + ROOK][rto];
    }

    b->occ[2] = b->occ[0] | b->occ[1];
    b->castle &= CASTLE_MASK[from] & CASTLE_MASK[to];
    h ^= ZOB_CASTLE[b->castle & 15];

    if (flags == MF_DPUSH) {
        b->ep_sq = (int8_t)((from + to) >> 1);
    } else {
        b->ep_sq = -1;
    }
    h ^= ZOB_EP[b->ep_sq >= 0 ? (b->ep_sq & 7) : 8];

    if (pc == PAWN || cap != NO_PIECE) b->halfmove = 0;
    else if (b->halfmove < 255) b->halfmove++;

    if (us == BLACK) b->fullmove++;
    b->side = (uint8_t)them;
    h ^= ZOB_SIDE;

    b->last_from = (int8_t)from;
    b->last_to = (int8_t)to;
    b->last_cap = (uint8_t)cap;
    b->hash = h;
}

// Fast fully-legal move generator (handles pins, checks, EP legality, castling)
static int gen_legal_moves(const Board *b, Move *moves) {
    int n = 0;
    int us = b->side;
    int them = us ^ 1;
    uint64_t king_bb = b->bb[us][KING];
    if (!king_bb) return 0;
    int ksq = lsb64(king_bb);

    uint64_t occ = b->occ[2];
    uint64_t us_occ = b->occ[us];
    uint64_t them_occ = b->occ[them];

    // Checkers & pinned pieces
    uint64_t checkers = attackers_to(b, ksq, occ) & them_occ;
    int num_checks = popcount64(checkers);

    // King moves (always generated, checking safety with king removed from occ)
    uint64_t occ_no_k = occ ^ king_bb;
    uint64_t k_targets = KING_ATK[ksq] & ~us_occ;
    while (k_targets) {
        int to = pop_lsb(&k_targets);
        // Check if 'to' is attacked by 'them' with king removed
        if (PAWN_ATK[us][to] & b->bb[them][PAWN]) continue;
        if (KNIGHT_ATK[to] & b->bb[them][KNIGHT]) continue;
        if (KING_ATK[to] & b->bb[them][KING]) continue;
        if (bishop_attacks(to, occ_no_k) & (b->bb[them][BISHOP] | b->bb[them][QUEEN])) continue;
        if (rook_attacks(to, occ_no_k) & (b->bb[them][ROOK] | b->bb[them][QUEEN])) continue;
        int cap = (b->piece[to] < 12) ? (b->piece[to] % 6) : NO_PIECE;
        moves[n++] = make_move(ksq, to, KING, cap, NO_PIECE, MF_NONE);
    }

    if (num_checks >= 2) return n; // Double check: only king moves legal

    // Compute pinned pieces for 'us'
    uint64_t pinned = 0;
    uint64_t pinners = (rook_attacks(ksq, them_occ) & (b->bb[them][ROOK] | b->bb[them][QUEEN])) |
                       (bishop_attacks(ksq, them_occ) & (b->bb[them][BISHOP] | b->bb[them][QUEEN]));
    while (pinners) {
        int psq = pop_lsb(&pinners);
        uint64_t btw = BETWEEN_BB[ksq][psq] & us_occ;
        if (popcount64(btw) == 1) pinned |= btw;
    }

    uint64_t check_mask = ~0ULL;
    if (num_checks == 1) {
        int csq = lsb64(checkers);
        check_mask = (1ULL << csq) | BETWEEN_BB[ksq][csq];
    }

    // Castling (only when not in check)
    if (num_checks == 0) {
        if (us == WHITE) {
            if ((b->castle & 1) && !(occ & ((1ULL << 5) | (1ULL << 6))) &&
                !is_sq_attacked(b, 5, BLACK) && !is_sq_attacked(b, 6, BLACK)) {
                moves[n++] = make_move(4, 6, KING, NO_PIECE, NO_PIECE, MF_CASTLE);
            }
            if ((b->castle & 2) && !(occ & ((1ULL << 1) | (1ULL << 2) | (1ULL << 3))) &&
                !is_sq_attacked(b, 3, BLACK) && !is_sq_attacked(b, 2, BLACK)) {
                moves[n++] = make_move(4, 2, KING, NO_PIECE, NO_PIECE, MF_CASTLE);
            }
        } else {
            if ((b->castle & 4) && !(occ & ((1ULL << 61) | (1ULL << 62))) &&
                !is_sq_attacked(b, 61, WHITE) && !is_sq_attacked(b, 62, WHITE)) {
                moves[n++] = make_move(60, 62, KING, NO_PIECE, NO_PIECE, MF_CASTLE);
            }
            if ((b->castle & 8) && !(occ & ((1ULL << 57) | (1ULL << 58) | (1ULL << 59))) &&
                !is_sq_attacked(b, 59, WHITE) && !is_sq_attacked(b, 58, WHITE)) {
                moves[n++] = make_move(60, 58, KING, NO_PIECE, NO_PIECE, MF_CASTLE);
            }
        }
    }

    // Pawns
    uint64_t pawns = b->bb[us][PAWN];
    int push = (us == WHITE) ? 8 : -8;
    int promo_rank = (us == WHITE) ? 6 : 1;
    int start_rank = (us == WHITE) ? 1 : 6;
    while (pawns) {
        int from = pop_lsb(&pawns);
        uint64_t pin_mask = (pinned & (1ULL << from)) ? LINE_BB[ksq][from] : ~0ULL;
        int r = from >> 3;
        int to1 = from + push;
        if (!(occ & (1ULL << to1))) {
            uint64_t t1bb = 1ULL << to1;
            if (t1bb & check_mask & pin_mask) {
                if (r == promo_rank) {
                    moves[n++] = make_move(from, to1, PAWN, NO_PIECE, QUEEN, MF_NONE);
                    moves[n++] = make_move(from, to1, PAWN, NO_PIECE, ROOK, MF_NONE);
                    moves[n++] = make_move(from, to1, PAWN, NO_PIECE, BISHOP, MF_NONE);
                    moves[n++] = make_move(from, to1, PAWN, NO_PIECE, KNIGHT, MF_NONE);
                } else {
                    moves[n++] = make_move(from, to1, PAWN, NO_PIECE, NO_PIECE, MF_NONE);
                }
            }
            if (r == start_rank) {
                int to2 = from + 2 * push;
                if (!(occ & (1ULL << to2)) && ((1ULL << to2) & check_mask & pin_mask)) {
                    moves[n++] = make_move(from, to2, PAWN, NO_PIECE, NO_PIECE, MF_DPUSH);
                }
            }
        }
        uint64_t caps = PAWN_ATK[us][from] & them_occ & check_mask & pin_mask;
        while (caps) {
            int to = pop_lsb(&caps);
            int cap = b->piece[to] % 6;
            if (r == promo_rank) {
                moves[n++] = make_move(from, to, PAWN, cap, QUEEN, MF_NONE);
                moves[n++] = make_move(from, to, PAWN, cap, ROOK, MF_NONE);
                moves[n++] = make_move(from, to, PAWN, cap, BISHOP, MF_NONE);
                moves[n++] = make_move(from, to, PAWN, cap, KNIGHT, MF_NONE);
            } else {
                moves[n++] = make_move(from, to, PAWN, cap, NO_PIECE, MF_NONE);
            }
        }
        // En passant (verify full legality by simulating occ change)
        if (b->ep_sq >= 0 && (PAWN_ATK[us][from] & (1ULL << b->ep_sq))) {
            int to = b->ep_sq;
            int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
            uint64_t new_occ = (occ ^ (1ULL << from) ^ (1ULL << cap_sq)) | (1ULL << to);
            uint64_t enemy_rq = b->bb[them][ROOK] | b->bb[them][QUEEN];
            uint64_t enemy_bq = b->bb[them][BISHOP] | b->bb[them][QUEEN];
            // Also ensure if in check, EP actually resolves check (either captures checker or blocks)
            int resolves = (num_checks == 0) || ((1ULL << to) & check_mask) || ((1ULL << cap_sq) == checkers);
            if (resolves &&
                !(rook_attacks(ksq, new_occ) & enemy_rq) &&
                !(bishop_attacks(ksq, new_occ) & enemy_bq)) {
                moves[n++] = make_move(from, to, PAWN, PAWN, NO_PIECE, MF_EP);
            }
        }
    }

    // Knights (pinned knight can never move)
    uint64_t knights = b->bb[us][KNIGHT] & ~pinned;
    while (knights) {
        int from = pop_lsb(&knights);
        uint64_t targets = KNIGHT_ATK[from] & ~us_occ & check_mask;
        while (targets) {
            int to = pop_lsb(&targets);
            int cap = (b->piece[to] < 12) ? (b->piece[to] % 6) : NO_PIECE;
            moves[n++] = make_move(from, to, KNIGHT, cap, NO_PIECE, MF_NONE);
        }
    }

    // Bishops
    uint64_t bishops = b->bb[us][BISHOP];
    while (bishops) {
        int from = pop_lsb(&bishops);
        uint64_t pin_mask = (pinned & (1ULL << from)) ? LINE_BB[ksq][from] : ~0ULL;
        uint64_t targets = bishop_attacks(from, occ) & ~us_occ & check_mask & pin_mask;
        while (targets) {
            int to = pop_lsb(&targets);
            int cap = (b->piece[to] < 12) ? (b->piece[to] % 6) : NO_PIECE;
            moves[n++] = make_move(from, to, BISHOP, cap, NO_PIECE, MF_NONE);
        }
    }

    // Rooks
    uint64_t rooks = b->bb[us][ROOK];
    while (rooks) {
        int from = pop_lsb(&rooks);
        uint64_t pin_mask = (pinned & (1ULL << from)) ? LINE_BB[ksq][from] : ~0ULL;
        uint64_t targets = rook_attacks(from, occ) & ~us_occ & check_mask & pin_mask;
        while (targets) {
            int to = pop_lsb(&targets);
            int cap = (b->piece[to] < 12) ? (b->piece[to] % 6) : NO_PIECE;
            moves[n++] = make_move(from, to, ROOK, cap, NO_PIECE, MF_NONE);
        }
    }

    // Queens
    uint64_t queens = b->bb[us][QUEEN];
    while (queens) {
        int from = pop_lsb(&queens);
        uint64_t pin_mask = (pinned & (1ULL << from)) ? LINE_BB[ksq][from] : ~0ULL;
        uint64_t targets = queen_attacks(from, occ) & ~us_occ & check_mask & pin_mask;
        while (targets) {
            int to = pop_lsb(&targets);
            int cap = (b->piece[to] < 12) ? (b->piece[to] % 6) : NO_PIECE;
            moves[n++] = make_move(from, to, QUEEN, cap, NO_PIECE, MF_NONE);
        }
    }

    return n;
}

static inline int is_insufficient_material(const Board *b) {
    if (b->bb[0][PAWN] | b->bb[1][PAWN] | b->bb[0][ROOK] | b->bb[1][ROOK] | b->bb[0][QUEEN] | b->bb[1][QUEEN])
        return 0;
    int wn = popcount64(b->bb[0][KNIGHT]), bn = popcount64(b->bb[1][KNIGHT]);
    int wb = popcount64(b->bb[0][BISHOP]), bb = popcount64(b->bb[1][BISHOP]);
    int tot = wn + bn + wb + bb;
    if (tot <= 1) return 1; // K vs K, K+N vs K, K+B vs K
    if (tot == 2 && wb == 1 && bb == 1) {
        int s1 = lsb64(b->bb[0][BISHOP]);
        int s2 = lsb64(b->bb[1][BISHOP]);
        if ((((s1 >> 3) + (s1 & 7)) & 1) == (((s2 >> 3) + (s2 & 7)) & 1)) return 1;
    }
    return 0;
}

static const int SEE_VAL[7] = {100, 320, 330, 500, 900, 20000, 0};

// Static Exchange Evaluation (centipawns from mover's perspective)
static int see_eval(const Board *b, Move m) {
    int from = move_from(m);
    int to = move_to(m);
    int pc = move_piece(m);
    int cap = move_cap(m);
    int promo = move_promo(m);
    int flags = move_flags(m);

    int gain[32];
    int d = 0;
    gain[0] = SEE_VAL[cap];
    if (promo != NO_PIECE) {
        gain[0] += SEE_VAL[promo] - SEE_VAL[PAWN];
        pc = promo;
    }

    uint64_t occ = b->occ[2] ^ (1ULL << from);
    if (flags == MF_EP) {
        int cap_sq = (b->side == WHITE) ? (to - 8) : (to + 8);
        occ ^= (1ULL << cap_sq);
    }
    uint64_t attackers = attackers_to(b, to, occ) & occ;
    int side = b->side ^ 1;
    int on_sq = pc;

    while (d < 30) {
        uint64_t our_atk = attackers & b->occ[side];
        if (!our_atk) break;
        int pt;
        uint64_t sub = 0;
        for (pt = PAWN; pt <= KING; pt++) {
            sub = our_atk & b->bb[side][pt];
            if (sub) break;
        }
        if (!sub) break;
        int sq = lsb64(sub);
        d++;
        gain[d] = SEE_VAL[on_sq] - gain[d - 1];
        if (gain[d] < 0 && -gain[d - 1] < 0) {
            // pruning safe
        }
        on_sq = pt;
        occ ^= (1ULL << sq);
        attackers = attackers_to(b, to, occ) & occ;
        side ^= 1;
    }
    while (--d >= 0) {
        int neg = -gain[d + 1];
        if (neg < gain[d]) gain[d] = neg;
    }
    return gain[0];
}

// UCI string formatting & parsing
static int move_to_uci(Move m, char *out) {
    static const char PR[6] = {'p','n','b','r','q','k'};
    int from = move_from(m), to = move_to(m), promo = move_promo(m);
    out[0] = (char)('a' + (from & 7));
    out[1] = (char)('1' + (from >> 3));
    out[2] = (char)('a' + (to & 7));
    out[3] = (char)('1' + (to >> 3));
    if (promo != NO_PIECE && promo < 6) {
        out[4] = PR[promo];
        out[5] = '\0';
        return 5;
    }
    out[4] = '\0';
    return 4;
}

static Move parse_uci_move(const Board *b, const char *s) {
    if (!s || s[0] < 'a' || s[0] > 'h' || s[1] < '1' || s[1] > '8' ||
        s[2] < 'a' || s[2] > 'h' || s[3] < '1' || s[3] > '8') return 0;
    int from = (s[1] - '1') * 8 + (s[0] - 'a');
    int to   = (s[3] - '1') * 8 + (s[2] - 'a');
    int promo = NO_PIECE;
    if (s[4]) {
        switch (s[4] | 32) {
            case 'q': promo = QUEEN; break;
            case 'r': promo = ROOK; break;
            case 'b': promo = BISHOP; break;
            case 'n': promo = KNIGHT; break;
            default: break;
        }
    }
    Move list[256];
    int n = gen_legal_moves(b, list);
    for (int i = 0; i < n; i++) {
        if (move_from(list[i]) == from && move_to(list[i]) == to && move_promo(list[i]) == promo)
            return list[i];
    }
    return 0;
}

// SAN parser (handles O-O, O-O-O, disambiguation, captures, promotions, +/#/?/!)
static Move parse_san_move(const Board *b, const char *san, const Move *legal, int nlegal) {
    if (!san || !san[0]) return 0;
    // Strip trailing check/mate/annotations
    char buf[16];
    int len = 0;
    while (san[len] && len < 15) {
        char c = san[len];
        if (c == '+' || c == '#' || c == '!' || c == '?' || c == ' ' || c == '\n' || c == '\r') break;
        buf[len++] = c;
    }
    buf[len] = '\0';
    if (len < 2) return 0;

    // Castling
    if ((buf[0] == 'O' || buf[0] == '0') && buf[1] == '-') {
        int queenside = (len >= 5 && buf[3] == '-');
        int target_to = (b->side == WHITE) ? (queenside ? 2 : 6) : (queenside ? 58 : 62);
        for (int i = 0; i < nlegal; i++) {
            if (move_flags(legal[i]) == MF_CASTLE && move_to(legal[i]) == target_to) return legal[i];
        }
        return 0;
    }

    int idx = 0;
    int pt = PAWN;
    if (buf[0] == 'N') { pt = KNIGHT; idx = 1; }
    else if (buf[0] == 'B') { pt = BISHOP; idx = 1; }
    else if (buf[0] == 'R') { pt = ROOK; idx = 1; }
    else if (buf[0] == 'Q') { pt = QUEEN; idx = 1; }
    else if (buf[0] == 'K') { pt = KING; idx = 1; }

    int promo = NO_PIECE;
    if (len >= 2 && buf[len - 2] == '=') {
        char pc = buf[len - 1];
        if (pc == 'Q') promo = QUEEN;
        else if (pc == 'R') promo = ROOK;
        else if (pc == 'B') promo = BISHOP;
        else if (pc == 'N') promo = KNIGHT;
        len -= 2;
    } else if (len >= 3 && (buf[len - 1] == 'Q' || buf[len - 1] == 'R' || buf[len - 1] == 'B' || buf[len - 1] == 'N')) {
        char pc = buf[len - 1];
        if (pc == 'Q') promo = QUEEN;
        else if (pc == 'R') promo = ROOK;
        else if (pc == 'B') promo = BISHOP;
        else if (pc == 'N') promo = KNIGHT;
        len -= 1;
    }

    if (len < 2) return 0;
    int to_f = buf[len - 2] - 'a';
    int to_r = buf[len - 1] - '1';
    if (to_f < 0 || to_f > 7 || to_r < 0 || to_r > 7) return 0;
    int to = to_r * 8 + to_f;

    int dis_f = -1, dis_r = -1;
    for (int i = idx; i < len - 2; i++) {
        char c = buf[i];
        if (c == 'x') continue;
        if (c >= 'a' && c <= 'h') dis_f = c - 'a';
        else if (c >= '1' && c <= '8') dis_r = c - '1';
    }

    for (int i = 0; i < nlegal; i++) {
        Move m = legal[i];
        if (move_piece(m) != pt || move_to(m) != to || move_promo(m) != promo) continue;
        int ff = move_from(m) & 7, fr = move_from(m) >> 3;
        if (dis_f >= 0 && ff != dis_f) continue;
        if (dis_r >= 0 && fr != dis_r) continue;
        return m;
    }
    return 0;
}

static int move_to_san(const Board *b, Move m, char *out) {
    static const char PCH[6] = {'P','N','B','R','Q','K'};
    char *q = out;
    int from = move_from(m), to = move_to(m), pc = move_piece(m);
    int cap = move_cap(m), promo = move_promo(m), flags = move_flags(m);

    if (flags == MF_CASTLE) {
        if ((to & 7) == 6) { *q++ = 'O'; *q++ = '-'; *q++ = 'O'; }
        else { *q++ = 'O'; *q++ = '-'; *q++ = 'O'; *q++ = '-'; *q++ = 'O'; }
    } else {
        if (pc != PAWN) {
            *q++ = PCH[pc];
            Move list[256];
            int n = gen_legal_moves(b, list);
            int amb = 0, same_f = 0, same_r = 0;
            for (int i = 0; i < n; i++) {
                if (list[i] == m) continue;
                if (move_piece(list[i]) == pc && move_to(list[i]) == to) {
                    amb = 1;
                    if ((move_from(list[i]) & 7) == (from & 7)) same_f = 1;
                    if ((move_from(list[i]) >> 3) == (from >> 3)) same_r = 1;
                }
            }
            if (amb) {
                if (!same_f) *q++ = (char)('a' + (from & 7));
                else if (!same_r) *q++ = (char)('1' + (from >> 3));
                else { *q++ = (char)('a' + (from & 7)); *q++ = (char)('1' + (from >> 3)); }
            }
        } else if (cap != NO_PIECE) {
            *q++ = (char)('a' + (from & 7));
        }
        if (cap != NO_PIECE) *q++ = 'x';
        *q++ = (char)('a' + (to & 7));
        *q++ = (char)('1' + (to >> 3));
        if (promo != NO_PIECE) { *q++ = '='; *q++ = PCH[promo]; }
    }

    Board nb = *b;
    board_make_move(&nb, m);
    if (in_check(&nb, nb.side)) {
        Move next_m[256];
        int nn = gen_legal_moves(&nb, next_m);
        *q++ = (nn == 0) ? '#' : '+';
    }
    *q = '\0';
    return (int)(q - out);
}

#endif // VIATO_CHESS_H
