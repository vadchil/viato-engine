#ifndef VIATO_BOOK_H
#define VIATO_BOOK_H

#include "chess.h"
#include "features.h"

#define VIATO_BOOK_MAGIC 0x4B4F4F4254414956ULL // "VIATBOOK"
#define BOOK_MAX_MOVES   8

// Compact on-disk/in-memory opening book entry (48 bytes)
// Sorted by hash ascending for O(log N) binary search!
typedef struct {
    uint64_t hash;
    uint16_t move_u16;       // from | (to<<6) | (promo_code<<12) where promo 0=none,1=N,2=B,3=R,4=Q
    uint16_t total_count;
    uint16_t bracket_cnt[8]; // exact human move frequency in each of the 8 Elo brackets
    uint16_t wins;           // side-to-move wins
    uint16_t draws;          // draws
    uint16_t losses;         // side-to-move losses
    uint16_t pad_;
} BookEntry;

typedef struct {
    uint64_t magic;
    uint32_t version;
    uint32_t num_entries;
    float    clk_mean[8][3]; // empirical Lichess think-time mean (seconds) [bracket][phase]
    float    clk_std[8][3];  // empirical Lichess think-time std  (seconds) [bracket][phase]
} BookHeader;

static inline uint16_t pack_move_u16(Move m) {
    int p = move_promo(m);
    int pc = 0;
    if (p == KNIGHT) pc = 1;
    else if (p == BISHOP) pc = 2;
    else if (p == ROOK) pc = 3;
    else if (p == QUEEN) pc = 4;
    return (uint16_t)(move_from(m) | (move_to(m) << 6) | (pc << 12));
}

static inline Move match_move_u16(const Move *legal, int nlegal, uint16_t u16) {
    int from = u16 & 63;
    int to = (u16 >> 6) & 63;
    int pc = (u16 >> 12) & 7;
    int promo = NO_PIECE;
    if (pc == 1) promo = KNIGHT;
    else if (pc == 2) promo = BISHOP;
    else if (pc == 3) promo = ROOK;
    else if (pc == 4) promo = QUEEN;
    for (int i = 0; i < nlegal; i++) {
        if (move_from(legal[i]) == from && move_to(legal[i]) == to && move_promo(legal[i]) == promo)
            return legal[i];
    }
    return 0;
}

typedef struct {
    const BookHeader *hdr;
    const BookEntry  *entries;
    uint32_t          count;
} OpeningBook;

static inline int book_init_from_memory(OpeningBook *book, const uint8_t *data, size_t len) {
    book->hdr = NULL;
    book->entries = NULL;
    book->count = 0;
    if (!data || len < sizeof(BookHeader)) return 0;
    const BookHeader *h = (const BookHeader *)data;
    if (h->magic != VIATO_BOOK_MAGIC || h->version != 1) return 0;
    size_t needed = sizeof(BookHeader) + (size_t)h->num_entries * sizeof(BookEntry);
    if (len < needed) return 0;
    book->hdr = h;
    book->entries = (const BookEntry *)(data + sizeof(BookHeader));
    book->count = h->num_entries;
    return 1;
}

// Lookup Elo-weighted human book moves for current board
// Returns number of matching book moves written to out_moves/out_probs
static int book_probe(
    const OpeningBook *book,
    const Board *b,
    const Move *legal,
    int nlegal,
    float elo,
    Move out_moves[BOOK_MAX_MOVES],
    float out_probs[BOOK_MAX_MOVES],
    float *out_winrate
) {
    if (!book || !book->entries || book->count == 0) return 0;
    uint64_t key = b->hash;

    // Lower bound binary search
    uint32_t lo = 0, hi = book->count;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (book->entries[mid].hash < key) lo = mid + 1;
        else hi = mid;
    }
    if (lo >= book->count || book->entries[lo].hash != key) return 0;

    float rbf[ELO_RBF_DIM];
    compute_elo_rbf(elo, rbf);

    float weights[BOOK_MAX_MOVES];
    Move  cand[BOOK_MAX_MOVES];
    int   nc = 0;
    float total_w = 0.0f;
    float tot_score = 0.0f;
    float tot_games = 0.0f;

    // Sharpen Elo kernel slightly for opening repertoire authenticity
    for (uint32_t i = lo; i < book->count && book->entries[i].hash == key && nc < BOOK_MAX_MOVES; i++) {
        const BookEntry *e = &book->entries[i];
        Move m = match_move_u16(legal, nlegal, e->move_u16);
        if (!m) continue;
        float w = 0.0f;
        for (int k = 0; k < ELO_RBF_DIM; k++) {
            w += rbf[k] * (float)e->bracket_cnt[k];
        }
        if (w < 0.35f) continue;
        // At higher Elo (>2100), prune ultra-rare 1-off mistakes in opening book
        cand[nc] = m;
        weights[nc] = w;
        total_w += w;
        float g = (float)(e->wins + e->draws + e->losses);
        if (g > 0.0f) {
            tot_score += w * (((float)e->wins + 0.5f * (float)e->draws) / g);
            tot_games += w;
        }
        nc++;
    }

    // Require minimum weighted human evidence so we don't memorize a single weird game
    float min_support = (elo >= 2000.0f) ? 3.5f : 2.5f;
    if (nc == 0 || total_w < min_support) return 0;

    // Sort descending by weight
    for (int i = 0; i < nc; i++) {
        for (int j = i + 1; j < nc; j++) {
            if (weights[j] > weights[i]) {
                float tw = weights[i]; weights[i] = weights[j]; weights[j] = tw;
                Move tm = cand[i]; cand[i] = cand[j]; cand[j] = tm;
            }
        }
    }

    // Mild sharpening at higher Elo so 2400+ plays mainlines more consistently
    float power = (elo < 1500.0f) ? 0.92f : (elo < 2000.0f ? 1.05f : 1.22f);
    float norm = 0.0f;
    for (int i = 0; i < nc; i++) {
        float p = v_expf(power * v_logf(weights[i] + 1e-6f));
        out_moves[i] = cand[i];
        out_probs[i] = p;
        norm += p;
    }
    if (norm > 0.0f) {
        float inv = 1.0f / norm;
        for (int i = 0; i < nc; i++) out_probs[i] *= inv;
    }
    if (out_winrate) *out_winrate = (tot_games > 0.0f) ? (tot_score / tot_games) : 0.5f;
    return nc;
}

#endif // VIATO_BOOK_H
