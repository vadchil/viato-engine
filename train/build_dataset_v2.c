#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "../src/chess.h"
#include "../src/book.h"

typedef struct {
    uint8_t  packed_board[32]; // 2 squares per byte
    uint8_t  side;
    uint8_t  castle;
    int8_t   ep_sq;
    uint8_t  halfmove;
    int8_t   last_from;
    int8_t   last_to;
    uint8_t  last_cap;
    uint8_t  outcome_stm;      // 0=win, 1=draw, 2=loss
    uint32_t move;             // exact human Move played
    uint16_t mover_elo;        // exact Lichess Elo of mover
    uint16_t clk_sec;          // exact remaining clock in seconds
    uint8_t  bracket;          // 0..7
    uint8_t  tc_class;         // 0=Bullet, 1=Blitz, 2=Rapid
    uint8_t  ply;
    uint8_t  pad_;
} SampleRecV2; // 52 bytes

static void pack_board(const Board *b, uint8_t out[32]) {
    for (int i = 0; i < 32; i++) {
        uint8_t a = b->piece[2 * i] & 15;
        uint8_t c = b->piece[2 * i + 1] & 15;
        out[i] = (uint8_t)(a | (c << 4));
    }
}

#define BOOK_HT_BITS 20
#define BOOK_HT_SIZE (1u << BOOK_HT_BITS)
#define BOOK_HT_MASK (BOOK_HT_SIZE - 1u)

typedef struct {
    uint64_t hash;
    uint16_t move_u16;
    uint16_t used;
    uint32_t total;
    uint16_t bcnt[8];
    uint16_t wins;
    uint16_t draws;
    uint16_t losses;
} BookSlot;

static BookSlot *book_ht = NULL;

static void book_add(uint64_t hash, uint16_t move_u16, int bracket, int outcome_stm) {
    uint64_t key = hash ^ ((uint64_t)move_u16 * 0x9e3779b97f4a7c15ULL);
    uint32_t idx = (uint32_t)(key ^ (key >> 32)) & BOOK_HT_MASK;
    for (uint32_t probe = 0; probe < 128; probe++) {
        BookSlot *s = &book_ht[(idx + probe) & BOOK_HT_MASK];
        if (!s->used) {
            s->used = 1;
            s->hash = hash;
            s->move_u16 = move_u16;
            s->total = 1;
            memset(s->bcnt, 0, sizeof(s->bcnt));
            s->bcnt[bracket] = 1;
            s->wins = (outcome_stm == 0);
            s->draws = (outcome_stm == 1);
            s->losses = (outcome_stm == 2);
            return;
        }
        if (s->hash == hash && s->move_u16 == move_u16) {
            if (s->total < 65535) s->total++;
            if (s->bcnt[bracket] < 65535) s->bcnt[bracket]++;
            if (outcome_stm == 0 && s->wins < 65535) s->wins++;
            else if (outcome_stm == 1 && s->draws < 65535) s->draws++;
            else if (outcome_stm == 2 && s->losses < 65535) s->losses++;
            return;
        }
    }
}

static int cmp_book_entry(const void *a, const void *b) {
    const BookEntry *ea = (const BookEntry *)a;
    const BookEntry *eb = (const BookEntry *)b;
    if (ea->hash < eb->hash) return -1;
    if (ea->hash > eb->hash) return 1;
    if (ea->total_count > eb->total_count) return -1;
    if (ea->total_count < eb->total_count) return 1;
    return 0;
}

static uint64_t rng_state = 0x564941544F5632ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    rng_state = x;
    return x;
}

static void parse_clk_stats(const char *path, float mean[8][3], float stdev[8][3]) {
    for (int b = 0; b < 8; b++) {
        mean[b][0] = 2.5f; mean[b][1] = 6.5f; mean[b][2] = 4.5f;
        stdev[b][0] = 2.0f; stdev[b][1] = 5.5f; stdev[b][2] = 4.0f;
    }
    FILE *f = fopen(path, "rb");
    if (!f) return;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return; }
    fread(buf, 1, (size_t)sz, f);
    buf[sz] = '\0';
    fclose(f);
    const char *p = buf;
    for (int b = 0; b < 8; b++) {
        for (int ph = 0; ph < 3; ph++) {
            const char *m = strstr(p, "\"mean\":");
            if (!m) break;
            mean[b][ph] = (float)atof(m + 7);
            const char *s = strstr(m, "\"std\":");
            if (!s) break;
            stdev[b][ph] = (float)atof(s + 6);
            p = s + 6;
        }
    }
    free(buf);
}

static int parse_clks(char *csv, uint16_t out[256], uint16_t fallback) {
    int n = 0;
    char *p = csv;
    while (p && *p && n < 256) {
        int v = atoi(p);
        out[n++] = (uint16_t)(v >= 0 ? (v > 65000 ? 65000 : v) : fallback);
        char *comma = strchr(p, ',');
        if (!comma) break;
        p = comma + 1;
    }
    return n;
}

static uint32_t process_tsv(
    const char *path,
    int is_test,
    SampleRecV2 *out_buf,
    uint32_t max_per_b,
    uint32_t max_total,
    uint32_t b_counts[8],
    uint32_t tc_counts[3]
) {
    FILE *fp = fopen(path, "r");
    if (!fp) { fprintf(stderr, "Failed to open %s\n", path); return 0; }

    static char line[65536];
    uint32_t n_out = 0;
    uint32_t ok_games = 0, err_games = 0;
    uint64_t total_plies = 0;

    while (fgets(line, sizeof(line), fp)) {
        char *p = line;
        char *t1 = strchr(p, '\t'); if (!t1) continue; *t1 = 0; int bi = atoi(p); p = t1 + 1;
        char *t2 = strchr(p, '\t'); if (!t2) continue; *t2 = 0; int tc_cls = atoi(p); p = t2 + 1;
        char *t3 = strchr(p, '\t'); if (!t3) continue; *t3 = 0; int welo = atoi(p); p = t3 + 1;
        char *t4 = strchr(p, '\t'); if (!t4) continue; *t4 = 0; int belo = atoi(p); p = t4 + 1;
        char *t5 = strchr(p, '\t'); if (!t5) continue; *t5 = 0; int res = atoi(p); p = t5 + 1;
        char *t6 = strchr(p, '\t'); if (!t6) continue; *t6 = 0; int base_t = atoi(p); p = t6 + 1;
        char *t7 = strchr(p, '\t'); if (!t7) continue; *t7 = 0; int inc_t = atoi(p); p = t7 + 1;
        char *t8 = strchr(p, '\t'); if (!t8) continue; *t8 = 0;
        char *moves_str = p;
        char *clks_str  = t8 + 1;
        (void)inc_t;
        if (bi < 0 || bi >= 8 || tc_cls < 0 || tc_cls >= 3) continue;

        uint16_t clks[256];
        int nclks = parse_clks(clks_str, clks, (uint16_t)(base_t > 0 ? base_t : 180));

        Board b;
        board_startpos(&b);
        int ply = 0;
        int ok = 1;

        char *tok = strtok(moves_str, " \t\r\n");
        while (tok && ply < 220) {
            Move legal[256];
            int nlegal = gen_legal_moves(&b, legal);
            if (nlegal <= 0) { ok = 0; break; }
            Move m = parse_san_move(&b, tok, legal, nlegal);
            if (!m) { ok = 0; break; }

            int outcome_stm;
            if (res == 1) outcome_stm = 1;
            else if ((res == 2 && b.side == WHITE) || (res == 0 && b.side == BLACK)) outcome_stm = 0;
            else outcome_stm = 2;

            int mover_elo = (b.side == WHITE) ? welo : belo;
            uint16_t clk_before = (ply >= 2 && ply - 2 < nclks) ? clks[ply - 2] : (uint16_t)base_t;

            // Only train games feed the opening book (zero test leakage!)
            if (!is_test && ply < 18 && tc_cls >= 1) {
                book_add(b.hash, pack_move_u16(m), bi, outcome_stm);
            }

            // Record sample
            int keep = 0;
            if (is_test) {
                // Unseen benchmark: include all non-trivial turns (ply >= 2, nlegal >= 2)
                keep = (nlegal >= 2 && ply >= 2 && ply < 160);
            } else {
                // Training: stratified sampling across full game
                if (nlegal >= 2 && ply >= 1 && ply < 140) {
                    uint32_t r = (uint32_t)(xorshift64() & 1023u);
                    keep = (ply < 6) ? (r < 260) : (r < 520);
                }
            }

            if (keep && b_counts[bi] < max_per_b && n_out < max_total) {
                SampleRecV2 *rec = &out_buf[n_out++];
                pack_board(&b, rec->packed_board);
                rec->side = b.side;
                rec->castle = b.castle;
                rec->ep_sq = b.ep_sq;
                rec->halfmove = b.halfmove;
                rec->last_from = b.last_from;
                rec->last_to = b.last_to;
                rec->last_cap = b.last_cap;
                rec->outcome_stm = (uint8_t)outcome_stm;
                rec->move = m;
                rec->mover_elo = (uint16_t)mover_elo;
                rec->clk_sec = clk_before;
                rec->bracket = (uint8_t)bi;
                rec->tc_class = (uint8_t)tc_cls;
                rec->ply = (uint8_t)ply;
                rec->pad_ = 0;
                b_counts[bi]++;
                tc_counts[tc_cls]++;
            }

            board_make_move(&b, m);
            ply++;
            total_plies++;
            tok = strtok(NULL, " \t\r\n");
        }
        if (ok) ok_games++; else err_games++;
    }
    fclose(fp);
    printf("[%s] games ok=%u err=%u | plies=%llu | saved=%u | tc(Bu/Bl/Ra)=[%u, %u, %u]\n",
           is_test ? "UNSEEN_TEST" : "TRAIN",
           ok_games, err_games, (unsigned long long)total_plies, n_out,
           tc_counts[0], tc_counts[1], tc_counts[2]);
    return n_out;
}

int main(void) {
    chess_init();
    book_ht = (BookSlot *)calloc(BOOK_HT_SIZE, sizeof(BookSlot));

    const uint32_t MAX_TRAIN_PER_B = 80000;
    const uint32_t MAX_TRAIN = MAX_TRAIN_PER_B * 8;
    const uint32_t MAX_TEST_PER_B = 22000;
    const uint32_t MAX_TEST = 160000;

    SampleRecV2 *train_buf = (SampleRecV2 *)malloc((size_t)MAX_TRAIN * sizeof(SampleRecV2));
    SampleRecV2 *test_buf  = (SampleRecV2 *)malloc((size_t)MAX_TEST  * sizeof(SampleRecV2));

    uint32_t train_b[8] = {0}, train_tc[3] = {0};
    uint32_t test_b[8]  = {0}, test_tc[3]  = {0};

    uint32_t n_train = process_tsv(
        "data/v2_train_games.tsv",
        0, train_buf, MAX_TRAIN_PER_B, MAX_TRAIN, train_b, train_tc
    );
    uint32_t n_test = process_tsv(
        "data/v2_unseen_test.tsv",
        1, test_buf, MAX_TEST_PER_B, MAX_TEST, test_b, test_tc
    );

    // Shuffle training buffer
    for (uint32_t i = n_train - 1; i > 0; i--) {
        uint32_t j = (uint32_t)(xorshift64() % (i + 1));
        SampleRecV2 tmp = train_buf[i]; train_buf[i] = train_buf[j]; train_buf[j] = tmp;
    }

    FILE *ft = fopen("data/train_v2.bin", "wb");
    fwrite(&n_train, sizeof(uint32_t), 1, ft);
    fwrite(train_buf, sizeof(SampleRecV2), n_train, ft);
    fclose(ft);

    FILE *fv = fopen("data/unseen_test_v2.bin", "wb");
    fwrite(&n_test, sizeof(uint32_t), 1, fv);
    fwrite(test_buf, sizeof(SampleRecV2), n_test, fv);
    fclose(fv);

    // Build updated Opening Book from v2_train_games only
    uint32_t raw_cnt = 0;
    for (uint32_t i = 0; i < BOOK_HT_SIZE; i++) {
        if (book_ht[i].used && book_ht[i].total >= 4) raw_cnt++;
    }
    BookEntry *entries = (BookEntry *)malloc((size_t)raw_cnt * sizeof(BookEntry));
    uint32_t k = 0;
    for (uint32_t i = 0; i < BOOK_HT_SIZE; i++) {
        if (book_ht[i].used && book_ht[i].total >= 4) {
            BookEntry *e = &entries[k++];
            e->hash = book_ht[i].hash;
            e->move_u16 = book_ht[i].move_u16;
            e->total_count = (uint16_t)(book_ht[i].total > 65535 ? 65535 : book_ht[i].total);
            for (int b = 0; b < 8; b++) e->bracket_cnt[b] = book_ht[i].bcnt[b];
            e->wins = book_ht[i].wins;
            e->draws = book_ht[i].draws;
            e->losses = book_ht[i].losses;
            e->pad_ = 0;
        }
    }
    qsort(entries, k, sizeof(BookEntry), cmp_book_entry);

    uint32_t out_k = 0, unique_pos = 0;
    uint64_t prev_h = 0;
    int run = 0;
    for (uint32_t i = 0; i < k; i++) {
        if (i == 0 || entries[i].hash != prev_h) { prev_h = entries[i].hash; run = 1; unique_pos++; }
        else run++;
        if (run <= BOOK_MAX_MOVES) entries[out_k++] = entries[i];
    }

    BookHeader bh;
    bh.magic = VIATO_BOOK_MAGIC;
    bh.version = 1;
    bh.num_entries = out_k;
    parse_clk_stats("data/v2_clk_stats.json", bh.clk_mean, bh.clk_std);

    FILE *fb = fopen("data/viato-book.bin", "wb");
    fwrite(&bh, sizeof(BookHeader), 1, fb);
    fwrite(entries, sizeof(BookEntry), out_k, fb);
    fclose(fb);

    printf("Train brackets: [");
    for (int i = 0; i < 8; i++) printf("%u%s", train_b[i], i < 7 ? ", " : "]\n");
    printf("Test  brackets: [");
    for (int i = 0; i < 8; i++) printf("%u%s", test_b[i], i < 7 ? ", " : "]\n");
    printf("Opening book: %u entries across %u unique positions (%.1f KB)\n",
           out_k, unique_pos, (double)(sizeof(BookHeader) + out_k * sizeof(BookEntry)) / 1024.0);

    free(entries); free(book_ht); free(train_buf); free(test_buf);
    return 0;
}
