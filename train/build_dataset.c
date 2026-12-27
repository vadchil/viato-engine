#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "../src/chess.h"
#include "../src/book.h"

// Compact training record (64 bytes aligned)
typedef struct {
    uint64_t bb_w[6];      // 48? Let's pack piece[64] in 32 bytes (4 bits per square)!
} __attribute__((unused)) Dummy;

typedef struct {
    uint8_t  packed_board[32]; // 2 squares per byte: nibble 0..12
    uint8_t  side;
    uint8_t  castle;
    int8_t   ep_sq;
    uint8_t  halfmove;
    int8_t   last_from;
    int8_t   last_to;
    uint8_t  last_cap;
    uint8_t  outcome_stm;      // 0=win, 1=draw, 2=loss (for side to move)
    uint32_t move;             // exact human Move played
    uint16_t mover_elo;        // exact Lichess Elo of player making the move
    uint8_t  bracket;          // 0..7
    uint8_t  ply;
} SampleRec; // 48 bytes!

static void pack_board(const Board *b, uint8_t out[32]) {
    for (int i = 0; i < 32; i++) {
        uint8_t a = b->piece[2 * i] & 15;
        uint8_t c = b->piece[2 * i + 1] & 15;
        out[i] = (uint8_t)(a | (c << 4));
    }
}

// Hash table for opening book aggregation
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

static uint64_t rng_state = 0x123456789ABCDEF0ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}

static void parse_clk_stats(const char *path, float mean[8][3], float stdev[8][3]) {
    // Sensible defaults before reading json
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

int main(void) {
    chess_init();
    const char *tsv_path   = "data/lichess_games.tsv";
    const char *clk_path   = "data/clk_stats.json";
    const char *train_path = "data/train.bin";
    const char *val_path   = "data/val.bin";
    const char *book_path  = "data/viato-book.bin";

    FILE *fp = fopen(tsv_path, "r");
    if (!fp) {
        fprintf(stderr, "Failed to open %s\n", tsv_path);
        return 1;
    }

    book_ht = (BookSlot *)calloc(BOOK_HT_SIZE, sizeof(BookSlot));
    if (!book_ht) { fprintf(stderr, "OOM book_ht\n"); return 1; }

    // Target capacities: ~480K train samples (60K per bracket), ~32K val samples (4K per bracket)
    const uint32_t MAX_TRAIN_PER_B = 60000;
    const uint32_t MAX_VAL_PER_B   = 4000;
    const uint32_t MAX_TRAIN = MAX_TRAIN_PER_B * 8;
    const uint32_t MAX_VAL   = MAX_VAL_PER_B * 8;

    SampleRec *train_buf = (SampleRec *)malloc((size_t)MAX_TRAIN * sizeof(SampleRec));
    SampleRec *val_buf   = (SampleRec *)malloc((size_t)MAX_VAL   * sizeof(SampleRec));
    if (!train_buf || !val_buf) { fprintf(stderr, "OOM sample buffers\n"); return 1; }

    uint32_t n_train = 0, n_val = 0;
    uint32_t train_b[8] = {0}, val_b[8] = {0};
    uint32_t games_ok = 0, games_err = 0;
    uint64_t total_plies = 0;

    static char line[32768];
    uint32_t game_idx = 0;
    while (fgets(line, sizeof(line), fp)) {
        int bi, welo, belo, res, base_t, inc_t;
        char *p = line;
        // Parse 6 tab-separated ints
        char *t1 = strchr(p, '\t'); if (!t1) continue; *t1 = 0; bi = atoi(p); p = t1 + 1;
        char *t2 = strchr(p, '\t'); if (!t2) continue; *t2 = 0; welo = atoi(p); p = t2 + 1;
        char *t3 = strchr(p, '\t'); if (!t3) continue; *t3 = 0; belo = atoi(p); p = t3 + 1;
        char *t4 = strchr(p, '\t'); if (!t4) continue; *t4 = 0; res = atoi(p); p = t4 + 1;
        char *t5 = strchr(p, '\t'); if (!t5) continue; *t5 = 0; base_t = atoi(p); p = t5 + 1;
        char *t6 = strchr(p, '\t'); if (!t6) continue; *t6 = 0; inc_t = atoi(p); p = t6 + 1;
        (void)base_t; (void)inc_t;
        if (bi < 0 || bi >= 8) continue;

        int is_val = (game_idx % 10 == 0);
        game_idx++;

        Board b;
        board_startpos(&b);
        int ply = 0;
        int ok = 1;

        // First validate & replay game
        char *tok = strtok(p, " \t\r\n");
        while (tok && ply < 220) {
            Move legal[256];
            int nlegal = gen_legal_moves(&b, legal);
            if (nlegal <= 0) { ok = 0; break; }
            Move m = parse_san_move(&b, tok, legal, nlegal);
            if (!m) { ok = 0; break; }

            // Side-to-move outcome: res 2=W win, 1=Draw, 0=B win
            int outcome_stm;
            if (res == 1) outcome_stm = 1;
            else if ((res == 2 && b.side == WHITE) || (res == 0 && b.side == BLACK)) outcome_stm = 0;
            else outcome_stm = 2;

            int mover_elo = (b.side == WHITE) ? welo : belo;

            // Add opening moves (ply < 18) to Elo-stratified book (exclude val games to prevent leakage!)
            if (!is_val && ply < 18) {
                book_add(b.hash, pack_move_u16(m), bi, outcome_stm);
            }

            // Sample for NN dataset (skip trivial 1-move forced replies, keep rich positions)
            if (nlegal >= 2 && ply >= 2 && ply < 140) {
                // Sampling probability: lighter on ply 2-5, denser on ply 6-120
                uint32_t r = (uint32_t)(xorshift64() & 1023u);
                int keep = (ply < 6) ? (r < 180) : (r < 420);
                if (keep) {
                    if (is_val) {
                        if (val_b[bi] < MAX_VAL_PER_B && n_val < MAX_VAL) {
                            SampleRec *rec = &val_buf[n_val++];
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
                            rec->bracket = (uint8_t)bi;
                            rec->ply = (uint8_t)ply;
                            val_b[bi]++;
                        }
                    } else {
                        if (train_b[bi] < MAX_TRAIN_PER_B && n_train < MAX_TRAIN) {
                            SampleRec *rec = &train_buf[n_train++];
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
                            rec->bracket = (uint8_t)bi;
                            rec->ply = (uint8_t)ply;
                            train_b[bi]++;
                        }
                    }
                }
            }

            board_make_move(&b, m);
            ply++;
            total_plies++;
            tok = strtok(NULL, " \t\r\n");
        }
        if (ok) games_ok++; else games_err++;
    }
    fclose(fp);

    // Fisher-Yates shuffle training samples for clean SGD minibatches
    for (uint32_t i = n_train - 1; i > 0; i--) {
        uint32_t j = (uint32_t)(xorshift64() % (i + 1));
        SampleRec tmp = train_buf[i];
        train_buf[i] = train_buf[j];
        train_buf[j] = tmp;
    }

    FILE *ft = fopen(train_path, "wb");
    fwrite(&n_train, sizeof(uint32_t), 1, ft);
    fwrite(train_buf, sizeof(SampleRec), n_train, ft);
    fclose(ft);

    FILE *fv = fopen(val_path, "wb");
    fwrite(&n_val, sizeof(uint32_t), 1, fv);
    fwrite(val_buf, sizeof(SampleRec), n_val, fv);
    fclose(fv);

    // Compact Opening Book: keep entries with total >= 4, max 8 per position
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

    // Keep at most BOOK_MAX_MOVES per hash
    uint32_t out_k = 0;
    uint64_t prev_h = 0;
    int run = 0;
    uint32_t unique_pos = 0;
    for (uint32_t i = 0; i < k; i++) {
        if (i == 0 || entries[i].hash != prev_h) {
            prev_h = entries[i].hash;
            run = 1;
            unique_pos++;
        } else {
            run++;
        }
        if (run <= BOOK_MAX_MOVES) {
            entries[out_k++] = entries[i];
        }
    }

    BookHeader bh;
    bh.magic = VIATO_BOOK_MAGIC;
    bh.version = 1;
    bh.num_entries = out_k;
    parse_clk_stats(clk_path, bh.clk_mean, bh.clk_std);

    FILE *fb = fopen(book_path, "wb");
    fwrite(&bh, sizeof(BookHeader), 1, fb);
    fwrite(entries, sizeof(BookEntry), out_k, fb);
    fclose(fb);

    printf("Games replayed: ok=%u err=%u | total_plies=%llu\n", games_ok, games_err, (unsigned long long)total_plies);
    printf("Train samples: %u -> [", n_train);
    for (int i = 0; i < 8; i++) printf("%u%s", train_b[i], i < 7 ? ", " : "]\n");
    printf("Val   samples: %u -> [", n_val);
    for (int i = 0; i < 8; i++) printf("%u%s", val_b[i], i < 7 ? ", " : "]\n");
    printf("Opening book: %u entries across %u unique positions (%.1f KB)\n",
           out_k, unique_pos, (double)(sizeof(BookHeader) + out_k * sizeof(BookEntry)) / 1024.0);

    free(entries);
    free(book_ht);
    free(train_buf);
    free(val_buf);
    return 0;
}
