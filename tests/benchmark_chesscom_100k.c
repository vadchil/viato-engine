#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <windows.h>
#include <process.h>

#include "../src/chess.h"
#include "../src/features.h"
#include "../src/book.h"
#include "../src/nn.h"

typedef struct {
    uint8_t  packed_board[32];
    uint8_t  side;
    uint8_t  castle;
    int8_t   ep_sq;
    uint8_t  halfmove;
    int8_t   last_from;
    int8_t   last_to;
    uint8_t  last_cap;
    uint8_t  outcome_stm;
    uint32_t move;
    uint16_t mover_elo;
    uint16_t clk_sec;
    uint8_t  bracket;    // 0..9 (1000-1200 .. 2800-3000+)
    uint8_t  tc_class;   // 0=Bullet, 1=Blitz, 2=Rapid
    uint8_t  ply;
    uint8_t  platform;   // 1=Chess.com
} SampleRecV3;

static void unpack_board(const SampleRecV3 *r, Board *b) {
    board_clear(b);
    for (int i = 0; i < 32; i++) {
        uint8_t byte = r->packed_board[i];
        uint8_t p0 = byte & 15, p1 = (byte >> 4) & 15;
        if (p0 < 12) { int c = p0 / 6, pt = p0 % 6; b->bb[c][pt] |= (1ULL << (2*i)); b->occ[c] |= (1ULL << (2*i)); b->piece[2*i] = p0; }
        if (p1 < 12) { int c = p1 / 6, pt = p1 % 6; b->bb[c][pt] |= (1ULL << (2*i+1)); b->occ[c] |= (1ULL << (2*i+1)); b->piece[2*i+1] = p1; }
    }
    b->occ[2] = b->occ[0] | b->occ[1];
    b->side = r->side; b->castle = r->castle; b->ep_sq = r->ep_sq;
    b->halfmove = r->halfmove; b->fullmove = (uint16_t)(1 + r->ply / 2);
    b->last_from = r->last_from; b->last_to = r->last_to; b->last_cap = r->last_cap;
    b->hash = compute_hash(b);
}

typedef struct {
    double   ploss, vloss, brier;
    uint64_t top1, top3, n;
    uint64_t hyb_top1, hyb_top3, book_hits;
} Bucket;

typedef struct {
    Bucket all;
    Bucket by_tc[3];
    Bucket by_br[10];
    Bucket by_tp[3];
} Acc;

static void add_b(Bucket *s, double pl, double vl, double br, int t1, int t3, int ht1, int ht3, int bh) {
    s->ploss += pl; s->vloss += vl; s->brier += br;
    s->top1 += t1; s->top3 += t3;
    s->hyb_top1 += ht1; s->hyb_top3 += ht3; s->book_hits += bh;
    s->n++;
}

static void merge_b(Bucket *d, const Bucket *s) {
    d->ploss += s->ploss; d->vloss += s->vloss; d->brier += s->brier;
    d->top1 += s->top1; d->top3 += s->top3;
    d->hyb_top1 += s->hyb_top1; d->hyb_top3 += s->hyb_top3; d->book_hits += s->book_hits;
    d->n += s->n;
}

static void score_one(
    const Board *b, const Move *legal, int nl, int tidx,
    const SampleRecV3 *r, const NetEval *ev, float cal_elo,
    const OpeningBook *book, Acc *acc
) {
    double pl = -log((double)ev->probs[tidx] + 1e-9);
    double vl = -log((double)ev->wdl[r->outcome_stm] + 1e-9);
    double y  = (r->outcome_stm == 0) ? 1.0 : (r->outcome_stm == 1 ? 0.5 : 0.0);
    double br = (ev->value - y) * (ev->value - y);

    int better = 0;
    for (int k = 0; k < nl; k++) if (k != tidx && ev->logits[k] > ev->logits[tidx]) better++;
    int t1 = (better == 0), t3 = (better < 3);

    int ht1 = t1, ht3 = t3, bh = 0;
    if (r->ply < 14 && book && book->count > 0) {
        Move bm[BOOK_MAX_MOVES];
        float bp[BOOK_MAX_MOVES];
        float bwr = 0.5f;
        int nb = book_probe(book, b, legal, nl, cal_elo, bm, bp, &bwr);
        if (nb > 0) {
            bh = 1;
            ht1 = (bm[0] == r->move) ? 1 : 0;
            ht3 = 0;
            for (int k = 0; k < nb && k < 3; k++) if (bm[k] == r->move) ht3 = 1;
        }
    }

    int tp = (r->clk_sec < 8) ? 2 : (r->clk_sec <= 30 ? 1 : 0);
    add_b(&acc->all, pl, vl, br, t1, t3, ht1, ht3, bh);
    add_b(&acc->by_tc[r->tc_class % 3], pl, vl, br, t1, t3, ht1, ht3, bh);
    if (r->bracket < 10) add_b(&acc->by_br[r->bracket], pl, vl, br, t1, t3, ht1, ht3, bh);
    add_b(&acc->by_tp[tp], pl, vl, br, t1, t3, ht1, ht3, bh);
}

typedef struct {
    const ViatoNet    *net;
    const OpeningBook *book;
    const SampleRecV3 *data;
    uint32_t start, end;
    Acc raw_acc, cal_acc;
} WorkerArg;

static unsigned __stdcall worker_fn(void *arg) {
    WorkerArg *w = (WorkerArg *)arg;
    memset(&w->raw_acc, 0, sizeof(Acc));
    memset(&w->cal_acc, 0, sizeof(Acc));

    for (uint32_t i = w->start; i < w->end; i++) {
        const SampleRecV3 *r = &w->data[i];
        Board b;
        unpack_board(r, &b);
        Move legal[256];
        int nl = gen_legal_moves(&b, legal);
        int tidx = -1;
        for (int k = 0; k < nl; k++) if (legal[k] == r->move) { tidx = k; break; }
        if (tidx < 0) continue;

        float raw_elo = (float)r->mover_elo;
        float cal_elo = platform_to_internal_elo(raw_elo, PLAT_CHESSCOM);
        NetEval ev_raw, ev_cal;
        net_evaluate_ex(w->net, &b, legal, nl, raw_elo, r->tc_class, (int)r->clk_sec * 1000, 1.0f, &ev_raw);
        net_evaluate_ex(w->net, &b, legal, nl, cal_elo, r->tc_class, (int)r->clk_sec * 1000, 1.0f, &ev_cal);

        score_one(&b, legal, nl, tidx, r, &ev_raw, raw_elo, w->book, &w->raw_acc);
        score_one(&b, legal, nl, tidx, r, &ev_cal, cal_elo, w->book, &w->cal_acc);
    }
    return 0;
}

static uint8_t *read_all(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    fread(buf, 1, (size_t)sz, f);
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

static void print_row(const char *label, const Bucket *raw, const Bucket *cal) {
    if (raw->n == 0) return;
    double r1 = 100.0 * raw->top1 / raw->n, r3 = 100.0 * raw->top3 / raw->n;
    double c1 = 100.0 * cal->top1 / cal->n, c3 = 100.0 * cal->top3 / cal->n;
    double h1 = 100.0 * cal->hyb_top1 / cal->n, h3 = 100.0 * cal->hyb_top3 / cal->n;
    printf("%-14s (n=%6llu) | Raw: Top1=%5.2f%% Top3=%5.2f%% p=%.4f | "
           "Cal: Top1=%5.2f%% (%+5.2f%%) Top3=%5.2f%% (%+5.2f%%) p=%.4f | Hyb=%5.2f%%/%5.2f%%\n",
           label, (unsigned long long)raw->n,
           r1, r3, raw->ploss / raw->n,
           c1, c1 - r1, c3, c3 - r3, cal->ploss / cal->n, h1, h3);
}

int main(int argc, char **argv) {
    chess_init();
    const char *bin_path = (argc > 1) ? argv[1] : "data/chesscom_unseen_100k.bin";

    size_t wlen = 0, blen = 0;
    uint8_t *wbuf = read_all("data/viato-weights.bin", &wlen);
    uint8_t *bbuf = read_all("data/viato-book.bin", &blen);
    if (!wbuf || !bbuf) { fprintf(stderr, "Missing data/viato-weights.bin or viato-book.bin\n"); return 1; }

    ViatoNet *net = (ViatoNet *)calloc(1, sizeof(ViatoNet));
    OpeningBook book = {0};
    if (!net_load_from_memory(net, wbuf, wlen)) { fprintf(stderr, "Failed to load ViatoNet V2 weights\n"); return 1; }
    book_init_from_memory(&book, bbuf, blen);

    FILE *fv = fopen(bin_path, "rb");
    if (!fv) { fprintf(stderr, "Failed to open %s\n", bin_path); return 1; }
    uint32_t n_test = 0;
    fread(&n_test, sizeof(uint32_t), 1, fv);
    SampleRecV3 *data = (SampleRecV3 *)malloc((size_t)n_test * sizeof(SampleRecV3));
    fread(data, sizeof(SampleRecV3), n_test, fv);
    fclose(fv);

    DWORD t0 = GetTickCount();
    const int NT = 10;
    WorkerArg args[10];
    HANDLE hs[10];
    uint32_t chunk = (n_test + NT - 1) / NT;
    for (int t = 0; t < NT; t++) {
        uint32_t s = (uint32_t)t * chunk;
        uint32_t e = s + chunk; if (e > n_test) e = n_test;
        args[t].net = net; args[t].book = &book; args[t].data = data;
        args[t].start = s; args[t].end = e;
        hs[t] = (HANDLE)_beginthreadex(NULL, 0, worker_fn, &args[t], 0, NULL);
    }
    WaitForMultipleObjects(NT, hs, TRUE, INFINITE);

    Acc raw = {0}, cal = {0};
    for (int t = 0; t < NT; t++) {
        CloseHandle(hs[t]);
        merge_b(&raw.all, &args[t].raw_acc.all);
        merge_b(&cal.all, &args[t].cal_acc.all);
        for (int c = 0; c < 3; c++) {
            merge_b(&raw.by_tc[c], &args[t].raw_acc.by_tc[c]);
            merge_b(&cal.by_tc[c], &args[t].cal_acc.by_tc[c]);
            merge_b(&raw.by_tp[c], &args[t].raw_acc.by_tp[c]);
            merge_b(&cal.by_tp[c], &args[t].cal_acc.by_tp[c]);
        }
        for (int b = 0; b < 10; b++) {
            merge_b(&raw.by_br[b], &args[t].raw_acc.by_br[b]);
            merge_b(&cal.by_br[b], &args[t].cal_acc.by_br[b]);
        }
    }

    double sec = (double)(GetTickCount() - t0) / 1000.0;
    printf("=== CHESS.COM BASELINE BENCHMARK: %u UNSEEN TURNS (0%% Lichess Overlap, 0%% Stockfish, %.1fs) ===\n", n_test, sec);
    printf("Model: ViatoNet V2 (378.8K params, Lichess-trained baseline) | Raw Elo vs Chess.com->Lichess Calibrated\n\n");

    printf("--- BY TIME CONTROL (Bullet / Blitz / Rapid) ---\n");
    print_row("OVERALL", &raw.all, &cal.all);
    print_row("Bullet",  &raw.by_tc[0], &cal.by_tc[0]);
    print_row("Blitz",   &raw.by_tc[1], &cal.by_tc[1]);
    print_row("Rapid",   &raw.by_tc[2], &cal.by_tc[2]);

    printf("\n--- BY ELO BRACKET (1000..3000+) ---\n");
    static const char *BN[10] = {
        "1000-1200", "1200-1400", "1400-1600", "1600-1800", "1800-2000",
        "2000-2200", "2200-2400", "2400-2600", "2600-2800", "2800-3000+"
    };
    for (int b = 0; b < 10; b++) print_row(BN[b], &raw.by_br[b], &cal.by_br[b]);

    printf("\n--- BY CLOCK PRESSURE (>30s Normal | 8-30s Stress | <8s Panic) ---\n");
    print_row("Clock >30s",  &raw.by_tp[0], &cal.by_tp[0]);
    print_row("Clock 8-30s", &raw.by_tp[1], &cal.by_tp[1]);
    print_row("Clock <8s",   &raw.by_tp[2], &cal.by_tp[2]);

    printf("\nWDL Brier (lower=better): Raw=%.4f -> Cal=%.4f | Target V3 GPU: >=50.0%% Top-1 (Bullet/Blitz/Rapid), >=80.0%% Mean Top-3\n",
           raw.all.brier / raw.all.n, cal.all.brier / cal.all.n);

    free(data); free(net); free(wbuf); free(bbuf);
    return 0;
}
