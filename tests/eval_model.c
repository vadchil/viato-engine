#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include "../src/chess.h"
#include "../src/features.h"
#include "../src/book.h"
#include "../src/nn.h"
#include "../src/search.h"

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
    uint8_t  bracket;
    uint8_t  ply;
} SampleRec;

static void unpack_board(const SampleRec *r, Board *b) {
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

int main(void) {
    chess_init();
    size_t wlen = 0, blen = 0;
    uint8_t *wbuf = read_all("data/viato-weights.bin", &wlen);
    uint8_t *bbuf = read_all("data/viato-book.bin", &blen);
    if (!wbuf || !bbuf) { fprintf(stderr, "Missing weights or book\n"); return 1; }

    ViatoEngineState *st = (ViatoEngineState *)calloc(1, sizeof(ViatoEngineState));
    st->net_loaded = net_load_from_memory(&st->net, wbuf, wlen);
    st->book_loaded = book_init_from_memory(&st->book, bbuf, blen);
    st->rng = 0x564941544F2026ULL;
    printf("Loaded net=%d (%.1f KB) book=%d (%u entries, %.1f KB)\n",
           st->net_loaded, wlen / 1024.0, st->book_loaded, st->book.count, blen / 1024.0);

    FILE *fv = fopen("data/val.bin", "rb");
    uint32_t n_val = 0;
    fread(&n_val, sizeof(uint32_t), 1, fv);
    SampleRec *val = (SampleRec *)malloc((size_t)n_val * sizeof(SampleRec));
    fread(val, sizeof(SampleRec), n_val, fv);
    fclose(fv);

    double ploss[8] = {0}, vloss[8] = {0}, brier[8] = {0};
    int top1[8] = {0}, top3[8] = {0}, cnt[8] = {0};
    int tot_top1 = 0, tot_top3 = 0, tot_cnt = 0;
    double tot_pl = 0, tot_vl = 0;

    // Cross-Elo matching test on bracket 0 (1050) vs bracket 7 (2500)
    double b0_as_1050 = 0, b0_as_2500 = 0, b7_as_1050 = 0, b7_as_2500 = 0;
    int b0_n = 0, b7_n = 0;

    for (uint32_t i = 0; i < n_val; i++) {
        Board b;
        unpack_board(&val[i], &b);
        Move legal[256];
        int nl = gen_legal_moves(&b, legal);
        int tidx = -1;
        for (int k = 0; k < nl; k++) if (legal[k] == val[i].move) { tidx = k; break; }
        if (tidx < 0) continue;

        NetEval ev;
        net_evaluate(&st->net, &b, legal, nl, (float)val[i].mover_elo, 1.0f, &ev);
        int br = val[i].bracket & 7;
        double pl = -log((double)ev.probs[tidx] + 1e-9);
        double vl = -log((double)ev.wdl[val[i].outcome_stm] + 1e-9);
        double y = (val[i].outcome_stm == 0) ? 1.0 : (val[i].outcome_stm == 1 ? 0.5 : 0.0);
        double br_err = (ev.value - y) * (ev.value - y);

        int better = 0;
        for (int k = 0; k < nl; k++) if (k != tidx && ev.logits[k] > ev.logits[tidx]) better++;

        ploss[br] += pl; vloss[br] += vl; brier[br] += br_err;
        if (better == 0) { top1[br]++; tot_top1++; }
        if (better < 3)  { top3[br]++; tot_top3++; }
        cnt[br]++; tot_cnt++;
        tot_pl += pl; tot_vl += vl;

        // Check Elo-conditioning sensitivity on subset of bracket 0 and bracket 7
        if (br == 0 && b0_n < 1000) {
            NetEval e1, e2;
            net_evaluate(&st->net, &b, legal, nl, 1050.0f, 1.0f, &e1);
            net_evaluate(&st->net, &b, legal, nl, 2500.0f, 1.0f, &e2);
            b0_as_1050 += -log((double)e1.probs[tidx] + 1e-9);
            b0_as_2500 += -log((double)e2.probs[tidx] + 1e-9);
            b0_n++;
        } else if (br == 7 && b7_n < 1000) {
            NetEval e1, e2;
            net_evaluate(&st->net, &b, legal, nl, 1050.0f, 1.0f, &e1);
            net_evaluate(&st->net, &b, legal, nl, 2500.0f, 1.0f, &e2);
            b7_as_1050 += -log((double)e1.probs[tidx] + 1e-9);
            b7_as_2500 += -log((double)e2.probs[tidx] + 1e-9);
            b7_n++;
        }
    }

    static const int BC[8] = {1050, 1250, 1450, 1650, 1850, 2050, 2250, 2500};
    printf("\n=== HELD-OUT HUMAN MOVE-MATCHING (32,000 REAL LICHESS POSITIONS) ===\n");
    printf("OVERALL (n=%d): PolicyLoss=%.4f ValueLoss=%.4f | Top-1=%.2f%% | Top-3=%.2f%%\n",
           tot_cnt, tot_pl / tot_cnt, tot_vl / tot_cnt,
           100.0 * tot_top1 / tot_cnt, 100.0 * tot_top3 / tot_cnt);
    for (int br = 0; br < 8; br++) {
        printf("  Elo ~%4d (n=%4d): PolicyLoss=%.4f ValueLoss=%.4f Brier=%.4f | Top-1=%5.2f%% | Top-3=%5.2f%%\n",
               BC[br], cnt[br], ploss[br]/cnt[br], vloss[br]/cnt[br], brier[br]/cnt[br],
               100.0 * top1[br] / cnt[br], 100.0 * top3[br] / cnt[br]);
    }
    printf("\n=== ELO CONDITIONING VERIFICATION (Lower Cross-Entropy = Better Match) ===\n");
    printf("  Real 1050 humans evaluated with elo=1050: %.4f  vs elo=2500: %.4f (%s)\n",
           b0_as_1050 / b0_n, b0_as_2500 / b0_n, (b0_as_1050 < b0_as_2500) ? "ELO-SENSITIVE PASS" : "CHECK");
    printf("  Real 2500 humans evaluated with elo=2500: %.4f  vs elo=1050: %.4f (%s)\n",
           b7_as_2500 / b7_n, b7_as_1050 / b7_n, (b7_as_2500 < b7_as_1050) ? "ELO-SENSITIVE PASS" : "CHECK");

    free(val); free(st); free(wbuf); free(bbuf);
    return 0;
}
