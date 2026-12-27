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

// =================== EMBEDDED V1 INFERENCE FOR EXACT HEAD-TO-HEAD A/B ===================
#define V1_MAGIC  0x54454E4F54414956ULL
#define V1_H      192
#define V1_VAL_H  64
#define V1_MPROJ  48
#define V1_MHID   64
#define V1_CTX    32
#define V1_MF     40

typedef struct {
    float W_psq[768 * V1_H];
    float W_ctx[V1_CTX * V1_H];
    float b1[V1_H];
    float W_fg[8 * V1_H];
    float b_fg[V1_H];
    float W_fb[8 * V1_H];
    float b_fb[V1_H];
    float W2[V1_H * V1_H];
    float b2[V1_H];
    float W_v1[V1_VAL_H * V1_H];
    float W_ve[V1_VAL_H * 8];
    float b_v1[V1_VAL_H];
    float W_v2[3 * V1_VAL_H];
    float b_v2[3];
    float W_from[64 * V1_H];
    float b_from[64];
    float W_to[64 * V1_H];
    float b_to[64];
    float W_mp[V1_MPROJ * V1_H];
    float b_mp[V1_MPROJ];
    float W_pt_to[384 * V1_MPROJ];
    float W_mhf[V1_MHID * V1_MF];
    float W_mhb[V1_MHID * V1_MPROJ];
    float b_mh[V1_MHID];
    float W_mfg[8 * V1_MHID];
    float b_mfg[V1_MHID];
    float W_mfb[8 * V1_MHID];
    float b_mfb[V1_MHID];
    float W_mout[V1_MHID];
    float b_mout;
} ViatoNetV1;

static int load_v1_net(ViatoNetV1 *net, const uint8_t *data, size_t len) {
    if (!data || len < sizeof(NetHeader)) return 0;
    const NetHeader *h = (const NetHeader *)data;
    if (h->magic != V1_MAGIC || h->version != 1 || h->nparams != (sizeof(ViatoNetV1) / sizeof(float))) return 0;
    const uint16_t *src = (const uint16_t *)(data + sizeof(NetHeader));
    float *dst = (float *)net;
    for (uint32_t i = 0; i < h->nparams; i++) dst[i] = f16_to_f32(src[i]);
    return 1;
}

static void eval_v1(const ViatoNetV1 *net, const Board *b, const Move *legal, int nlegal, float elo, NetEval *out) {
    PosTacCache tc;
    build_pos_tac_cache(b, &tc);
    int psq[32];
    float ctx40[CTX_DIM], elo_rbf[8];
    int na = extract_board_features(b, elo, TC_BLITZ, 0, &tc, psq, ctx40, elo_rbf);

    float h1[V1_H];
    for (int j = 0; j < V1_H; j++) h1[j] = net->b1[j];
    for (int a = 0; a < na; a++) {
        const float *row = &net->W_psq[psq[a] * V1_H];
        for (int j = 0; j < V1_H; j++) h1[j] += row[j];
    }
    for (int c = 0; c < V1_CTX; c++) {
        if (ctx40[c] == 0.0f) continue;
        const float *row = &net->W_ctx[c * V1_H];
        for (int j = 0; j < V1_H; j++) h1[j] += ctx40[c] * row[j];
    }
    for (int j = 0; j < V1_H; j++) h1[j] = (h1[j] > 0.0f) ? (h1[j] < 4.0f ? h1[j] : 4.0f) : 0.0f;

    float fg[V1_H], fb[V1_H], h1m[V1_H];
    for (int j = 0; j < V1_H; j++) { fg[j] = net->b_fg[j]; fb[j] = net->b_fb[j]; }
    for (int e = 0; e < 8; e++) {
        if (elo_rbf[e] < 1e-5f) continue;
        for (int j = 0; j < V1_H; j++) { fg[j] += elo_rbf[e] * net->W_fg[e * V1_H + j]; fb[j] += elo_rbf[e] * net->W_fb[e * V1_H + j]; }
    }
    for (int j = 0; j < V1_H; j++) h1m[j] = h1[j] * (1.0f + v_tanhf(fg[j])) + fb[j];

    float h2[V1_H];
    for (int i = 0; i < V1_H; i++) {
        float s = net->b2[i] + dot_f32(&net->W2[i * V1_H], h1m, V1_H);
        h2[i] = ((s > 0.0f) ? (s < 4.0f ? s : 4.0f) : 0.0f) + h1m[i];
    }

    float vh[V1_VAL_H];
    for (int i = 0; i < V1_VAL_H; i++) {
        float s = net->b_v1[i] + dot_f32(&net->W_v1[i * V1_H], h2, V1_H) + dot_f32(&net->W_ve[i * 8], elo_rbf, 8);
        vh[i] = s > 0.0f ? s : 0.0f;
    }
    float vl[3], vmax = -1e30f, vsum = 0.0f;
    for (int k = 0; k < 3; k++) { vl[k] = net->b_v2[k] + dot_f32(&net->W_v2[k * V1_VAL_H], vh, V1_VAL_H); if (vl[k] > vmax) vmax = vl[k]; }
    for (int k = 0; k < 3; k++) { out->wdl[k] = v_expf(vl[k] - vmax); vsum += out->wdl[k]; }
    for (int k = 0; k < 3; k++) out->wdl[k] /= (vsum + 1e-12f);
    out->value = out->wdl[0] + 0.5f * out->wdl[1];

    float mproj[V1_MPROJ];
    for (int i = 0; i < V1_MPROJ; i++) {
        float s = net->b_mp[i] + dot_f32(&net->W_mp[i * V1_H], h2, V1_H);
        mproj[i] = s > 0.0f ? s : 0.0f;
    }
    float mhb[V1_MHID], mfg[V1_MHID], mfb[V1_MHID];
    for (int i = 0; i < V1_MHID; i++) {
        mhb[i] = net->b_mh[i] + dot_f32(&net->W_mhb[i * V1_MPROJ], mproj, V1_MPROJ);
        mfg[i] = net->b_mfg[i]; mfb[i] = net->b_mfb[i];
    }
    for (int e = 0; e < 8; e++) {
        if (elo_rbf[e] < 1e-5f) continue;
        for (int i = 0; i < V1_MHID; i++) { mfg[i] += elo_rbf[e] * net->W_mfg[e * V1_MHID + i]; mfb[i] += elo_rbf[e] * net->W_mfb[e * V1_MHID + i]; }
    }
    for (int i = 0; i < V1_MHID; i++) mfg[i] = 1.0f + v_tanhf(mfg[i]);

    float fc[64], tc_c[64];
    uint8_t fd[64] = {0}, td[64] = {0};
    int us = b->side;
    float max_l = -1e30f;

    for (int i = 0; i < nlegal; i++) {
        Move m = legal[i];
        int rf = rel_sq(move_from(m), us), rt = rel_sq(move_to(m), us), pc = move_piece(m);
        if (!fd[rf]) { fc[rf] = net->b_from[rf] + dot_f32(&net->W_from[rf * V1_H], h2, V1_H); fd[rf] = 1; }
        if (!td[rt]) { tc_c[rt] = net->b_to[rt] + dot_f32(&net->W_to[rt * V1_H], h2, V1_H); td[rt] = 1; }
        float pt = dot_f32(&net->W_pt_to[(pc * 64 + rt) * V1_MPROJ], mproj, V1_MPROJ);
        float mf[MOVE_FEAT_DIM];
        extract_move_features(b, m, &tc, mf);
        float ms = net->b_mout;
        for (int k = 0; k < V1_MHID; k++) {
            float act = (mhb[k] + dot_f32(&net->W_mhf[k * V1_MF], mf, V1_MF)) * mfg[k] + mfb[k];
            if (act > 0.0f) ms += net->W_mout[k] * act;
        }
        out->logits[i] = fc[rf] + tc_c[rt] + pt + ms;
        if (out->logits[i] > max_l) max_l = out->logits[i];
    }
    float psum = 0.0f;
    for (int i = 0; i < nlegal; i++) { out->probs[i] = v_expf(out->logits[i] - max_l); psum += out->probs[i]; }
    for (int i = 0; i < nlegal; i++) out->probs[i] /= (psum + 1e-12f);
}

// =================== UNSEEN TEST RECORD ===================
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
    uint8_t  bracket;
    uint8_t  tc_class;
    uint8_t  ply;
    uint8_t  pad_;
} SampleRecV2;

static void unpack_board(const SampleRecV2 *r, Board *b) {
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
    double ploss, vloss, brier;
    uint64_t top1, top3, n;
    uint64_t hyb_top1, hyb_top3, book_hits;
} BucketStats;

typedef struct {
    BucketStats all;
    BucketStats by_tc[3];       // 0=Bullet, 1=Blitz, 2=Rapid
    BucketStats by_br[8];       // 0..7 Elo brackets
    BucketStats by_tp[3];       // 0=Normal(>30s), 1=Stress(8-30s), 2=Panic(<8s)
} EvalAcc;

static void add_stat(BucketStats *s, double pl, double vl, double br, int t1, int t3, int ht1, int ht3, int bh) {
    s->ploss += pl; s->vloss += vl; s->brier += br;
    s->top1 += t1; s->top3 += t3;
    s->hyb_top1 += ht1; s->hyb_top3 += ht3; s->book_hits += bh;
    s->n++;
}

static void merge_bucket(BucketStats *d, const BucketStats *s) {
    d->ploss += s->ploss; d->vloss += s->vloss; d->brier += s->brier;
    d->top1 += s->top1; d->top3 += s->top3;
    d->hyb_top1 += s->hyb_top1; d->hyb_top3 += s->hyb_top3; d->book_hits += s->book_hits;
    d->n += s->n;
}

typedef struct {
    const ViatoNetV1  *v1;
    const ViatoNet    *v2;
    const OpeningBook *b1;
    const OpeningBook *b2;
    const SampleRecV2 *data;
    uint32_t start, end;
    EvalAcc acc1, acc2;
} BenchTask;

static void score_one(
    const Board *b,
    const Move *legal,
    int nl,
    int tidx,
    const SampleRecV2 *r,
    const NetEval *ev,
    const OpeningBook *book,
    EvalAcc *acc
) {
    double pl = -log((double)ev->probs[tidx] + 1e-9);
    double vl = -log((double)ev->wdl[r->outcome_stm] + 1e-9);
    double y  = (r->outcome_stm == 0) ? 1.0 : (r->outcome_stm == 1 ? 0.5 : 0.0);
    double br = (ev->value - y) * (ev->value - y);

    int better = 0;
    for (int k = 0; k < nl; k++) if (k != tidx && ev->logits[k] > ev->logits[tidx]) better++;
    int t1 = (better == 0), t3 = (better < 3);

    // Full-engine hybrid (Opening Book when ply < 14 and position in book, else Neural)
    int ht1 = t1, ht3 = t3, bh = 0;
    if (r->ply < 14 && book && book->count > 0) {
        Move bm[BOOK_MAX_MOVES];
        float bp[BOOK_MAX_MOVES];
        float bwr = 0.5f;
        int nb = book_probe(book, b, legal, nl, (float)r->mover_elo, bm, bp, &bwr);
        if (nb > 0) {
            bh = 1;
            ht1 = (bm[0] == r->move) ? 1 : 0;
            ht3 = 0;
            for (int k = 0; k < nb && k < 3; k++) if (bm[k] == r->move) ht3 = 1;
        }
    }

    int tp = (r->clk_sec < 8) ? 2 : (r->clk_sec <= 30 ? 1 : 0);
    add_stat(&acc->all, pl, vl, br, t1, t3, ht1, ht3, bh);
    add_stat(&acc->by_tc[r->tc_class % 3], pl, vl, br, t1, t3, ht1, ht3, bh);
    add_stat(&acc->by_br[r->bracket & 7],  pl, vl, br, t1, t3, ht1, ht3, bh);
    add_stat(&acc->by_tp[tp],              pl, vl, br, t1, t3, ht1, ht3, bh);
}

static unsigned __stdcall bench_worker(void *arg) {
    BenchTask *t = (BenchTask *)arg;
    memset(&t->acc1, 0, sizeof(EvalAcc));
    memset(&t->acc2, 0, sizeof(EvalAcc));

    for (uint32_t i = t->start; i < t->end; i++) {
        const SampleRecV2 *r = &t->data[i];
        Board b;
        unpack_board(r, &b);
        Move legal[256];
        int nl = gen_legal_moves(&b, legal);
        int tidx = -1;
        for (int k = 0; k < nl; k++) if (legal[k] == r->move) { tidx = k; break; }
        if (tidx < 0) continue;

        NetEval ev1, ev2;
        eval_v1(t->v1, &b, legal, nl, (float)r->mover_elo, &ev1);
        net_evaluate_ex(t->v2, &b, legal, nl, (float)r->mover_elo, r->tc_class, (int)r->clk_sec * 1000, 1.0f, &ev2);

        score_one(&b, legal, nl, tidx, r, &ev1, t->b1, &t->acc1);
        score_one(&b, legal, nl, tidx, r, &ev2, t->b2, &t->acc2);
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

static void print_row(const char *label, const BucketStats *a1, const BucketStats *a2) {
    double t1_1 = 100.0 * a1->top1 / a1->n, t1_2 = 100.0 * a2->top1 / a2->n;
    double t3_1 = 100.0 * a1->top3 / a1->n, t3_2 = 100.0 * a2->top3 / a2->n;
    double h1_1 = 100.0 * a1->hyb_top1 / a1->n, h1_2 = 100.0 * a2->hyb_top1 / a2->n;
    double h3_1 = 100.0 * a1->hyb_top3 / a1->n, h3_2 = 100.0 * a2->hyb_top3 / a2->n;
    double pl1 = a1->ploss / a1->n, pl2 = a2->ploss / a2->n;
    double vl1 = a1->vloss / a1->n, vl2 = a2->vloss / a2->n;
    printf("%-14s (n=%6llu) | V1: Top1=%5.2f%% Top3=%5.2f%% (Hyb %5.2f%%/%5.2f%%) p=%.4f v=%.4f | "
           "V2: Top1=%5.2f%% (%+5.2f%%) Top3=%5.2f%% (%+5.2f%%) (Hyb %5.2f%%/%5.2f%%) p=%.4f v=%.4f\n",
           label, (unsigned long long)a2->n,
           t1_1, t3_1, h1_1, h3_1, pl1, vl1,
           t1_2, t1_2 - t1_1, t3_2, t3_2 - t3_1, h1_2, h3_2, pl2, vl2);
}

int main(void) {
    chess_init();
    size_t l1 = 0, l2 = 0, bl1 = 0, bl2 = 0;
    uint8_t *w1 = read_all("data/viato-weights-v1.bin", &l1);
    uint8_t *w2 = read_all("data/viato-weights.bin", &l2);
    uint8_t *bk1 = read_all("data/viato-book-v1.bin", &bl1);
    uint8_t *bk2 = read_all("data/viato-book.bin", &bl2);

    ViatoNetV1 *net1 = (ViatoNetV1 *)calloc(1, sizeof(ViatoNetV1));
    ViatoNet   *net2 = (ViatoNet *)calloc(1, sizeof(ViatoNet));
    OpeningBook book1 = {0}, book2 = {0};

    if (!load_v1_net(net1, w1, l1)) { fprintf(stderr, "Failed to load V1 weights\n"); return 1; }
    if (!net_load_from_memory(net2, w2, l2)) { fprintf(stderr, "Failed to load V2 weights\n"); return 1; }
    book_init_from_memory(&book1, bk1, bl1);
    book_init_from_memory(&book2, bk2, bl2);

    FILE *fv = fopen("data/unseen_test_v2.bin", "rb");
    uint32_t n_test = 0;
    fread(&n_test, sizeof(uint32_t), 1, fv);
    SampleRecV2 *data = (SampleRecV2 *)malloc((size_t)n_test * sizeof(SampleRecV2));
    fread(data, sizeof(SampleRecV2), n_test, fv);
    fclose(fv);

    DWORD t0 = GetTickCount();
    const int NT = 10;
    BenchTask tasks[10];
    HANDLE handles[10];
    uint32_t chunk = (n_test + NT - 1) / NT;
    for (int t = 0; t < NT; t++) {
        uint32_t s = (uint32_t)t * chunk;
        uint32_t e = s + chunk; if (e > n_test) e = n_test;
        tasks[t].v1 = net1; tasks[t].v2 = net2;
        tasks[t].b1 = &book1; tasks[t].b2 = &book2;
        tasks[t].data = data; tasks[t].start = s; tasks[t].end = e;
        handles[t] = (HANDLE)_beginthreadex(NULL, 0, bench_worker, &tasks[t], 0, NULL);
    }
    WaitForMultipleObjects(NT, handles, TRUE, INFINITE);

    EvalAcc tot1 = {0}, tot2 = {0};
    for (int t = 0; t < NT; t++) {
        CloseHandle(handles[t]);
        merge_bucket(&tot1.all, &tasks[t].acc1.all);
        merge_bucket(&tot2.all, &tasks[t].acc2.all);
        for (int c = 0; c < 3; c++) {
            merge_bucket(&tot1.by_tc[c], &tasks[t].acc1.by_tc[c]);
            merge_bucket(&tot2.by_tc[c], &tasks[t].acc2.by_tc[c]);
            merge_bucket(&tot1.by_tp[c], &tasks[t].acc1.by_tp[c]);
            merge_bucket(&tot2.by_tp[c], &tasks[t].acc2.by_tp[c]);
        }
        for (int b = 0; b < 8; b++) {
            merge_bucket(&tot1.by_br[b], &tasks[t].acc1.by_br[b]);
            merge_bucket(&tot2.by_br[b], &tasks[t].acc2.by_br[b]);
        }
    }

    double sec = (double)(GetTickCount() - t0) / 1000.0;
    printf("=== DEEP UNSEEN BENCHMARK: %u UNSEEN LICHESS TURNS (2026-01 & 2026-03, 0%% Stockfish, %.1fs) ===\n", n_test, sec);
    printf("V1: 266,676 params (520.9 KB fp16) vs V2: %zu params (%.1f KB fp16)\n\n",
           (size_t)VIATO_NET_NPARAMS, (double)(VIATO_NET_NPARAMS * 2) / 1024.0);

    printf("--- BY TIME CONTROL (Bullet / Blitz / Rapid) ---\n");
    print_row("OVERALL", &tot1.all, &tot2.all);
    print_row("Bullet",  &tot1.by_tc[0], &tot2.by_tc[0]);
    print_row("Blitz",   &tot1.by_tc[1], &tot2.by_tc[1]);
    print_row("Rapid",   &tot1.by_tc[2], &tot2.by_tc[2]);

    printf("\n--- BY ELO BRACKET (1050..2500+) ---\n");
    static const char *BN[8] = {"Elo ~1050", "Elo ~1250", "Elo ~1450", "Elo ~1650", "Elo ~1850", "Elo ~2050", "Elo ~2250", "Elo ~2500+"};
    for (int b = 0; b < 8; b++) print_row(BN[b], &tot1.by_br[b], &tot2.by_br[b]);

    printf("\n--- BY HUMAN CLOCK PRESSURE (>30s Normal | 8-30s Stress | <8s Panic) ---\n");
    print_row("Clock >30s",  &tot1.by_tp[0], &tot2.by_tp[0]);
    print_row("Clock 8-30s", &tot1.by_tp[1], &tot2.by_tp[1]);
    print_row("Clock <8s",   &tot1.by_tp[2], &tot2.by_tp[2]);

    printf("\nBrier Score (WDL calibration, lower=better): V1=%.4f -> V2=%.4f (%+.4f)\n",
           tot1.all.brier / tot1.all.n, tot2.all.brier / tot2.all.n,
           (tot2.all.brier - tot1.all.brier) / tot1.all.n);

    free(data); free(net1); free(net2); free(w1); free(w2); free(bk1); free(bk2);
    return 0;
}
