#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <windows.h>
#include <process.h>

#include "../src/chess.h"
#include "../src/features.h"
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
    uint8_t  outcome_stm; // 0=win, 1=draw, 2=loss
    uint32_t move;
    uint16_t mover_elo;
    uint8_t  bracket;
    uint8_t  ply;
} SampleRec;

static void unpack_board(const SampleRec *r, Board *b) {
    board_clear(b);
    for (int i = 0; i < 32; i++) {
        uint8_t byte = r->packed_board[i];
        uint8_t p0 = byte & 15;
        uint8_t p1 = (byte >> 4) & 15;
        int sq0 = 2 * i, sq1 = 2 * i + 1;
        if (p0 < 12) {
            int c = p0 / 6, pt = p0 % 6;
            b->bb[c][pt] |= (1ULL << sq0);
            b->occ[c] |= (1ULL << sq0);
            b->piece[sq0] = p0;
        }
        if (p1 < 12) {
            int c = p1 / 6, pt = p1 % 6;
            b->bb[c][pt] |= (1ULL << sq1);
            b->occ[c] |= (1ULL << sq1);
            b->piece[sq1] = p1;
        }
    }
    b->occ[2] = b->occ[0] | b->occ[1];
    b->side = r->side;
    b->castle = r->castle;
    b->ep_sq = r->ep_sq;
    b->halfmove = r->halfmove;
    b->fullmove = (uint16_t)(1 + r->ply / 2);
    b->last_from = r->last_from;
    b->last_to = r->last_to;
    b->last_cap = r->last_cap;
    b->hash = compute_hash(b);
}

static uint64_t g_rng = 0xCAFEBABE1337C0DEULL;
static inline float rand_uniform(void) {
    uint64_t x = g_rng;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    g_rng = x;
    return (float)((x >> 40) & 0xFFFFFFu) / (float)0x1000000u;
}
static float rand_normal(void) {
    float u1 = rand_uniform() + 1e-7f;
    float u2 = rand_uniform();
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}

static void init_weights(ViatoNet *net) {
    memset(net, 0, sizeof(ViatoNet));
    float s_psq = 0.08f;
    for (int i = 0; i < PSQ_DIM * NN_H; i++) net->W_psq[i] = rand_normal() * s_psq;
    float s_ctx = sqrtf(2.0f / (float)CTX_DIM) * 0.25f;
    for (int i = 0; i < CTX_DIM * NN_H; i++) net->W_ctx[i] = rand_normal() * s_ctx;

    // FiLM layers initialized near zero so identity modulation at start!
    for (int i = 0; i < ELO_RBF_DIM * NN_H; i++) {
        net->W_fg[i] = rand_normal() * 0.02f;
        net->W_fb[i] = rand_normal() * 0.02f;
    }

    float s_w2 = sqrtf(2.0f / (float)NN_H) * 0.5f;
    for (int i = 0; i < NN_H * NN_H; i++) net->W2[i] = rand_normal() * s_w2;

    float s_v1 = sqrtf(2.0f / (float)NN_H);
    for (int i = 0; i < NN_VAL_H * NN_H; i++) net->W_v1[i] = rand_normal() * s_v1;
    for (int i = 0; i < NN_VAL_H * ELO_RBF_DIM; i++) net->W_ve[i] = rand_normal() * 0.05f;
    float s_v2 = sqrtf(1.0f / (float)NN_VAL_H);
    for (int i = 0; i < 3 * NN_VAL_H; i++) net->W_v2[i] = rand_normal() * s_v2;

    float s_sp = sqrtf(1.0f / (float)NN_H) * 0.5f;
    for (int i = 0; i < 64 * NN_H; i++) {
        net->W_from[i] = rand_normal() * s_sp;
        net->W_to[i]   = rand_normal() * s_sp;
    }
    float s_mp = sqrtf(2.0f / (float)NN_H);
    for (int i = 0; i < NN_MPROJ * NN_H; i++) net->W_mp[i] = rand_normal() * s_mp;
    float s_pt = sqrtf(1.0f / (float)NN_MPROJ) * 0.4f;
    for (int i = 0; i < 384 * NN_MPROJ; i++) net->W_pt_to[i] = rand_normal() * s_pt;

    float s_mhf = sqrtf(2.0f / (float)MOVE_FEAT_DIM);
    for (int i = 0; i < NN_MHID * MOVE_FEAT_DIM; i++) net->W_mhf[i] = rand_normal() * s_mhf;
    float s_mhb = sqrtf(2.0f / (float)NN_MPROJ) * 0.5f;
    for (int i = 0; i < NN_MHID * NN_MPROJ; i++) net->W_mhb[i] = rand_normal() * s_mhb;
    for (int i = 0; i < ELO_RBF_DIM * NN_MHID; i++) {
        net->W_mfg[i] = rand_normal() * 0.02f;
        net->W_mfb[i] = rand_normal() * 0.02f;
    }
    float s_mo = sqrtf(1.0f / (float)NN_MHID);
    for (int i = 0; i < NN_MHID; i++) net->W_mout[i] = rand_normal() * s_mo;
}

#define VAL_LOSS_WEIGHT 0.65f

typedef struct {
    double policy_loss;
    double value_loss;
    int    top1;
    int    top3;
    int    count;
} Metrics;

// Forward + Exact Analytical Backward for one SampleRec, accumulating into grad
static void sample_forward_backward(
    const ViatoNet *net,
    ViatoNet *grad, // if NULL, forward-only (for validation!)
    const SampleRec *rec,
    Metrics *met
) {
    Board b;
    unpack_board(rec, &b);
    Move legal[256];
    int nlegal = gen_legal_moves(&b, legal);
    if (nlegal <= 0) return;

    int target_idx = -1;
    for (int i = 0; i < nlegal; i++) {
        if (legal[i] == rec->move) { target_idx = i; break; }
    }
    if (target_idx < 0) return;

    PosTacCache tc;
    build_pos_tac_cache(&b, &tc);

    int psq_idx[32];
    float ctx[CTX_DIM];
    float elo_rbf[ELO_RBF_DIM];
    float elo = (float)rec->mover_elo;
    int n_active = extract_board_features(&b, elo, &tc, psq_idx, ctx, elo_rbf);

    // Layer 1
    float pre1[NN_H], h1[NN_H];
    for (int j = 0; j < NN_H; j++) pre1[j] = net->b1[j];
    for (int a = 0; a < n_active; a++) {
        const float *row = &net->W_psq[psq_idx[a] * NN_H];
        for (int j = 0; j < NN_H; j++) pre1[j] += row[j];
    }
    for (int c = 0; c < CTX_DIM; c++) {
        float cv = ctx[c];
        if (cv == 0.0f) continue;
        const float *row = &net->W_ctx[c * NN_H];
        for (int j = 0; j < NN_H; j++) pre1[j] += cv * row[j];
    }
    for (int j = 0; j < NN_H; j++) {
        h1[j] = (pre1[j] > 0.0f) ? (pre1[j] < 4.0f ? pre1[j] : 4.0f) : 0.0f;
    }

    // Board FiLM
    float fg_raw[NN_H], tg[NN_H], g[NN_H], fb[NN_H], h1m[NN_H];
    for (int j = 0; j < NN_H; j++) { fg_raw[j] = net->b_fg[j]; fb[j] = net->b_fb[j]; }
    for (int e = 0; e < ELO_RBF_DIM; e++) {
        float ev = elo_rbf[e];
        if (ev < 1e-6f) continue;
        const float *rg = &net->W_fg[e * NN_H];
        const float *rb = &net->W_fb[e * NN_H];
        for (int j = 0; j < NN_H; j++) { fg_raw[j] += ev * rg[j]; fb[j] += ev * rb[j]; }
    }
    for (int j = 0; j < NN_H; j++) {
        tg[j] = v_tanhf(fg_raw[j]);
        g[j] = 1.0f + tg[j];
        h1m[j] = h1[j] * g[j] + fb[j];
    }

    // Layer 2 residual
    float pre2[NN_H], h2[NN_H];
    for (int i = 0; i < NN_H; i++) {
        float s = net->b2[i] + dot_f32(&net->W2[i * NN_H], h1m, NN_H);
        pre2[i] = s;
        float a = (s > 0.0f) ? (s < 4.0f ? s : 4.0f) : 0.0f;
        h2[i] = a + h1m[i];
    }

    // Value head
    float pre_vh[NN_VAL_H], vh[NN_VAL_H];
    for (int i = 0; i < NN_VAL_H; i++) {
        float s = net->b_v1[i] + dot_f32(&net->W_v1[i * NN_H], h2, NN_H)
                + dot_f32(&net->W_ve[i * ELO_RBF_DIM], elo_rbf, ELO_RBF_DIM);
        pre_vh[i] = s;
        vh[i] = (s > 0.0f) ? s : 0.0f;
    }
    float vl[3], vmax = -1e30f;
    for (int k = 0; k < 3; k++) {
        vl[k] = net->b_v2[k] + dot_f32(&net->W_v2[k * NN_VAL_H], vh, NN_VAL_H);
        if (vl[k] > vmax) vmax = vl[k];
    }
    float wdl[3], vsum = 0.0f;
    for (int k = 0; k < 3; k++) { wdl[k] = v_expf(vl[k] - vmax); vsum += wdl[k]; }
    for (int k = 0; k < 3; k++) wdl[k] /= (vsum + 1e-12f);

    int out_k = rec->outcome_stm;
    float v_loss = -v_logf(wdl[out_k] + 1e-9f);

    // Move context projection
    float pre_mp[NN_MPROJ], mproj[NN_MPROJ];
    for (int i = 0; i < NN_MPROJ; i++) {
        float s = net->b_mp[i] + dot_f32(&net->W_mp[i * NN_H], h2, NN_H);
        pre_mp[i] = s;
        mproj[i] = (s > 0.0f) ? s : 0.0f;
    }

    float mh_base[NN_MHID], mfg_raw[NN_MHID], mtg[NN_MHID], mg[NN_MHID], mfb[NN_MHID];
    for (int i = 0; i < NN_MHID; i++) {
        mh_base[i] = net->b_mh[i] + dot_f32(&net->W_mhb[i * NN_MPROJ], mproj, NN_MPROJ);
        mfg_raw[i] = net->b_mfg[i];
        mfb[i] = net->b_mfb[i];
    }
    for (int e = 0; e < ELO_RBF_DIM; e++) {
        float ev = elo_rbf[e];
        if (ev < 1e-6f) continue;
        const float *rg = &net->W_mfg[e * NN_MHID];
        const float *rb = &net->W_mfb[e * NN_MHID];
        for (int i = 0; i < NN_MHID; i++) { mfg_raw[i] += ev * rg[i]; mfb[i] += ev * rb[i]; }
    }
    for (int i = 0; i < NN_MHID; i++) {
        mtg[i] = v_tanhf(mfg_raw[i]);
        mg[i] = 1.0f + mtg[i];
    }

    // Spatial caches
    float from_cache[64], to_cache[64];
    uint8_t from_done[64] = {0}, to_done[64] = {0};

    float mf_all[256][MOVE_FEAT_DIM];
    float pre_mh_all[256][NN_MHID];
    float logits[256];
    int rfrom_all[256], rto_all[256], pc_all[256];

    int us = b.side;
    float max_logit = -1e30f;

    for (int i = 0; i < nlegal; i++) {
        Move m = legal[i];
        int rf = rel_sq(move_from(m), us);
        int rt = rel_sq(move_to(m), us);
        int pc = move_piece(m);
        rfrom_all[i] = rf;
        rto_all[i] = rt;
        pc_all[i] = pc;

        if (!from_done[rf]) {
            from_cache[rf] = net->b_from[rf] + dot_f32(&net->W_from[rf * NN_H], h2, NN_H);
            from_done[rf] = 1;
        }
        if (!to_done[rt]) {
            to_cache[rt] = net->b_to[rt] + dot_f32(&net->W_to[rt * NN_H], h2, NN_H);
            to_done[rt] = 1;
        }

        float pt_to_score = dot_f32(&net->W_pt_to[(pc * 64 + rt) * NN_MPROJ], mproj, NN_MPROJ);
        extract_move_features(&b, m, &tc, mf_all[i]);

        float m_score = net->b_mout;
        for (int k = 0; k < NN_MHID; k++) {
            float pre = mh_base[k] + dot_f32(&net->W_mhf[k * MOVE_FEAT_DIM], mf_all[i], MOVE_FEAT_DIM);
            pre_mh_all[i][k] = pre;
            float act = pre * mg[k] + mfb[k];
            if (act > 0.0f) m_score += net->W_mout[k] * act;
        }

        float lg = from_cache[rf] + to_cache[rt] + pt_to_score + m_score;
        logits[i] = lg;
        if (lg > max_logit) max_logit = lg;
    }

    float probs[256], psum = 0.0f;
    for (int i = 0; i < nlegal; i++) {
        probs[i] = v_expf(logits[i] - max_logit);
        psum += probs[i];
    }
    float pinv = 1.0f / (psum + 1e-12f);
    for (int i = 0; i < nlegal; i++) probs[i] *= pinv;

    float p_loss = -v_logf(probs[target_idx] + 1e-9f);

    // Top-1 & Top-3 rank of true human move
    float t_logit = logits[target_idx];
    int better = 0;
    for (int i = 0; i < nlegal; i++) {
        if (i != target_idx && logits[i] > t_logit) better++;
    }
    met->policy_loss += p_loss;
    met->value_loss  += v_loss;
    if (better == 0) met->top1++;
    if (better < 3)  met->top3++;
    met->count++;

    if (!grad) return;

    // =================== BACKWARD PASS ===================
    float d_h2[NN_H] = {0};

    // 1. Value head backward
    float d_vh[NN_VAL_H] = {0};
    for (int k = 0; k < 3; k++) {
        float dvl = VAL_LOSS_WEIGHT * (wdl[k] - (k == out_k ? 1.0f : 0.0f));
        grad->b_v2[k] += dvl;
        const float *wrow = &net->W_v2[k * NN_VAL_H];
        float *grow = &grad->W_v2[k * NN_VAL_H];
        for (int i = 0; i < NN_VAL_H; i++) {
            grow[i] += dvl * vh[i];
            d_vh[i] += dvl * wrow[i];
        }
    }
    for (int i = 0; i < NN_VAL_H; i++) {
        if (pre_vh[i] <= 0.0f) continue;
        float dv = d_vh[i];
        grad->b_v1[i] += dv;
        const float *wrow = &net->W_v1[i * NN_H];
        float *grow = &grad->W_v1[i * NN_H];
        for (int j = 0; j < NN_H; j++) {
            grow[j] += dv * h2[j];
            d_h2[j] += dv * wrow[j];
        }
        float *ge = &grad->W_ve[i * ELO_RBF_DIM];
        for (int e = 0; e < ELO_RBF_DIM; e++) ge[e] += dv * elo_rbf[e];
    }

    // 2. Policy head backward
    float d_from[64] = {0}, d_to[64] = {0};
    float d_mproj[NN_MPROJ] = {0};
    float d_mh_base[NN_MHID] = {0};
    float d_mg[NN_MHID] = {0};
    float d_mfb[NN_MHID] = {0};

    for (int i = 0; i < nlegal; i++) {
        float dl = probs[i] - (i == target_idx ? 1.0f : 0.0f);
        if (v_absf(dl) < 1e-8f) continue;

        d_from[rfrom_all[i]] += dl;
        d_to[rto_all[i]] += dl;
        grad->b_mout += dl;

        int pt_idx = (pc_all[i] * 64 + rto_all[i]) * NN_MPROJ;
        const float *wpt = &net->W_pt_to[pt_idx];
        float *gpt = &grad->W_pt_to[pt_idx];
        for (int p = 0; p < NN_MPROJ; p++) {
            gpt[p] += dl * mproj[p];
            d_mproj[p] += dl * wpt[p];
        }

        const float *mf = mf_all[i];
        const float *pmh = pre_mh_all[i];
        for (int k = 0; k < NN_MHID; k++) {
            float act = pmh[k] * mg[k] + mfb[k];
            if (act <= 0.0f) continue;
            grad->W_mout[k] += dl * act;
            float da = dl * net->W_mout[k];
            d_mfb[k] += da;
            d_mg[k]  += da * pmh[k];
            float dpre = da * mg[k];
            d_mh_base[k] += dpre;
            float *gmhf = &grad->W_mhf[k * MOVE_FEAT_DIM];
            for (int f = 0; f < MOVE_FEAT_DIM; f++) {
                if (mf[f] != 0.0f) gmhf[f] += dpre * mf[f];
            }
        }
    }

    // Spatial from/to backward
    for (int sq = 0; sq < 64; sq++) {
        if (d_from[sq] != 0.0f) {
            float df = d_from[sq];
            grad->b_from[sq] += df;
            const float *wr = &net->W_from[sq * NN_H];
            float *gr = &grad->W_from[sq * NN_H];
            for (int j = 0; j < NN_H; j++) { gr[j] += df * h2[j]; d_h2[j] += df * wr[j]; }
        }
        if (d_to[sq] != 0.0f) {
            float dt = d_to[sq];
            grad->b_to[sq] += dt;
            const float *wr = &net->W_to[sq * NN_H];
            float *gr = &grad->W_to[sq * NN_H];
            for (int j = 0; j < NN_H; j++) { gr[j] += dt * h2[j]; d_h2[j] += dt * wr[j]; }
        }
    }

    // Move FiLM + mh_base -> mproj backward
    for (int k = 0; k < NN_MHID; k++) {
        float db = d_mh_base[k];
        if (db != 0.0f) {
            grad->b_mh[k] += db;
            const float *wr = &net->W_mhb[k * NN_MPROJ];
            float *gr = &grad->W_mhb[k * NN_MPROJ];
            for (int p = 0; p < NN_MPROJ; p++) { gr[p] += db * mproj[p]; d_mproj[p] += db * wr[p]; }
        }
        float dmfg_raw = d_mg[k] * (1.0f - mtg[k] * mtg[k]);
        float dmfb = d_mfb[k];
        grad->b_mfg[k] += dmfg_raw;
        grad->b_mfb[k] += dmfb;
        for (int e = 0; e < ELO_RBF_DIM; e++) {
            float ev = elo_rbf[e];
            if (ev < 1e-6f) continue;
            grad->W_mfg[e * NN_MHID + k] += ev * dmfg_raw;
            grad->W_mfb[e * NN_MHID + k] += ev * dmfb;
        }
    }

    // mproj -> h2 backward
    for (int p = 0; p < NN_MPROJ; p++) {
        if (pre_mp[p] <= 0.0f) continue;
        float dm = d_mproj[p];
        grad->b_mp[p] += dm;
        const float *wr = &net->W_mp[p * NN_H];
        float *gr = &grad->W_mp[p * NN_H];
        for (int j = 0; j < NN_H; j++) { gr[j] += dm * h2[j]; d_h2[j] += dm * wr[j]; }
    }

    // 3. Layer 2 residual backward: h2 = clamp(pre2, 0, 4) + h1m
    float d_h1m[NN_H];
    for (int j = 0; j < NN_H; j++) d_h1m[j] = d_h2[j];
    for (int i = 0; i < NN_H; i++) {
        if (pre2[i] <= 0.0f || pre2[i] >= 4.0f) continue;
        float d2 = d_h2[i];
        grad->b2[i] += d2;
        const float *wr = &net->W2[i * NN_H];
        float *gr = &grad->W2[i * NN_H];
        for (int j = 0; j < NN_H; j++) {
            gr[j] += d2 * h1m[j];
            d_h1m[j] += d2 * wr[j];
        }
    }

    // 4. Board FiLM backward: h1m = h1 * (1 + tanh(fg_raw)) + fb
    float d_h1[NN_H];
    for (int j = 0; j < NN_H; j++) {
        float dm = d_h1m[j];
        d_h1[j] = dm * g[j];
        float dfg = dm * h1[j] * (1.0f - tg[j] * tg[j]);
        grad->b_fg[j] += dfg;
        grad->b_fb[j] += dm;
        for (int e = 0; e < ELO_RBF_DIM; e++) {
            float ev = elo_rbf[e];
            if (ev < 1e-6f) continue;
            grad->W_fg[e * NN_H + j] += ev * dfg;
            grad->W_fb[e * NN_H + j] += ev * dm;
        }
    }

    // 5. Layer 1 backward
    float d_pre1[NN_H];
    for (int j = 0; j < NN_H; j++) {
        d_pre1[j] = (pre1[j] > 0.0f && pre1[j] < 4.0f) ? d_h1[j] : 0.0f;
        grad->b1[j] += d_pre1[j];
    }
    for (int a = 0; a < n_active; a++) {
        float *gr = &grad->W_psq[psq_idx[a] * NN_H];
        for (int j = 0; j < NN_H; j++) gr[j] += d_pre1[j];
    }
    for (int c = 0; c < CTX_DIM; c++) {
        float cv = ctx[c];
        if (cv == 0.0f) continue;
        float *gr = &grad->W_ctx[c * NN_H];
        for (int j = 0; j < NN_H; j++) gr[j] += cv * d_pre1[j];
    }
}

static int run_gradcheck(const SampleRec *sample) {
    ViatoNet *net = (ViatoNet *)malloc(sizeof(ViatoNet));
    ViatoNet *grad = (ViatoNet *)calloc(1, sizeof(ViatoNet));
    init_weights(net);
    Metrics m0 = {0};
    sample_forward_backward(net, grad, sample, &m0);

    float *w = (float *)net;
    float *g = (float *)grad;
    const float eps = 1e-3f;

    // Spot-check parameters across every tensor in ViatoNet
    size_t offsets[] = {
        0, 500, // W_psq
        offsetof(ViatoNet, W_ctx) / 4 + 10,
        offsetof(ViatoNet, b1) / 4 + 5,
        offsetof(ViatoNet, W_fg) / 4 + 7,
        offsetof(ViatoNet, W_fb) / 4 + 7,
        offsetof(ViatoNet, W2) / 4 + 33,
        offsetof(ViatoNet, W_v1) / 4 + 19,
        offsetof(ViatoNet, W_v2) / 4 + 11,
        offsetof(ViatoNet, W_from) / 4 + 250,
        offsetof(ViatoNet, W_to) / 4 + 250,
        offsetof(ViatoNet, W_mp) / 4 + 41,
        offsetof(ViatoNet, W_pt_to) / 4 + 123,
        offsetof(ViatoNet, W_mhf) / 4 + 17,
        offsetof(ViatoNet, W_mhb) / 4 + 17,
        offsetof(ViatoNet, W_mfg) / 4 + 9,
        offsetof(ViatoNet, W_mfb) / 4 + 9,
        offsetof(ViatoNet, W_mout) / 4 + 3,
        offsetof(ViatoNet, b_mout) / 4,
    };
    int n_off = (int)(sizeof(offsets) / sizeof(offsets[0]));
    int tested = 0;
    double max_rel = 0.0;
    for (int i = 0; i < n_off; i++) {
        size_t idx = offsets[i];
        // Find nearby index with non-trivial gradient
        for (size_t k = 0; k < 400 && idx + k < VIATO_NET_NPARAMS; k++) {
            if (fabsf(g[idx + k]) > 1e-4f) { idx += k; break; }
        }
        float orig = w[idx];
        Metrics mp = {0}, mm = {0};
        w[idx] = orig + eps;
        sample_forward_backward(net, NULL, sample, &mp);
        w[idx] = orig - eps;
        sample_forward_backward(net, NULL, sample, &mm);
        w[idx] = orig;

        double lp = mp.policy_loss + VAL_LOSS_WEIGHT * mp.value_loss;
        double lm = mm.policy_loss + VAL_LOSS_WEIGHT * mm.value_loss;
        double num = (lp - lm) / (2.0 * eps);
        double ana = (double)g[idx];
        double denom = fabs(num) + fabs(ana) + 1e-6;
        double rel = fabs(num - ana) / denom;
        if (rel > 0.005) {
            printf("  off[%d] idx=%zu num=%.6f ana=%.6f rel=%.6f\n", i, idx, num, ana, rel);
        }
        if (rel > max_rel) max_rel = rel;
        tested++;
    }
    printf("GRADCHECK tested=%d max_rel_err=%.6f -> %s\n", tested, max_rel, max_rel < 0.02 ? "PASS" : "FAIL");
    free(net); free(grad);
    return max_rel < 0.02 ? 0 : 1;
}

// Multi-threaded batch gradient worker
#define NUM_THREADS 8

typedef struct {
    const ViatoNet  *net;
    ViatoNet        *grad;
    const SampleRec *samples;
    uint32_t         start;
    uint32_t         end;
    Metrics          met;
} WorkerTask;

static unsigned __stdcall worker_fn(void *arg) {
    WorkerTask *t = (WorkerTask *)arg;
    if (t->grad) memset(t->grad, 0, sizeof(ViatoNet));
    memset(&t->met, 0, sizeof(Metrics));
    for (uint32_t i = t->start; i < t->end; i++) {
        sample_forward_backward(t->net, t->grad, &t->samples[i], &t->met);
    }
    return 0;
}

static void save_net_fp16(const ViatoNet *net, const char *path) {
    NetHeader hdr;
    hdr.magic = VIATO_NET_MAGIC;
    hdr.version = 1;
    hdr.nparams = (uint32_t)VIATO_NET_NPARAMS;
    hdr.format = 1; // fp16
    hdr.reserved = 0;

    uint16_t *buf = (uint16_t *)malloc(VIATO_NET_NPARAMS * sizeof(uint16_t));
    const float *src = (const float *)net;
    for (size_t i = 0; i < VIATO_NET_NPARAMS; i++) buf[i] = f32_to_f16(src[i]);

    FILE *f = fopen(path, "wb");
    fwrite(&hdr, sizeof(NetHeader), 1, f);
    fwrite(buf, sizeof(uint16_t), VIATO_NET_NPARAMS, f);
    fclose(f);
    free(buf);
}

static void evaluate_val(const ViatoNet *net, const SampleRec *val, uint32_t n_val, int verbose) {
    Metrics by_b[8] = {0};
    Metrics tot = {0};
    for (uint32_t i = 0; i < n_val; i++) {
        Metrics m = {0};
        sample_forward_backward(net, NULL, &val[i], &m);
        int b = val[i].bracket & 7;
        by_b[b].policy_loss += m.policy_loss;
        by_b[b].value_loss  += m.value_loss;
        by_b[b].top1 += m.top1;
        by_b[b].top3 += m.top3;
        by_b[b].count += m.count;
        tot.policy_loss += m.policy_loss;
        tot.value_loss  += m.value_loss;
        tot.top1 += m.top1;
        tot.top3 += m.top3;
        tot.count += m.count;
    }
    printf("  VAL ALL (n=%d): p_loss=%.4f v_loss=%.4f | Top1=%.2f%% Top3=%.2f%%\n",
           tot.count, tot.policy_loss / tot.count, tot.value_loss / tot.count,
           100.0 * tot.top1 / tot.count, 100.0 * tot.top3 / tot.count);
    if (verbose) {
        static const int BC[8] = {1050, 1250, 1450, 1650, 1850, 2050, 2250, 2500};
        for (int b = 0; b < 8; b++) {
            if (!by_b[b].count) continue;
            printf("    Elo ~%4d (n=%4d): p_loss=%.4f v_loss=%.4f | Top1=%5.2f%% Top3=%5.2f%%\n",
                   BC[b], by_b[b].count,
                   by_b[b].policy_loss / by_b[b].count,
                   by_b[b].value_loss / by_b[b].count,
                   100.0 * by_b[b].top1 / by_b[b].count,
                   100.0 * by_b[b].top3 / by_b[b].count);
        }
    }
    fflush(stdout);
}

int main(int argc, char **argv) {
    chess_init();
    int epochs = 10;
    int do_gradcheck = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gradcheck") == 0) do_gradcheck = 1;
        else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) epochs = atoi(argv[++i]);
    }

    const char *train_path = "data/train.bin";
    const char *val_path   = "data/val.bin";
    const char *out_path   = "data/viato-weights.bin";

    FILE *ft = fopen(train_path, "rb");
    uint32_t n_train = 0;
    fread(&n_train, sizeof(uint32_t), 1, ft);
    SampleRec *train_data = (SampleRec *)malloc((size_t)n_train * sizeof(SampleRec));
    fread(train_data, sizeof(SampleRec), n_train, ft);
    fclose(ft);

    FILE *fv = fopen(val_path, "rb");
    uint32_t n_val = 0;
    fread(&n_val, sizeof(uint32_t), 1, fv);
    SampleRec *val_data = (SampleRec *)malloc((size_t)n_val * sizeof(SampleRec));
    fread(val_data, sizeof(SampleRec), n_val, fv);
    fclose(fv);

    printf("Loaded train=%u val=%u | ViatoNet params=%zu (%.1f KB fp16)\n",
           n_train, n_val, (size_t)VIATO_NET_NPARAMS, (double)(VIATO_NET_NPARAMS * 2) / 1024.0);
    fflush(stdout);

    if (do_gradcheck) {
        int rc = run_gradcheck(&train_data[42]);
        free(train_data); free(val_data);
        return rc;
    }

    ViatoNet *net   = (ViatoNet *)malloc(sizeof(ViatoNet));
    ViatoNet *m_opt = (ViatoNet *)calloc(1, sizeof(ViatoNet));
    ViatoNet *v_opt = (ViatoNet *)calloc(1, sizeof(ViatoNet));
    ViatoNet *t_grads[NUM_THREADS];
    for (int t = 0; t < NUM_THREADS; t++) t_grads[t] = (ViatoNet *)malloc(sizeof(ViatoNet));

    init_weights(net);

    const uint32_t batch_size = 512;
    const float lr_max = 3.0e-3f;
    const float lr_min = 1.5e-4f;
    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f, wd = 1e-4f;

    uint32_t total_steps = (uint32_t)((uint64_t)epochs * ((n_train + batch_size - 1) / batch_size));
    uint32_t step = 0;
    float *w_ptr = (float *)net;
    float *m_ptr = (float *)m_opt;
    float *v_ptr = (float *)v_opt;

    double best_val_loss = 1e9;
    clock_t t_start = clock();

    for (int ep = 1; ep <= epochs; ep++) {
        // Re-shuffle training order each epoch
        for (uint32_t i = n_train - 1; i > 0; i--) {
            uint64_t x = g_rng;
            x ^= x << 13; x ^= x >> 7; x ^= x << 17; g_rng = x;
            uint32_t j = (uint32_t)(x % (i + 1));
            SampleRec tmp = train_data[i];
            train_data[i] = train_data[j];
            train_data[j] = tmp;
        }

        Metrics ep_met = {0};
        clock_t ep_t0 = clock();

        for (uint32_t off = 0; off < n_train; off += batch_size) {
            uint32_t bend = off + batch_size;
            if (bend > n_train) bend = n_train;
            uint32_t bcnt = bend - off;

            WorkerTask tasks[NUM_THREADS];
            HANDLE handles[NUM_THREADS];
            uint32_t chunk = (bcnt + NUM_THREADS - 1) / NUM_THREADS;
            int active_t = 0;

            for (int t = 0; t < NUM_THREADS; t++) {
                uint32_t s = off + (uint32_t)t * chunk;
                if (s >= bend) break;
                uint32_t e = s + chunk;
                if (e > bend) e = bend;
                tasks[t].net = net;
                tasks[t].grad = t_grads[t];
                tasks[t].samples = train_data;
                tasks[t].start = s;
                tasks[t].end = e;
                handles[active_t] = (HANDLE)_beginthreadex(NULL, 0, worker_fn, &tasks[t], 0, NULL);
                active_t++;
            }
            WaitForMultipleObjects((DWORD)active_t, handles, TRUE, INFINITE);
            for (int t = 0; t < active_t; t++) {
                CloseHandle(handles[t]);
                ep_met.policy_loss += tasks[t].met.policy_loss;
                ep_met.value_loss  += tasks[t].met.value_loss;
                ep_met.top1 += tasks[t].met.top1;
                ep_met.top3 += tasks[t].met.top3;
                ep_met.count += tasks[t].met.count;
            }

            // Sum gradients into t_grads[0] and compute L2 norm
            float *g0 = (float *)t_grads[0];
            for (int t = 1; t < active_t; t++) {
                const float *gt = (const float *)t_grads[t];
                for (size_t i = 0; i < VIATO_NET_NPARAMS; i++) g0[i] += gt[i];
            }

            float inv_b = 1.0f / (float)(bcnt > 0 ? bcnt : 1);
            double gnorm2 = 0.0;
            for (size_t i = 0; i < VIATO_NET_NPARAMS; i++) {
                float gv = g0[i] * inv_b;
                g0[i] = gv;
                gnorm2 += (double)gv * (double)gv;
            }
            float gnorm = (float)sqrt(gnorm2);
            float clip = (gnorm > 3.0f) ? (3.0f / gnorm) : 1.0f;

            // Cosine LR schedule with 200-step linear warmup
            step++;
            float lr;
            if (step < 200) {
                lr = lr_max * ((float)step / 200.0f);
            } else {
                float prog = (float)(step - 200) / (float)(total_steps > 200 ? (total_steps - 200) : 1);
                lr = lr_min + 0.5f * (lr_max - lr_min) * (1.0f + cosf(3.14159265f * prog));
            }

            float bc1 = 1.0f / (1.0f - powf(beta1, (float)step));
            float bc2 = 1.0f / (1.0f - powf(beta2, (float)step));
            float wd_step = lr * wd;

            for (size_t i = 0; i < VIATO_NET_NPARAMS; i++) {
                float gv = g0[i] * clip;
                float m = beta1 * m_ptr[i] + (1.0f - beta1) * gv;
                float v = beta2 * v_ptr[i] + (1.0f - beta2) * gv * gv;
                m_ptr[i] = m;
                v_ptr[i] = v;
                float mh = m * bc1;
                float vh = v * bc2;
                w_ptr[i] -= lr * (mh / (sqrtf(vh) + eps)) + wd_step * w_ptr[i];
            }
        }

        double ep_sec = (double)(clock() - ep_t0) / CLOCKS_PER_SEC;
        printf("Epoch %2d/%d (%.1fs) | TRAIN p_loss=%.4f v_loss=%.4f Top1=%.2f%% Top3=%.2f%%\n",
               ep, epochs, ep_sec,
               ep_met.policy_loss / ep_met.count,
               ep_met.value_loss / ep_met.count,
               100.0 * ep_met.top1 / ep_met.count,
               100.0 * ep_met.top3 / ep_met.count);

        // Quick validation check (first 8000 samples mid-training, full 32000 at final epoch)
        uint32_t eval_n = (ep == epochs || ep == 1 || ep % 3 == 0) ? n_val : 8000;
        Metrics vm = {0};
        for (uint32_t i = 0; i < eval_n; i++) sample_forward_backward(net, NULL, &val_data[i], &vm);
        double vtot = (vm.policy_loss + VAL_LOSS_WEIGHT * vm.value_loss) / vm.count;
        printf("  VAL (n=%u): p_loss=%.4f v_loss=%.4f | Top1=%.2f%% Top3=%.2f%% %s\n",
               eval_n, vm.policy_loss / vm.count, vm.value_loss / vm.count,
               100.0 * vm.top1 / vm.count, 100.0 * vm.top3 / vm.count,
               (vtot < best_val_loss) ? "[BEST -> SAVED]" : "");
        fflush(stdout);

        if (vtot < best_val_loss) {
            best_val_loss = vtot;
            save_net_fp16(net, out_path);
        }
    }

    // Reload best fp16 weights and run full per-Elo-bracket validation report (verifying fp16 parity too!)
    FILE *fw = fopen(out_path, "rb");
    fseek(fw, 0, SEEK_END);
    long fsz = ftell(fw);
    fseek(fw, 0, SEEK_SET);
    uint8_t *wbuf = (uint8_t *)malloc((size_t)fsz);
    fread(wbuf, 1, (size_t)fsz, fw);
    fclose(fw);
    net_load_from_memory(net, wbuf, (size_t)fsz);
    free(wbuf);

    double tot_sec = (double)(clock() - t_start) / CLOCKS_PER_SEC;
    printf("\n=== FINAL HELD-OUT HUMAN VALIDATION (FP16 WEIGHTS, total train %.1fs) ===\n", tot_sec);
    evaluate_val(net, val_data, n_val, 1);

    for (int t = 0; t < NUM_THREADS; t++) free(t_grads[t]);
    free(net); free(m_opt); free(v_opt);
    free(train_data); free(val_data);
    return 0;
}
