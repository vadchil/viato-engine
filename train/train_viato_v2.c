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

static uint64_t g_rng = 0xCAFEBABE20260002ULL;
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
    for (int i = 0; i < PSQ_DIM * NN_H; i++) net->W_psq[i] = rand_normal() * 0.075f;
    for (int i = 0; i < 64 * NN_H; i++) {
        net->W_lfrom[i] = rand_normal() * 0.05f;
        net->W_lto[i]   = rand_normal() * 0.05f;
    }
    float s_ctx = sqrtf(2.0f / (float)CTX_DIM) * 0.25f;
    for (int i = 0; i < CTX_DIM * NN_H; i++) net->W_ctx[i] = rand_normal() * s_ctx;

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

    float s_sp = sqrtf(1.0f / (float)NN_H) * 0.45f;
    for (int i = 0; i < 64 * NN_H; i++) {
        net->W_from[i] = rand_normal() * s_sp;
        net->W_to[i]   = rand_normal() * s_sp;
    }
    float s_mp = sqrtf(2.0f / (float)NN_H);
    for (int i = 0; i < NN_MPROJ * NN_H; i++) net->W_mp[i] = rand_normal() * s_mp;
    float s_pt = sqrtf(1.0f / (float)NN_MPROJ) * 0.35f;
    for (int i = 0; i < 384 * NN_MPROJ; i++) {
        net->W_pt_from[i] = rand_normal() * s_pt;
        net->W_pt_to[i]   = rand_normal() * s_pt;
    }
    float s_ft = sqrtf(1.0f / (float)NN_FT_RANK) * 0.35f;
    for (int i = 0; i < 64 * NN_FT_RANK; i++) {
        net->W_ft_from[i] = rand_normal() * s_ft;
        net->W_ft_to[i]   = rand_normal() * s_ft;
    }
    for (int i = 0; i < NN_FT_RANK * NN_MPROJ; i++) net->W_ft_gate[i] = rand_normal() * 0.05f;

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

#define VAL_LOSS_WEIGHT 0.55f

typedef struct {
    double policy_loss;
    double value_loss;
    int    top1;
    int    top3;
    int    count;
} Metrics;

static void sample_forward_backward(
    const ViatoNet *net,
    ViatoNet *grad,
    const SampleRecV2 *rec,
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
    int n_active = extract_board_features(&b, (float)rec->mover_elo, rec->tc_class, (int)rec->clk_sec * 1000, &tc, psq_idx, ctx, elo_rbf);

    int us = b.side;
    int lfrom_rel = (b.last_from >= 0 && b.last_from < 64) ? rel_sq(b.last_from, us) : -1;
    int lto_rel   = (b.last_to >= 0 && b.last_to < 64) ? rel_sq(b.last_to, us) : -1;

    // Layer 1
    float pre1[NN_H], h1[NN_H];
    for (int j = 0; j < NN_H; j++) pre1[j] = net->b1[j];
    for (int a = 0; a < n_active; a++) {
        const float *row = &net->W_psq[psq_idx[a] * NN_H];
        for (int j = 0; j < NN_H; j++) pre1[j] += row[j];
    }
    if (lfrom_rel >= 0) {
        const float *rf = &net->W_lfrom[lfrom_rel * NN_H];
        for (int j = 0; j < NN_H; j++) pre1[j] += rf[j];
    }
    if (lto_rel >= 0) {
        const float *rt = &net->W_lto[lto_rel * NN_H];
        for (int j = 0; j < NN_H; j++) pre1[j] += rt[j];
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

    // Residual Layer 2
    float pre2[NN_H], h2[NN_H];
    for (int i = 0; i < NN_H; i++) {
        float s = net->b2[i] + dot_f32(&net->W2[i * NN_H], h1m, NN_H);
        pre2[i] = s;
        float a = (s > 0.0f) ? (s < 4.0f ? s : 4.0f) : 0.0f;
        h2[i] = a + h1m[i];
    }

    // Value Head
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

    // Bilinear From x To gate
    float ft_tg[NN_FT_RANK], ft_gate[NN_FT_RANK];
    for (int r = 0; r < NN_FT_RANK; r++) {
        float s = net->b_ft_gate[r] + dot_f32(&net->W_ft_gate[r * NN_MPROJ], mproj, NN_MPROJ);
        ft_tg[r] = v_tanhf(s);
        ft_gate[r] = 1.0f + ft_tg[r];
    }

    // Move hidden base + FiLM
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

    float from_cache[64], to_cache[64];
    uint8_t from_done[64] = {0}, to_done[64] = {0};

    float mf_all[256][MOVE_FEAT_DIM];
    float pre_mh_all[256][NN_MHID];
    float logits[256];
    int rfrom_all[256], rto_all[256], pc_all[256];

    float max_logit = -1e30f;

    for (int i = 0; i < nlegal; i++) {
        Move m = legal[i];
        int rf = rel_sq(move_from(m), us);
        int rt = rel_sq(move_to(m), us);
        int pc = move_piece(m);
        rfrom_all[i] = rf; rto_all[i] = rt; pc_all[i] = pc;

        if (!from_done[rf]) {
            from_cache[rf] = net->b_from[rf] + dot_f32(&net->W_from[rf * NN_H], h2, NN_H);
            from_done[rf] = 1;
        }
        if (!to_done[rt]) {
            to_cache[rt] = net->b_to[rt] + dot_f32(&net->W_to[rt * NN_H], h2, NN_H);
            to_done[rt] = 1;
        }

        float ptf_sc = dot_f32(&net->W_pt_from[(pc * 64 + rf) * NN_MPROJ], mproj, NN_MPROJ);
        float ptt_sc = dot_f32(&net->W_pt_to[(pc * 64 + rt) * NN_MPROJ], mproj, NN_MPROJ);

        const float *ftf = &net->W_ft_from[rf * NN_FT_RANK];
        const float *ftt = &net->W_ft_to[rt * NN_FT_RANK];
        float ft_sc = 0.0f;
        for (int r = 0; r < NN_FT_RANK; r++) ft_sc += ft_gate[r] * ftf[r] * ftt[r];

        extract_move_features(&b, m, &tc, mf_all[i]);
        float m_score = net->b_mout;
        for (int k = 0; k < NN_MHID; k++) {
            float pre = mh_base[k] + dot_f32(&net->W_mhf[k * MOVE_FEAT_DIM], mf_all[i], MOVE_FEAT_DIM);
            pre_mh_all[i][k] = pre;
            float act = pre * mg[k] + mfb[k];
            if (act > 0.0f) m_score += net->W_mout[k] * act;
        }

        float lg = from_cache[rf] + to_cache[rt] + ptf_sc + ptt_sc + ft_sc + m_score;
        logits[i] = lg;
        if (lg > max_logit) max_logit = lg;
    }

    float probs[256], psum = 0.0f;
    for (int i = 0; i < nlegal; i++) { probs[i] = v_expf(logits[i] - max_logit); psum += probs[i]; }
    float pinv = 1.0f / (psum + 1e-12f);
    for (int i = 0; i < nlegal; i++) probs[i] *= pinv;

    float p_loss = -v_logf(probs[target_idx] + 1e-9f);
    float t_logit = logits[target_idx];
    int better = 0;
    for (int i = 0; i < nlegal; i++) if (i != target_idx && logits[i] > t_logit) better++;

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
        for (int i = 0; i < NN_VAL_H; i++) { grow[i] += dvl * vh[i]; d_vh[i] += dvl * wrow[i]; }
    }
    for (int i = 0; i < NN_VAL_H; i++) {
        if (pre_vh[i] <= 0.0f) continue;
        float dv = d_vh[i];
        grad->b_v1[i] += dv;
        const float *wrow = &net->W_v1[i * NN_H];
        float *grow = &grad->W_v1[i * NN_H];
        for (int j = 0; j < NN_H; j++) { grow[j] += dv * h2[j]; d_h2[j] += dv * wrow[j]; }
        float *ge = &grad->W_ve[i * ELO_RBF_DIM];
        for (int e = 0; e < ELO_RBF_DIM; e++) ge[e] += dv * elo_rbf[e];
    }

    // 2. Policy head backward
    float d_from[64] = {0}, d_to[64] = {0};
    float d_mproj[NN_MPROJ] = {0};
    float d_ft_gate[NN_FT_RANK] = {0};
    float d_mh_base[NN_MHID] = {0};
    float d_mg[NN_MHID] = {0};
    float d_mfb[NN_MHID] = {0};

    for (int i = 0; i < nlegal; i++) {
        float dl = probs[i] - (i == target_idx ? 1.0f : 0.0f);
        if (v_absf(dl) < 1e-8f) continue;

        int rf = rfrom_all[i], rt = rto_all[i], pc = pc_all[i];
        d_from[rf] += dl;
        d_to[rt]   += dl;
        grad->b_mout += dl;

        int ptf_idx = (pc * 64 + rf) * NN_MPROJ;
        const float *wptf = &net->W_pt_from[ptf_idx];
        float *gptf = &grad->W_pt_from[ptf_idx];
        int ptt_idx = (pc * 64 + rt) * NN_MPROJ;
        const float *wptt = &net->W_pt_to[ptt_idx];
        float *gptt = &grad->W_pt_to[ptt_idx];
        for (int p = 0; p < NN_MPROJ; p++) {
            gptf[p] += dl * mproj[p];
            gptt[p] += dl * mproj[p];
            d_mproj[p] += dl * (wptf[p] + wptt[p]);
        }

        const float *ftf = &net->W_ft_from[rf * NN_FT_RANK];
        const float *ftt = &net->W_ft_to[rt * NN_FT_RANK];
        float *gftf = &grad->W_ft_from[rf * NN_FT_RANK];
        float *gftt = &grad->W_ft_to[rt * NN_FT_RANK];
        for (int r = 0; r < NN_FT_RANK; r++) {
            d_ft_gate[r] += dl * ftf[r] * ftt[r];
            float d_fg = dl * ft_gate[r];
            gftf[r] += d_fg * ftt[r];
            gftt[r] += d_fg * ftf[r];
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

    // Bilinear From x To gate backward -> mproj
    for (int r = 0; r < NN_FT_RANK; r++) {
        float dr = d_ft_gate[r] * (1.0f - ft_tg[r] * ft_tg[r]);
        grad->b_ft_gate[r] += dr;
        const float *wr = &net->W_ft_gate[r * NN_MPROJ];
        float *gr = &grad->W_ft_gate[r * NN_MPROJ];
        for (int p = 0; p < NN_MPROJ; p++) { gr[p] += dr * mproj[p]; d_mproj[p] += dr * wr[p]; }
    }

    // Move FiLM + mh_base -> mproj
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

    // mproj -> h2
    for (int p = 0; p < NN_MPROJ; p++) {
        if (pre_mp[p] <= 0.0f) continue;
        float dm = d_mproj[p];
        grad->b_mp[p] += dm;
        const float *wr = &net->W_mp[p * NN_H];
        float *gr = &grad->W_mp[p * NN_H];
        for (int j = 0; j < NN_H; j++) { gr[j] += dm * h2[j]; d_h2[j] += dm * wr[j]; }
    }

    // Layer 2 residual backward
    float d_h1m[NN_H];
    for (int j = 0; j < NN_H; j++) d_h1m[j] = d_h2[j];
    for (int i = 0; i < NN_H; i++) {
        if (pre2[i] <= 0.0f || pre2[i] >= 4.0f) continue;
        float d2 = d_h2[i];
        grad->b2[i] += d2;
        const float *wr = &net->W2[i * NN_H];
        float *gr = &grad->W2[i * NN_H];
        for (int j = 0; j < NN_H; j++) { gr[j] += d2 * h1m[j]; d_h1m[j] += d2 * wr[j]; }
    }

    // Board FiLM backward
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

    // Layer 1 backward
    float d_pre1[NN_H];
    for (int j = 0; j < NN_H; j++) {
        d_pre1[j] = (pre1[j] > 0.0f && pre1[j] < 4.0f) ? d_h1[j] : 0.0f;
        grad->b1[j] += d_pre1[j];
    }
    for (int a = 0; a < n_active; a++) {
        float *gr = &grad->W_psq[psq_idx[a] * NN_H];
        for (int j = 0; j < NN_H; j++) gr[j] += d_pre1[j];
    }
    if (lfrom_rel >= 0) {
        float *gr = &grad->W_lfrom[lfrom_rel * NN_H];
        for (int j = 0; j < NN_H; j++) gr[j] += d_pre1[j];
    }
    if (lto_rel >= 0) {
        float *gr = &grad->W_lto[lto_rel * NN_H];
        for (int j = 0; j < NN_H; j++) gr[j] += d_pre1[j];
    }
    for (int c = 0; c < CTX_DIM; c++) {
        float cv = ctx[c];
        if (cv == 0.0f) continue;
        float *gr = &grad->W_ctx[c * NN_H];
        for (int j = 0; j < NN_H; j++) gr[j] += cv * d_pre1[j];
    }
}

#define NUM_THREADS 10

typedef struct {
    const ViatoNet    *net;
    ViatoNet          *grad;
    const SampleRecV2 *samples;
    uint32_t           start;
    uint32_t           end;
    Metrics            met;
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
    hdr.version = 2;
    hdr.nparams = (uint32_t)VIATO_NET_NPARAMS;
    hdr.format = 1;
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

int main(int argc, char **argv) {
    chess_init();
    int epochs = 10;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) epochs = atoi(argv[++i]);
    }

    const char *train_path = "data/train_v2.bin";
    const char *test_path  = "data/unseen_test_v2.bin";
    const char *out_path   = "data/viato-weights.bin";

    FILE *ft = fopen(train_path, "rb");
    uint32_t n_train = 0;
    fread(&n_train, sizeof(uint32_t), 1, ft);
    SampleRecV2 *train_data = (SampleRecV2 *)malloc((size_t)n_train * sizeof(SampleRecV2));
    fread(train_data, sizeof(SampleRecV2), n_train, ft);
    fclose(ft);

    FILE *fv = fopen(test_path, "rb");
    uint32_t n_test = 0;
    fread(&n_test, sizeof(uint32_t), 1, fv);
    SampleRecV2 *test_data = (SampleRecV2 *)malloc((size_t)n_test * sizeof(SampleRecV2));
    fread(test_data, sizeof(SampleRecV2), n_test, fv);
    fclose(fv);

    // Use a 12,000 slice of train end? No, use first 12,000 of train as internal early-stop val so unseen_test_v2.bin stays 100% untouched for final benchmark!
    uint32_t n_val_int = 12000;
    uint32_t n_tr = n_train - n_val_int;
    SampleRecV2 *val_int = train_data + n_tr;

    printf("ViatoNet V2: params=%zu (%.1f KB fp16) | train=%u int_val=%u unseen_test=%u\n",
           (size_t)VIATO_NET_NPARAMS, (double)(VIATO_NET_NPARAMS * 2) / 1024.0, n_tr, n_val_int, n_test);
    fflush(stdout);

    ViatoNet *net   = (ViatoNet *)malloc(sizeof(ViatoNet));
    ViatoNet *m_opt = (ViatoNet *)calloc(1, sizeof(ViatoNet));
    ViatoNet *v_opt = (ViatoNet *)calloc(1, sizeof(ViatoNet));
    ViatoNet *t_grads[NUM_THREADS];
    for (int t = 0; t < NUM_THREADS; t++) t_grads[t] = (ViatoNet *)malloc(sizeof(ViatoNet));

    init_weights(net);

    const uint32_t batch_size = 512;
    const float lr_max = 3.2e-3f;
    const float lr_min = 1.2e-4f;
    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f, wd = 1.2e-4f;

    uint32_t total_steps = (uint32_t)((uint64_t)epochs * ((n_tr + batch_size - 1) / batch_size));
    uint32_t step = 0;
    float *w_ptr = (float *)net;
    float *m_ptr = (float *)m_opt;
    float *v_ptr = (float *)v_opt;

    double best_val_loss = 1e9;
    DWORD t0_all = GetTickCount();

    for (int ep = 1; ep <= epochs; ep++) {
        // Shuffle training partition
        for (uint32_t i = n_tr - 1; i > 0; i--) {
            uint64_t x = g_rng;
            x ^= x << 13; x ^= x >> 7; x ^= x << 17; g_rng = x;
            uint32_t j = (uint32_t)(x % (i + 1));
            SampleRecV2 tmp = train_data[i]; train_data[i] = train_data[j]; train_data[j] = tmp;
        }

        Metrics ep_met = {0};
        DWORD ep_t0 = GetTickCount();

        for (uint32_t off = 0; off < n_tr; off += batch_size) {
            uint32_t bend = off + batch_size;
            if (bend > n_tr) bend = n_tr;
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

            step++;
            float lr;
            if (step < 250) {
                lr = lr_max * ((float)step / 250.0f);
            } else {
                float prog = (float)(step - 250) / (float)(total_steps > 250 ? (total_steps - 250) : 1);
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
                w_ptr[i] -= lr * ((m * bc1) / (sqrtf(v * bc2) + eps)) + wd_step * w_ptr[i];
            }
        }

        double ep_sec = (double)(GetTickCount() - ep_t0) / 1000.0;
        // Internal val check (parallel across NUM_THREADS)
        WorkerTask vtasks[NUM_THREADS];
        HANDLE vhandles[NUM_THREADS];
        uint32_t vchunk = (n_val_int + NUM_THREADS - 1) / NUM_THREADS;
        int va = 0;
        for (int t = 0; t < NUM_THREADS; t++) {
            uint32_t s = (uint32_t)t * vchunk;
            if (s >= n_val_int) break;
            uint32_t e = s + vchunk; if (e > n_val_int) e = n_val_int;
            vtasks[t].net = net; vtasks[t].grad = NULL; vtasks[t].samples = val_int;
            vtasks[t].start = s; vtasks[t].end = e;
            vhandles[va++] = (HANDLE)_beginthreadex(NULL, 0, worker_fn, &vtasks[t], 0, NULL);
        }
        WaitForMultipleObjects((DWORD)va, vhandles, TRUE, INFINITE);
        Metrics vm = {0};
        for (int t = 0; t < va; t++) {
            CloseHandle(vhandles[t]);
            vm.policy_loss += vtasks[t].met.policy_loss;
            vm.value_loss  += vtasks[t].met.value_loss;
            vm.top1 += vtasks[t].met.top1;
            vm.top3 += vtasks[t].met.top3;
            vm.count += vtasks[t].met.count;
        }
        double vtot = (vm.policy_loss + VAL_LOSS_WEIGHT * vm.value_loss) / vm.count;
        printf("Epoch %2d/%d (%.1fs) | TR p=%.4f Top1=%.2f%% Top3=%.2f%% | VAL p=%.4f v=%.4f Top1=%.2f%% Top3=%.2f%% %s\n",
               ep, epochs, ep_sec,
               ep_met.policy_loss / ep_met.count, 100.0 * ep_met.top1 / ep_met.count, 100.0 * ep_met.top3 / ep_met.count,
               vm.policy_loss / vm.count, vm.value_loss / vm.count,
               100.0 * vm.top1 / vm.count, 100.0 * vm.top3 / vm.count,
               (vtot < best_val_loss) ? "[BEST->SAVED]" : "");
        fflush(stdout);

        if (vtot < best_val_loss) {
            best_val_loss = vtot;
            save_net_fp16(net, out_path);
        }
    }

    double tot_sec = (double)(GetTickCount() - t0_all) / 1000.0;
    printf("TRAINING_V2_DONE in %.1fs | saved %s\n", tot_sec, out_path);

    for (int t = 0; t < NUM_THREADS; t++) free(t_grads[t]);
    free(net); free(m_opt); free(v_opt);
    free(train_data); free(test_data);
    return 0;
}
