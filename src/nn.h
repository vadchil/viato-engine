#ifndef VIATO_NN_H
#define VIATO_NN_H

#include "chess.h"
#include "features.h"

#define VIATO_NET_MAGIC 0x3254454E54414956ULL // "VIATNET2"
#define NN_H            224
#define NN_VAL_H        64
#define NN_MPROJ        56
#define NN_MHID         80
#define NN_FT_RANK      24

// ViatoNet V2 (~378.8K float parameters -> ~740 KB in FP16):
// - Sparse piece-square encoder + Last-move spatial embeddings (last_from, last_to)
// - Dense 40-dim position/time-control/clock context + FiLM Elo conditioning
// - Residual trunk + WDL Value head
// - Factorized Policy Head:
//     from_score(rfrom) + to_score(rto)
//     + board-gated bilinear From x To interaction (rank 24)
//     + Piece-From & Piece-To bilinear embeddings
//     + FiLM-Elo-conditioned 56-feature relational tactical move MLP
typedef struct {
    float W_psq[PSQ_DIM * NN_H];          // [768][H]
    float W_lfrom[64 * NN_H];             // [64][H] opponent last_from embedding
    float W_lto[64 * NN_H];               // [64][H] opponent last_to embedding
    float W_ctx[CTX_DIM * NN_H];          // [40][H]
    float b1[NN_H];

    // FiLM Elo conditioning on board trunk
    float W_fg[ELO_RBF_DIM * NN_H];       // [8][H]
    float b_fg[NN_H];
    float W_fb[ELO_RBF_DIM * NN_H];       // [8][H]
    float b_fb[NN_H];

    // Residual board layer 2
    float W2[NN_H * NN_H];                // [H][H]
    float b2[NN_H];

    // WDL Value Head
    float W_v1[NN_VAL_H * NN_H];          // [64][H]
    float W_ve[NN_VAL_H * ELO_RBF_DIM];   // [64][8]
    float b_v1[NN_VAL_H];
    float W_v2[3 * NN_VAL_H];             // [3][64]
    float b_v2[3];

    // Policy Spatial Heads
    float W_from[64 * NN_H];              // [64][H]
    float b_from[64];
    float W_to[64 * NN_H];                // [64][H]
    float b_to[64];

    // Board -> Move Context Projection + Bilinear From x To + Piece-From/Piece-To
    float W_mp[NN_MPROJ * NN_H];          // [56][H]
    float b_mp[NN_MPROJ];
    float W_pt_from[384 * NN_MPROJ];      // [pc*64 + rfrom][56]
    float W_pt_to[384 * NN_MPROJ];        // [pc*64 + rto][56]
    float W_ft_from[64 * NN_FT_RANK];     // [64][24]
    float W_ft_to[64 * NN_FT_RANK];       // [64][24]
    float W_ft_gate[NN_FT_RANK * NN_MPROJ]; // [24][56]
    float b_ft_gate[NN_FT_RANK];

    // Relational Move Scorer MLP with FiLM Elo conditioning
    float W_mhf[NN_MHID * MOVE_FEAT_DIM]; // [80][56]
    float W_mhb[NN_MHID * NN_MPROJ];      // [80][56]
    float b_mh[NN_MHID];
    float W_mfg[ELO_RBF_DIM * NN_MHID];   // [8][80]
    float b_mfg[NN_MHID];
    float W_mfb[ELO_RBF_DIM * NN_MHID];   // [8][80]
    float b_mfb[NN_MHID];
    float W_mout[NN_MHID];
    float b_mout;
} ViatoNet;

#define VIATO_NET_NPARAMS (sizeof(ViatoNet) / sizeof(float))

typedef struct {
    uint64_t magic;
    uint32_t version;
    uint32_t nparams;
    uint32_t format; // 1 = fp16, 2 = fp32
    uint32_t reserved;
} NetHeader;

static inline uint16_t f32_to_f16(float x) {
    union { float f; uint32_t u; } v;
    v.f = x;
    uint32_t u = v.u;
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7BFFu);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    union { float f; uint32_t u; } v;
    if (exp == 0) {
        if (mant == 0) { v.u = sign; return v.f; }
        exp = 127 - 14;
        while (!(mant & 0x0400u)) { mant <<= 1; exp--; }
        mant &= 0x03FFu;
        v.u = sign | (exp << 23) | (mant << 13);
        return v.f;
    } else if (exp == 31) {
        v.u = sign | 0x7F800000u | (mant << 13);
        return v.f;
    }
    v.u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    return v.f;
}

static int net_load_from_memory(ViatoNet *net, const uint8_t *data, size_t len) {
    if (!data || len < sizeof(NetHeader)) return 0;
    const NetHeader *hdr = (const NetHeader *)data;
    if (hdr->magic != VIATO_NET_MAGIC || hdr->version != 2 || hdr->nparams != VIATO_NET_NPARAMS)
        return 0;
    float *dst = (float *)net;
    const uint8_t *payload = data + sizeof(NetHeader);
    size_t rem = len - sizeof(NetHeader);
    if (hdr->format == 1) {
        if (rem < (size_t)hdr->nparams * 2) return 0;
        const uint16_t *src = (const uint16_t *)payload;
        for (uint32_t i = 0; i < hdr->nparams; i++) dst[i] = f16_to_f32(src[i]);
        return 1;
    } else if (hdr->format == 2) {
        if (rem < (size_t)hdr->nparams * 4) return 0;
        const float *src = (const float *)payload;
        for (uint32_t i = 0; i < hdr->nparams; i++) dst[i] = src[i];
        return 1;
    }
    return 0;
}

typedef struct {
    float wdl[3];
    float value;
    float logits[256];
    float probs[256];
    float entropy;
} NetEval;

static inline float dot_f32(const float *a, const float *b, int n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += a[i]     * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

static void net_evaluate_ex(
    const ViatoNet *net,
    const Board *b,
    const Move *legal,
    int nlegal,
    float elo,
    int tc_class,
    int time_left_ms,
    float temperature,
    NetEval *out
) {
    PosTacCache tc;
    build_pos_tac_cache(b, &tc);

    int psq_idx[32];
    float ctx[CTX_DIM];
    float elo_rbf[ELO_RBF_DIM];
    int n_active = extract_board_features(b, elo, tc_class, time_left_ms, &tc, psq_idx, ctx, elo_rbf);

    int us = b->side;
    int lfrom_rel = (b->last_from >= 0 && b->last_from < 64) ? rel_sq(b->last_from, us) : -1;
    int lto_rel   = (b->last_to >= 0 && b->last_to < 64) ? rel_sq(b->last_to, us) : -1;

    // Layer 1: sparse PSQ + last-move embeddings + dense context
    float h1[NN_H];
    for (int j = 0; j < NN_H; j++) h1[j] = net->b1[j];
    for (int a = 0; a < n_active; a++) {
        const float *row = &net->W_psq[psq_idx[a] * NN_H];
        for (int j = 0; j < NN_H; j++) h1[j] += row[j];
    }
    if (lfrom_rel >= 0) {
        const float *rf = &net->W_lfrom[lfrom_rel * NN_H];
        for (int j = 0; j < NN_H; j++) h1[j] += rf[j];
    }
    if (lto_rel >= 0) {
        const float *rt = &net->W_lto[lto_rel * NN_H];
        for (int j = 0; j < NN_H; j++) h1[j] += rt[j];
    }
    for (int c = 0; c < CTX_DIM; c++) {
        float cv = ctx[c];
        if (cv == 0.0f) continue;
        const float *row = &net->W_ctx[c * NN_H];
        for (int j = 0; j < NN_H; j++) h1[j] += cv * row[j];
    }
    for (int j = 0; j < NN_H; j++) {
        h1[j] = (h1[j] > 0.0f) ? (h1[j] < 4.0f ? h1[j] : 4.0f) : 0.0f;
    }

    // FiLM Elo conditioning on board trunk
    float fg[NN_H], fb[NN_H], h1m[NN_H];
    for (int j = 0; j < NN_H; j++) { fg[j] = net->b_fg[j]; fb[j] = net->b_fb[j]; }
    for (int e = 0; e < ELO_RBF_DIM; e++) {
        float ev = elo_rbf[e];
        if (ev < 1e-5f) continue;
        const float *rg = &net->W_fg[e * NN_H];
        const float *rb = &net->W_fb[e * NN_H];
        for (int j = 0; j < NN_H; j++) { fg[j] += ev * rg[j]; fb[j] += ev * rb[j]; }
    }
    for (int j = 0; j < NN_H; j++) {
        h1m[j] = h1[j] * (1.0f + v_tanhf(fg[j])) + fb[j];
    }

    // Residual Layer 2
    float h2[NN_H];
    for (int i = 0; i < NN_H; i++) {
        float s = net->b2[i] + dot_f32(&net->W2[i * NN_H], h1m, NN_H);
        float a = (s > 0.0f) ? (s < 4.0f ? s : 4.0f) : 0.0f;
        h2[i] = a + h1m[i];
    }

    // Value Head (WDL)
    float vh[NN_VAL_H];
    for (int i = 0; i < NN_VAL_H; i++) {
        float s = net->b_v1[i] + dot_f32(&net->W_v1[i * NN_H], h2, NN_H)
                + dot_f32(&net->W_ve[i * ELO_RBF_DIM], elo_rbf, ELO_RBF_DIM);
        vh[i] = (s > 0.0f) ? s : 0.0f;
    }
    float vl[3], vmax = -1e30f;
    for (int k = 0; k < 3; k++) {
        vl[k] = net->b_v2[k] + dot_f32(&net->W_v2[k * NN_VAL_H], vh, NN_VAL_H);
        if (vl[k] > vmax) vmax = vl[k];
    }
    float vsum = 0.0f;
    for (int k = 0; k < 3; k++) { out->wdl[k] = v_expf(vl[k] - vmax); vsum += out->wdl[k]; }
    float vinv = 1.0f / (vsum + 1e-12f);
    for (int k = 0; k < 3; k++) out->wdl[k] *= vinv;
    out->value = out->wdl[0] + 0.5f * out->wdl[1];

    if (nlegal <= 0) {
        out->entropy = 0.0f;
        return;
    }

    // Board -> Move context projection
    float mproj[NN_MPROJ];
    for (int i = 0; i < NN_MPROJ; i++) {
        float s = net->b_mp[i] + dot_f32(&net->W_mp[i * NN_H], h2, NN_H);
        mproj[i] = (s > 0.0f) ? s : 0.0f;
    }

    // Bilinear From x To gate vector (conditioned on current board mproj)
    float ft_gate[NN_FT_RANK];
    for (int r = 0; r < NN_FT_RANK; r++) {
        ft_gate[r] = 1.0f + v_tanhf(net->b_ft_gate[r] + dot_f32(&net->W_ft_gate[r * NN_MPROJ], mproj, NN_MPROJ));
    }

    // Base move hidden + FiLM Elo modulation
    float mh_base[NN_MHID], mfg[NN_MHID], mfb[NN_MHID];
    for (int i = 0; i < NN_MHID; i++) {
        mh_base[i] = net->b_mh[i] + dot_f32(&net->W_mhb[i * NN_MPROJ], mproj, NN_MPROJ);
        mfg[i] = net->b_mfg[i];
        mfb[i] = net->b_mfb[i];
    }
    for (int e = 0; e < ELO_RBF_DIM; e++) {
        float ev = elo_rbf[e];
        if (ev < 1e-5f) continue;
        const float *rg = &net->W_mfg[e * NN_MHID];
        const float *rb = &net->W_mfb[e * NN_MHID];
        for (int i = 0; i < NN_MHID; i++) { mfg[i] += ev * rg[i]; mfb[i] += ev * rb[i]; }
    }
    for (int i = 0; i < NN_MHID; i++) mfg[i] = 1.0f + v_tanhf(mfg[i]);

    float from_cache[64], to_cache[64];
    uint8_t from_done[64] = {0}, to_done[64] = {0};

    float max_logit = -1e30f;

    for (int i = 0; i < nlegal; i++) {
        Move m = legal[i];
        int rfrom = rel_sq(move_from(m), us);
        int rto   = rel_sq(move_to(m), us);
        int pc    = move_piece(m);

        if (!from_done[rfrom]) {
            from_cache[rfrom] = net->b_from[rfrom] + dot_f32(&net->W_from[rfrom * NN_H], h2, NN_H);
            from_done[rfrom] = 1;
        }
        if (!to_done[rto]) {
            to_cache[rto] = net->b_to[rto] + dot_f32(&net->W_to[rto * NN_H], h2, NN_H);
            to_done[rto] = 1;
        }

        float pt_from_sc = dot_f32(&net->W_pt_from[(pc * 64 + rfrom) * NN_MPROJ], mproj, NN_MPROJ);
        float pt_to_sc   = dot_f32(&net->W_pt_to[(pc * 64 + rto) * NN_MPROJ], mproj, NN_MPROJ);

        const float *ftf = &net->W_ft_from[rfrom * NN_FT_RANK];
        const float *ftt = &net->W_ft_to[rto * NN_FT_RANK];
        float ft_sc = 0.0f;
        for (int r = 0; r < NN_FT_RANK; r++) ft_sc += ft_gate[r] * ftf[r] * ftt[r];

        float mf[MOVE_FEAT_DIM];
        extract_move_features(b, m, &tc, mf);

        float m_score = net->b_mout;
        for (int k = 0; k < NN_MHID; k++) {
            float pre = mh_base[k] + dot_f32(&net->W_mhf[k * MOVE_FEAT_DIM], mf, MOVE_FEAT_DIM);
            float act = pre * mfg[k] + mfb[k];
            if (act > 0.0f) m_score += net->W_mout[k] * act;
        }

        float logit = from_cache[rfrom] + to_cache[rto] + pt_from_sc + pt_to_sc + ft_sc + m_score;
        out->logits[i] = logit;
        if (logit > max_logit) max_logit = logit;
    }

    float inv_temp = (temperature > 0.05f) ? (1.0f / temperature) : 20.0f;
    float psum = 0.0f;
    for (int i = 0; i < nlegal; i++) {
        out->probs[i] = v_expf((out->logits[i] - max_logit) * inv_temp);
        psum += out->probs[i];
    }
    float pinv = 1.0f / (psum + 1e-12f);
    float ent = 0.0f;
    for (int i = 0; i < nlegal; i++) {
        float p = out->probs[i] * pinv;
        out->probs[i] = p;
        if (p > 1e-7f) ent -= p * v_logf(p);
    }
    out->entropy = ent;
}

static inline void net_evaluate(
    const ViatoNet *net,
    const Board *b,
    const Move *legal,
    int nlegal,
    float elo,
    float temperature,
    NetEval *out
) {
    net_evaluate_ex(net, b, legal, nlegal, elo, TC_BLITZ, 0, temperature, out);
}

#endif // VIATO_NN_H
