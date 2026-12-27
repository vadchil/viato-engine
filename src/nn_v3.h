#ifndef VIATO_NN_V3_H
#define VIATO_NN_V3_H

#include <stdint.h>
#include <stddef.h>
#include "chess.h"
#include "features.h"
#include "features_v3.h"
#include "nn.h"
#include "v3_format.h"

#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

// 8 MiB accommodates full 6-layer INT8 ViatoNet V3 (~5.82 MiB) plus headroom
#define V3_MAX_WEIGHT_BYTES (8 * 1024 * 1024)
#define V3_COND_IN_DIM      (V3_GLOBAL_DIM + V3_ELO_BRACKETS) // 42
#define V3_HEAD_DIM         (V3_D_MODEL / V3_NUM_HEADS)       // 32
#define V3_REL_BIAS_SIZE    225                               // 15x15
#define V3_VAL_HIDDEN       128

typedef struct {
    int            dtype;   // 0 = fp32, 1 = int8 per-channel
    int            rows;
    int            cols;
    const float   *w_f32;   // non-null when dtype == 0
    const float   *scales;  // non-null when dtype == 1 (length rows)
    const int8_t  *w_i8;    // non-null when dtype == 1 (length rows * cols)
    const float   *bias;    // length rows
} V3Linear;

typedef struct {
    const float *weight; // length dim
    const float *bias;   // length dim
} V3LayerNorm;

typedef struct {
    V3LayerNorm  norm1;
    V3Linear     qkv;       // (3*D, D)
    V3Linear     proj;      // (D, D)
    const float *rel_bias;  // (H, 225)
    V3LayerNorm  norm2;
    V3Linear     ffn_fc1;   // (FFN, D)
    V3Linear     ffn_fc2;   // (D, FFN)
    V3Linear     cond_proj; // (4*D, D)
} V3Block;

typedef struct {
    int          loaded;
    uint32_t     num_tensors;
    uint32_t     total_params;

    V3Linear     sq_embed;      // (D, 48)
    const float *pos_embed;     // (64, D) fp32
    V3Linear     cond_fc1;      // (D, 42)
    V3Linear     cond_fc2;      // (D, D)
    V3Block      blocks[V3_NUM_LAYERS];
    V3LayerNorm  final_norm;

    V3Linear     pol_from;      // (D, D)
    V3Linear     pol_to;        // (D, D)
    V3Linear     pol_from_bias; // (1, D)
    V3Linear     pol_to_bias;   // (1, D)
    const float *pol_rel_bias;  // (225)
    V3Linear     promo_head;    // (4, D)

    V3Linear     val_fc1;       // (128, 2*D)
    V3Linear     val_fc2;       // (3, 128)
} ViatoNetV3;

// Static reusable scratchpad (zero malloc for wasm32 -nostdlib)
typedef struct {
    float sq_feats[V3_NUM_SQUARES * V3_SQ_FEAT_DIM]; // 12 KB
    float glob[V3_GLOBAL_DIM];                       // 128 B
    float elo_rbf[V3_ELO_BRACKETS];                  // 40 B
    float x[V3_NUM_SQUARES * V3_D_MODEL];            // 64 KB
    float h[V3_NUM_SQUARES * V3_D_MODEL];            // 64 KB
    float qkv[V3_NUM_SQUARES * 3 * V3_D_MODEL];      // 192 KB
    float attn_out[V3_NUM_SQUARES * V3_D_MODEL];     // 64 KB
    float ffn_h[V3_FFN_DIM];                         // 3 KB
    float cond[V3_D_MODEL];                          // 1 KB
    float cond_tmp[V3_D_MODEL];                      // 1 KB
    float cond_mod[4 * V3_D_MODEL];                  // 4 KB
    float pol_q[V3_NUM_SQUARES * V3_D_MODEL];        // 64 KB
    float pol_k[V3_NUM_SQUARES * V3_D_MODEL];        // 64 KB
    float pol_fb[V3_NUM_SQUARES];                    // 256 B
    float pol_tb[V3_NUM_SQUARES];                    // 256 B
    float x_mean[V3_D_MODEL];                        // 1 KB
    float pooled[2 * V3_D_MODEL];                    // 2 KB
    float val_h[V3_VAL_HIDDEN];                      // 512 B
    float promo_logits[4];
    float wdl_logits[3];
} V3Scratch;

static inline int v3_streq(const char *a, const char *b) {
    while (*a && *b) {
        if (*a != *b) return 0;
        a++; b++;
    }
    return *a == '\0' && *b == '\0';
}

static inline int v3_parse_block_name(const char *name, const char **rest_out) {
    const char *p = name;
    const char *pref = "blocks.";
    while (*pref) {
        if (*p++ != *pref++) return -1;
    }
    if (*p < '0' || *p > '9') return -1;
    int idx = 0;
    while (*p >= '0' && *p <= '9') {
        idx = idx * 10 + (*p - '0');
        p++;
    }
    if (*p != '.') return -1;
    *rest_out = p + 1;
    return idx;
}

static int v3_bind_weight(V3Linear *lin, const ViatoV3TensorDesc *d, const uint8_t *ptr, int exp_rows, int exp_cols) {
    if ((int)d->rows != exp_rows || (int)d->cols != exp_cols) return 0;
    if (d->dtype == 0) {
        size_t need = (size_t)exp_rows * (size_t)exp_cols * 4u;
        if (d->byte_length != need) return 0;
        lin->dtype = 0;
        lin->rows = exp_rows;
        lin->cols = exp_cols;
        lin->w_f32 = (const float *)ptr;
        lin->scales = NULL;
        lin->w_i8 = NULL;
        return 1;
    } else if (d->dtype == 1) {
        size_t need = (size_t)exp_rows * 4u + (size_t)exp_rows * (size_t)exp_cols;
        if (d->byte_length != need) return 0;
        lin->dtype = 1;
        lin->rows = exp_rows;
        lin->cols = exp_cols;
        lin->w_f32 = NULL;
        lin->scales = (const float *)ptr;
        lin->w_i8 = (const int8_t *)(ptr + (size_t)exp_rows * 4u);
        return 1;
    }
    return 0;
}

static int v3_bind_fp32(const float **dst, const ViatoV3TensorDesc *d, const uint8_t *ptr, size_t exp_elems) {
    if (d->dtype != 0) return 0;
    if ((size_t)d->rows * (size_t)d->cols != exp_elems) return 0;
    if (d->byte_length != exp_elems * 4u) return 0;
    *dst = (const float *)ptr;
    return 1;
}

static int v3_linear_ready(const V3Linear *l) {
    if (!l->bias) return 0;
    if (l->dtype == 0) return l->w_f32 != NULL;
    if (l->dtype == 1) return l->scales != NULL && l->w_i8 != NULL;
    return 0;
}

// Parse & bind a VIATNET3 binary blob in-place (caller must keep `data` alive and 4-byte aligned).
static int v3_net_load(ViatoNetV3 *net, const uint8_t *data, size_t len) {
    if (!net || !data || len < sizeof(ViatoV3Header)) return 0;
    const ViatoV3Header *hdr = (const ViatoV3Header *)data;
    if (hdr->magic != VIATO_V3_MAGIC || hdr->version != VIATO_V3_VERSION) return 0;
    if (hdr->d_model != V3_D_MODEL || hdr->num_layers != V3_NUM_LAYERS ||
        hdr->num_heads != V3_NUM_HEADS || hdr->ffn_dim != V3_FFN_DIM ||
        hdr->sq_feat_dim != V3_SQ_FEAT_DIM || hdr->global_dim != V3_GLOBAL_DIM) {
        return 0;
    }
    if (hdr->num_tensors == 0 || hdr->num_tensors > 256) return 0;

    size_t dir_bytes = (size_t)hdr->num_tensors * sizeof(ViatoV3TensorDesc);
    size_t payload_base = sizeof(ViatoV3Header) + dir_bytes;
    if (payload_base > len) return 0;
    size_t payload_len = len - payload_base;

    ViatoNetV3 tmp;
    uint8_t *tp = (uint8_t *)&tmp;
    for (size_t i = 0; i < sizeof(tmp); i++) tp[i] = 0;

    const ViatoV3TensorDesc *descs = (const ViatoV3TensorDesc *)(data + sizeof(ViatoV3Header));
    const uint8_t *payload = data + payload_base;

    for (uint32_t i = 0; i < hdr->num_tensors; i++) {
        const ViatoV3TensorDesc *d = &descs[i];
        if ((d->data_offset & 3u) != 0) return 0;
        if ((size_t)d->data_offset > payload_len || (size_t)d->byte_length > payload_len - (size_t)d->data_offset) {
            return 0;
        }
        char name[49];
        for (int c = 0; c < 48; c++) name[c] = d->name[c];
        name[48] = '\0';

        const uint8_t *ptr = payload + d->data_offset;
        const char *rest = NULL;
        int bi = v3_parse_block_name(name, &rest);
        int ok = 1;

        if (bi >= 0) {
            if (bi >= V3_NUM_LAYERS) return 0;
            V3Block *blk = &tmp.blocks[bi];
            if      (v3_streq(rest, "norm1.weight"))     ok = v3_bind_fp32(&blk->norm1.weight, d, ptr, V3_D_MODEL);
            else if (v3_streq(rest, "norm1.bias"))       ok = v3_bind_fp32(&blk->norm1.bias, d, ptr, V3_D_MODEL);
            else if (v3_streq(rest, "attn.qkv.weight"))  ok = v3_bind_weight(&blk->qkv, d, ptr, 3 * V3_D_MODEL, V3_D_MODEL);
            else if (v3_streq(rest, "attn.qkv.bias"))    ok = v3_bind_fp32(&blk->qkv.bias, d, ptr, 3 * V3_D_MODEL);
            else if (v3_streq(rest, "attn.proj.weight")) ok = v3_bind_weight(&blk->proj, d, ptr, V3_D_MODEL, V3_D_MODEL);
            else if (v3_streq(rest, "attn.proj.bias"))   ok = v3_bind_fp32(&blk->proj.bias, d, ptr, V3_D_MODEL);
            else if (v3_streq(rest, "attn.rel_bias"))    ok = v3_bind_fp32(&blk->rel_bias, d, ptr, V3_NUM_HEADS * V3_REL_BIAS_SIZE);
            else if (v3_streq(rest, "norm2.weight"))     ok = v3_bind_fp32(&blk->norm2.weight, d, ptr, V3_D_MODEL);
            else if (v3_streq(rest, "norm2.bias"))       ok = v3_bind_fp32(&blk->norm2.bias, d, ptr, V3_D_MODEL);
            else if (v3_streq(rest, "ffn_fc1.weight"))   ok = v3_bind_weight(&blk->ffn_fc1, d, ptr, V3_FFN_DIM, V3_D_MODEL);
            else if (v3_streq(rest, "ffn_fc1.bias"))     ok = v3_bind_fp32(&blk->ffn_fc1.bias, d, ptr, V3_FFN_DIM);
            else if (v3_streq(rest, "ffn_fc2.weight"))   ok = v3_bind_weight(&blk->ffn_fc2, d, ptr, V3_D_MODEL, V3_FFN_DIM);
            else if (v3_streq(rest, "ffn_fc2.bias"))     ok = v3_bind_fp32(&blk->ffn_fc2.bias, d, ptr, V3_D_MODEL);
            else if (v3_streq(rest, "cond_proj.weight")) ok = v3_bind_weight(&blk->cond_proj, d, ptr, 4 * V3_D_MODEL, V3_D_MODEL);
            else if (v3_streq(rest, "cond_proj.bias"))   ok = v3_bind_fp32(&blk->cond_proj.bias, d, ptr, 4 * V3_D_MODEL);
        } else {
            if      (v3_streq(name, "sq_embed.weight"))      ok = v3_bind_weight(&tmp.sq_embed, d, ptr, V3_D_MODEL, V3_SQ_FEAT_DIM);
            else if (v3_streq(name, "sq_embed.bias"))        ok = v3_bind_fp32(&tmp.sq_embed.bias, d, ptr, V3_D_MODEL);
            else if (v3_streq(name, "pos_embed"))            ok = v3_bind_fp32(&tmp.pos_embed, d, ptr, V3_NUM_SQUARES * V3_D_MODEL);
            else if (v3_streq(name, "cond_fc1.weight"))      ok = v3_bind_weight(&tmp.cond_fc1, d, ptr, V3_D_MODEL, V3_COND_IN_DIM);
            else if (v3_streq(name, "cond_fc1.bias"))        ok = v3_bind_fp32(&tmp.cond_fc1.bias, d, ptr, V3_D_MODEL);
            else if (v3_streq(name, "cond_fc2.weight"))      ok = v3_bind_weight(&tmp.cond_fc2, d, ptr, V3_D_MODEL, V3_D_MODEL);
            else if (v3_streq(name, "cond_fc2.bias"))        ok = v3_bind_fp32(&tmp.cond_fc2.bias, d, ptr, V3_D_MODEL);
            else if (v3_streq(name, "final_norm.weight"))    ok = v3_bind_fp32(&tmp.final_norm.weight, d, ptr, V3_D_MODEL);
            else if (v3_streq(name, "final_norm.bias"))      ok = v3_bind_fp32(&tmp.final_norm.bias, d, ptr, V3_D_MODEL);
            else if (v3_streq(name, "pol_from.weight"))      ok = v3_bind_weight(&tmp.pol_from, d, ptr, V3_D_MODEL, V3_D_MODEL);
            else if (v3_streq(name, "pol_from.bias"))        ok = v3_bind_fp32(&tmp.pol_from.bias, d, ptr, V3_D_MODEL);
            else if (v3_streq(name, "pol_to.weight"))        ok = v3_bind_weight(&tmp.pol_to, d, ptr, V3_D_MODEL, V3_D_MODEL);
            else if (v3_streq(name, "pol_to.bias"))          ok = v3_bind_fp32(&tmp.pol_to.bias, d, ptr, V3_D_MODEL);
            else if (v3_streq(name, "pol_from_bias.weight")) ok = v3_bind_weight(&tmp.pol_from_bias, d, ptr, 1, V3_D_MODEL);
            else if (v3_streq(name, "pol_from_bias.bias"))   ok = v3_bind_fp32(&tmp.pol_from_bias.bias, d, ptr, 1);
            else if (v3_streq(name, "pol_to_bias.weight"))   ok = v3_bind_weight(&tmp.pol_to_bias, d, ptr, 1, V3_D_MODEL);
            else if (v3_streq(name, "pol_to_bias.bias"))     ok = v3_bind_fp32(&tmp.pol_to_bias.bias, d, ptr, 1);
            else if (v3_streq(name, "pol_rel_bias"))         ok = v3_bind_fp32(&tmp.pol_rel_bias, d, ptr, V3_REL_BIAS_SIZE);
            else if (v3_streq(name, "promo_head.weight"))    ok = v3_bind_weight(&tmp.promo_head, d, ptr, 4, V3_D_MODEL);
            else if (v3_streq(name, "promo_head.bias"))      ok = v3_bind_fp32(&tmp.promo_head.bias, d, ptr, 4);
            else if (v3_streq(name, "val_fc1.weight"))       ok = v3_bind_weight(&tmp.val_fc1, d, ptr, V3_VAL_HIDDEN, 2 * V3_D_MODEL);
            else if (v3_streq(name, "val_fc1.bias"))         ok = v3_bind_fp32(&tmp.val_fc1.bias, d, ptr, V3_VAL_HIDDEN);
            else if (v3_streq(name, "val_fc2.weight"))       ok = v3_bind_weight(&tmp.val_fc2, d, ptr, 3, V3_VAL_HIDDEN);
            else if (v3_streq(name, "val_fc2.bias"))         ok = v3_bind_fp32(&tmp.val_fc2.bias, d, ptr, 3);
        }
        if (!ok) return 0;
    }

    // Verify all required tensors were bound
    if (!v3_linear_ready(&tmp.sq_embed) || !tmp.pos_embed ||
        !v3_linear_ready(&tmp.cond_fc1) || !v3_linear_ready(&tmp.cond_fc2) ||
        !tmp.final_norm.weight || !tmp.final_norm.bias ||
        !v3_linear_ready(&tmp.pol_from) || !v3_linear_ready(&tmp.pol_to) ||
        !v3_linear_ready(&tmp.pol_from_bias) || !v3_linear_ready(&tmp.pol_to_bias) ||
        !tmp.pol_rel_bias || !v3_linear_ready(&tmp.promo_head) ||
        !v3_linear_ready(&tmp.val_fc1) || !v3_linear_ready(&tmp.val_fc2)) {
        return 0;
    }
    for (int i = 0; i < V3_NUM_LAYERS; i++) {
        const V3Block *blk = &tmp.blocks[i];
        if (!blk->norm1.weight || !blk->norm1.bias ||
            !v3_linear_ready(&blk->qkv) || !v3_linear_ready(&blk->proj) || !blk->rel_bias ||
            !blk->norm2.weight || !blk->norm2.bias ||
            !v3_linear_ready(&blk->ffn_fc1) || !v3_linear_ready(&blk->ffn_fc2) ||
            !v3_linear_ready(&blk->cond_proj)) {
            return 0;
        }
    }

    tmp.loaded = 1;
    tmp.num_tensors = hdr->num_tensors;
    tmp.total_params = hdr->total_params;
    *net = tmp;
    return 1;
}

static inline int v3_net_validate(const uint8_t *data, size_t len) {
    ViatoNetV3 dummy;
    return v3_net_load(&dummy, data, len);
}

// Exact erf-based GELU matching PyTorch F.gelu (approximate='none')
// Abramowitz & Stegun 7.1.26 (max error ~1.5e-7)
static inline float v3_erff(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = (x < 0.0f) ? -x : x;
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                 - 0.284496736f) * t + 0.254829592f) * t;
    float y = 1.0f - poly * v_expf(-ax * ax);
    return sign * y;
}

static inline float v3_geluf(float x) {
    return 0.5f * x * (1.0f + v3_erff(x * 0.7071067811865475f));
}

static inline float v3_dot_i8_f32(const int8_t *w, const float *x, int n) {
#ifdef __wasm_simd128__
    v128_t acc0 = wasm_f32x4_splat(0.0f);
    v128_t acc1 = wasm_f32x4_splat(0.0f);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        v128_t wi16 = wasm_i16x8_load8x8(w + i);
        v128_t w0 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(wi16));
        v128_t w1 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(wi16));
        v128_t x0 = wasm_v128_load(x + i);
        v128_t x1 = wasm_v128_load(x + i + 4);
        acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(w0, x0));
        acc1 = wasm_f32x4_add(acc1, wasm_f32x4_mul(w1, x1));
    }
    v128_t acc = wasm_f32x4_add(acc0, acc1);
    float s = wasm_f32x4_extract_lane(acc, 0) + wasm_f32x4_extract_lane(acc, 1) +
              wasm_f32x4_extract_lane(acc, 2) + wasm_f32x4_extract_lane(acc, 3);
    for (; i < n; i++) s += (float)w[i] * x[i];
    return s;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += (float)w[i]     * x[i];
        s1 += (float)w[i + 1] * x[i + 1];
        s2 += (float)w[i + 2] * x[i + 2];
        s3 += (float)w[i + 3] * x[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) s += (float)w[i] * x[i];
    return s;
#endif
}

static inline float v3_dot_f32(const float *a, const float *b, int n) {
#ifdef __wasm_simd128__
    v128_t acc0 = wasm_f32x4_splat(0.0f);
    v128_t acc1 = wasm_f32x4_splat(0.0f);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(wasm_v128_load(a + i), wasm_v128_load(b + i)));
        acc1 = wasm_f32x4_add(acc1, wasm_f32x4_mul(wasm_v128_load(a + i + 4), wasm_v128_load(b + i + 4)));
    }
    v128_t acc = wasm_f32x4_add(acc0, acc1);
    float s = wasm_f32x4_extract_lane(acc, 0) + wasm_f32x4_extract_lane(acc, 1) +
              wasm_f32x4_extract_lane(acc, 2) + wasm_f32x4_extract_lane(acc, 3);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
#else
    return dot_f32(a, b, n);
#endif
}

static inline void v3_linear_vec(const V3Linear *lin, const float *x, float *out) {
    int rows = lin->rows;
    int cols = lin->cols;
    const float *bias = lin->bias;
    if (lin->dtype == 1) {
        const float *scales = lin->scales;
        const int8_t *w = lin->w_i8;
        for (int r = 0; r < rows; r++) {
            out[r] = bias[r] + scales[r] * v3_dot_i8_f32(w + r * cols, x, cols);
        }
    } else {
        const float *w = lin->w_f32;
        for (int r = 0; r < rows; r++) {
            out[r] = bias[r] + v3_dot_f32(w + r * cols, x, cols);
        }
    }
}

static inline void v3_layernorm_adaln(
    const float *x, const V3LayerNorm *ln,
    const float *gamma_scale, const float *beta_shift,
    float *out, int n
) {
    float mean = 0.0f;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= (float)n;
    float var = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    var /= (float)n;
    float inv_std = 1.0f / v_sqrtf(var + 1e-5f);
    for (int i = 0; i < n; i++) {
        float nv = (x[i] - mean) * inv_std * ln->weight[i] + ln->bias[i];
        out[i] = nv * gamma_scale[i] + beta_shift[i];
    }
}

static inline void v3_layernorm(const float *x, const V3LayerNorm *ln, float *out, int n) {
    float mean = 0.0f;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= (float)n;
    float var = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    var /= (float)n;
    float inv_std = 1.0f / v_sqrtf(var + 1e-5f);
    for (int i = 0; i < n; i++) {
        out[i] = (x[i] - mean) * inv_std * ln->weight[i] + ln->bias[i];
    }
}

static inline int v3_rel_idx(int i, int j) {
    int dr = (j >> 3) - (i >> 3) + 7;
    int df = (j & 7) - (i & 7) + 7;
    return dr * 15 + df;
}

// Runs the shared Transformer trunk + value/promo heads, leaving final_norm(x) in sc->x.
static void v3_net_forward_trunk(
    const ViatoNetV3 *net,
    V3Scratch *sc,
    const Board *b,
    const uint8_t prev_piece[64],
    int has_prev,
    float mover_elo,
    int tc_class,
    int platform,
    float clk_sec
) {
    v3_encode_position(b, prev_piece, has_prev, mover_elo, tc_class, platform, clk_sec,
                       sc->sq_feats, sc->glob, sc->elo_rbf);

    // Conditioning MLP: [glob(32), elo_rbf(10)] -> D -> D
    float cond_in[V3_COND_IN_DIM];
    for (int i = 0; i < V3_GLOBAL_DIM; i++) cond_in[i] = sc->glob[i];
    for (int i = 0; i < V3_ELO_BRACKETS; i++) cond_in[V3_GLOBAL_DIM + i] = sc->elo_rbf[i];
    v3_linear_vec(&net->cond_fc1, cond_in, sc->cond_tmp);
    for (int i = 0; i < V3_D_MODEL; i++) sc->cond_tmp[i] = v3_geluf(sc->cond_tmp[i]);
    v3_linear_vec(&net->cond_fc2, sc->cond_tmp, sc->cond);
    for (int i = 0; i < V3_D_MODEL; i++) sc->cond[i] = v3_geluf(sc->cond[i]);

    // Input projection + absolute positional embedding
    for (int s = 0; s < V3_NUM_SQUARES; s++) {
        float *xs = &sc->x[s * V3_D_MODEL];
        v3_linear_vec(&net->sq_embed, &sc->sq_feats[s * V3_SQ_FEAT_DIM], xs);
        const float *pe = &net->pos_embed[s * V3_D_MODEL];
        for (int d = 0; d < V3_D_MODEL; d++) xs[d] += pe[d];
    }

    // 6 AdaLN Pre-Norm Transformer blocks
    const float attn_scale = 0.1767766953f; // 1 / sqrt(32)
    for (int li = 0; li < V3_NUM_LAYERS; li++) {
        const V3Block *blk = &net->blocks[li];
        v3_linear_vec(&blk->cond_proj, sc->cond, sc->cond_mod);
        float *g1 = &sc->cond_mod[0 * V3_D_MODEL];
        float *b1 = &sc->cond_mod[1 * V3_D_MODEL];
        float *g2 = &sc->cond_mod[2 * V3_D_MODEL];
        float *b2 = &sc->cond_mod[3 * V3_D_MODEL];
        for (int d = 0; d < V3_D_MODEL; d++) {
            g1[d] = 1.0f + v_tanhf(g1[d]);
            g2[d] = 1.0f + v_tanhf(g2[d]);
        }

        // Norm1 + QKV
        for (int s = 0; s < V3_NUM_SQUARES; s++) {
            float *hs = &sc->h[s * V3_D_MODEL];
            v3_layernorm_adaln(&sc->x[s * V3_D_MODEL], &blk->norm1, g1, b1, hs, V3_D_MODEL);
            v3_linear_vec(&blk->qkv, hs, &sc->qkv[s * 3 * V3_D_MODEL]);
        }

        // Relative Multi-Head Self-Attention (8 heads x 32 dims)
        for (int hi = 0; hi < V3_NUM_HEADS; hi++) {
            int hoff = hi * V3_HEAD_DIM;
            const float *rb = &blk->rel_bias[hi * V3_REL_BIAS_SIZE];
            for (int i = 0; i < V3_NUM_SQUARES; i++) {
                const float *qi = &sc->qkv[i * 3 * V3_D_MODEL + hoff];
                float scores[V3_NUM_SQUARES];
                float smax = -1e30f;
                for (int j = 0; j < V3_NUM_SQUARES; j++) {
                    const float *kj = &sc->qkv[j * 3 * V3_D_MODEL + V3_D_MODEL + hoff];
                    float scv = v3_dot_f32(qi, kj, V3_HEAD_DIM) * attn_scale + rb[v3_rel_idx(i, j)];
                    scores[j] = scv;
                    if (scv > smax) smax = scv;
                }
                float ssum = 0.0f;
                for (int j = 0; j < V3_NUM_SQUARES; j++) {
                    float e = v_expf(scores[j] - smax);
                    scores[j] = e;
                    ssum += e;
                }
                float sinv = 1.0f / (ssum + 1e-12f);
                float *oi = &sc->attn_out[i * V3_D_MODEL + hoff];
                for (int d = 0; d < V3_HEAD_DIM; d++) oi[d] = 0.0f;
                for (int j = 0; j < V3_NUM_SQUARES; j++) {
                    float w = scores[j] * sinv;
                    const float *vj = &sc->qkv[j * 3 * V3_D_MODEL + 2 * V3_D_MODEL + hoff];
                    for (int d = 0; d < V3_HEAD_DIM; d++) oi[d] += w * vj[d];
                }
            }
        }

        // Attention output projection + residual
        for (int s = 0; s < V3_NUM_SQUARES; s++) {
            float *xs = &sc->x[s * V3_D_MODEL];
            float *hs = &sc->h[s * V3_D_MODEL];
            v3_linear_vec(&blk->proj, &sc->attn_out[s * V3_D_MODEL], hs);
            for (int d = 0; d < V3_D_MODEL; d++) xs[d] += hs[d];
        }

        // Norm2 + FFN + residual
        for (int s = 0; s < V3_NUM_SQUARES; s++) {
            float *xs = &sc->x[s * V3_D_MODEL];
            float *hs = &sc->h[s * V3_D_MODEL];
            v3_layernorm_adaln(xs, &blk->norm2, g2, b2, hs, V3_D_MODEL);
            v3_linear_vec(&blk->ffn_fc1, hs, sc->ffn_h);
            for (int d = 0; d < V3_FFN_DIM; d++) sc->ffn_h[d] = v3_geluf(sc->ffn_h[d]);
            v3_linear_vec(&blk->ffn_fc2, sc->ffn_h, hs);
            for (int d = 0; d < V3_D_MODEL; d++) xs[d] += hs[d];
        }
    }

    // Final LayerNorm + mean pool
    for (int d = 0; d < V3_D_MODEL; d++) sc->x_mean[d] = 0.0f;
    for (int s = 0; s < V3_NUM_SQUARES; s++) {
        float *xs = &sc->x[s * V3_D_MODEL];
        v3_layernorm(xs, &net->final_norm, xs, V3_D_MODEL);
        for (int d = 0; d < V3_D_MODEL; d++) sc->x_mean[d] += xs[d];
    }
    for (int d = 0; d < V3_D_MODEL; d++) sc->x_mean[d] *= (1.0f / 64.0f);

    // Promo head (Q, R, B, N)
    v3_linear_vec(&net->promo_head, sc->x_mean, sc->promo_logits);

    // WDL Value head
    for (int d = 0; d < V3_D_MODEL; d++) sc->pooled[d] = sc->x_mean[d];
    for (int d = 0; d < V3_D_MODEL; d++) sc->pooled[V3_D_MODEL + d] = sc->cond[d];
    v3_linear_vec(&net->val_fc1, sc->pooled, sc->val_h);
    for (int d = 0; d < V3_VAL_HIDDEN; d++) sc->val_h[d] = v3_geluf(sc->val_h[d]);
    v3_linear_vec(&net->val_fc2, sc->val_h, sc->wdl_logits);
}

static void v3_net_evaluate(
    const ViatoNetV3 *net,
    V3Scratch *sc,
    const Board *b,
    const uint8_t prev_piece[64],
    int has_prev,
    const Move *legal,
    int nlegal,
    float elo,
    int tc_class,
    int platform,
    int time_left_ms,
    float temperature,
    NetEval *out
) {
    float clk_sec = (time_left_ms > 0) ? ((float)time_left_ms * 0.001f) : 180.0f;
    v3_net_forward_trunk(net, sc, b, prev_piece, has_prev, elo, tc_class, platform, clk_sec);

    // Softmax WDL
    float vmax = sc->wdl_logits[0];
    if (sc->wdl_logits[1] > vmax) vmax = sc->wdl_logits[1];
    if (sc->wdl_logits[2] > vmax) vmax = sc->wdl_logits[2];
    float vsum = 0.0f;
    for (int k = 0; k < 3; k++) {
        out->wdl[k] = v_expf(sc->wdl_logits[k] - vmax);
        vsum += out->wdl[k];
    }
    float vinv = 1.0f / (vsum + 1e-12f);
    for (int k = 0; k < 3; k++) out->wdl[k] *= vinv;
    out->value = out->wdl[0] + 0.5f * out->wdl[1];

    if (nlegal <= 0) {
        out->entropy = 0.0f;
        return;
    }

    uint8_t from_done[64] = {0};
    uint8_t to_done[64] = {0};
    int us = b->side;
    const float pair_scale = 0.0625f; // 1 / sqrt(256)
    float max_logit = -1e30f;

    for (int i = 0; i < nlegal; i++) {
        Move m = legal[i];
        int rf = rel_sq(move_from(m), us);
        int rt = rel_sq(move_to(m), us);
        if (!from_done[rf]) {
            v3_linear_vec(&net->pol_from, &sc->x[rf * V3_D_MODEL], &sc->pol_q[rf * V3_D_MODEL]);
            v3_linear_vec(&net->pol_from_bias, &sc->x[rf * V3_D_MODEL], &sc->pol_fb[rf]);
            from_done[rf] = 1;
        }
        if (!to_done[rt]) {
            v3_linear_vec(&net->pol_to, &sc->x[rt * V3_D_MODEL], &sc->pol_k[rt * V3_D_MODEL]);
            v3_linear_vec(&net->pol_to_bias, &sc->x[rt * V3_D_MODEL], &sc->pol_tb[rt]);
            to_done[rt] = 1;
        }
        float logit = v3_dot_f32(&sc->pol_q[rf * V3_D_MODEL], &sc->pol_k[rt * V3_D_MODEL], V3_D_MODEL) * pair_scale
                    + sc->pol_fb[rf] + sc->pol_tb[rt] + net->pol_rel_bias[v3_rel_idx(rf, rt)];
        int promo = move_promo(m);
        if (promo != NO_PIECE) {
            int pi = (promo == QUEEN) ? 0 : (promo == ROOK ? 1 : (promo == BISHOP ? 2 : 3));
            logit += sc->promo_logits[pi];
        }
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

#endif // VIATO_NN_V3_H
