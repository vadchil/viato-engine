#ifndef VIATO_TT_H
#define VIATO_TT_H

#include <stdint.h>
#include "chess.h"

// Static zero-malloc Zobrist Neural Evaluation & Transposition Cache
// Reuses ViatoNet policy/value + tactical qsearch across MCTS transpositions (2x-4x effective depth)
#define NN_CACHE_BITS  15
#define NN_CACHE_SIZE  (1u << NN_CACHE_BITS)  // 32,768 slots (~7.25 MiB static in WASM linear memory)
#define NN_CACHE_MASK  (NN_CACHE_SIZE - 1u)
#define NN_CACHE_TOP_K 32

typedef struct {
    uint64_t key;
    uint32_t generation;
    float    value;
    float    wdl[3];
    float    entropy;
    int16_t  q_cp;
    uint8_t  has_q;
    uint8_t  num_stored;
    uint16_t move_u16[NN_CACHE_TOP_K];
    float    prior[NN_CACHE_TOP_K];
} NnCacheEntry;

typedef struct {
    NnCacheEntry entries[NN_CACHE_SIZE];
    uint32_t     generation;
    uint32_t     probes;
    uint32_t     hits;
    uint32_t     nn_evals;
} NnTranspositionTable;

static inline void tt_new_search(NnTranspositionTable *tt) {
    tt->generation++;
    if (tt->generation == 0) {
        for (uint32_t i = 0; i < NN_CACHE_SIZE; i++) tt->entries[i].generation = 0;
        tt->generation = 1;
    }
    tt->probes = 0;
    tt->hits = 0;
    tt->nn_evals = 0;
}

static inline uint64_t tt_make_key(uint64_t board_hash, int elo_bin, int tc_class, int tp_class) {
    uint64_t meta = ((uint64_t)(elo_bin & 0x3F))
                  | ((uint64_t)(tc_class & 0x3) << 6)
                  | ((uint64_t)(tp_class & 0x3) << 8);
    return board_hash ^ (meta * 0x9E3779B97F4A7C15ULL);
}

static inline int tt_probe(
    NnTranspositionTable *tt,
    uint64_t key,
    const Move *legal,
    int nlegal,
    float *out_value,
    float out_wdl[3],
    float *out_entropy,
    int *out_has_q,
    int *out_q_cp,
    float out_priors[256]
) {
    tt->probes++;
    const NnCacheEntry *e = &tt->entries[key & NN_CACHE_MASK];
    if (e->generation == 0 || e->key != key) return 0;

    tt->hits++;
    *out_value = e->value;
    out_wdl[0] = e->wdl[0];
    out_wdl[1] = e->wdl[1];
    out_wdl[2] = e->wdl[2];
    *out_entropy = e->entropy;
    *out_has_q = e->has_q;
    *out_q_cp = e->q_cp;

    // Reconstruct legal move priors from cached top-K entries
    float sum = 0.0f;
    for (int i = 0; i < nlegal; i++) {
        uint16_t mu = pack_move_u16(legal[i]);
        float p = 1e-4f;
        for (int k = 0; k < e->num_stored; k++) {
            if (e->move_u16[k] == mu) {
                p = e->prior[k];
                break;
            }
        }
        out_priors[i] = p;
        sum += p;
    }
    if (sum > 1e-9f) {
        float inv = 1.0f / sum;
        for (int i = 0; i < nlegal; i++) out_priors[i] *= inv;
    }
    return 1;
}

static inline void tt_store(
    NnTranspositionTable *tt,
    uint64_t key,
    const Move *legal,
    const float *probs,
    int nlegal,
    float value,
    const float wdl[3],
    float entropy,
    int has_q,
    int q_cp
) {
    NnCacheEntry *e = &tt->entries[key & NN_CACHE_MASK];
    e->key = key;
    e->generation = tt->generation;
    e->value = value;
    e->wdl[0] = wdl[0];
    e->wdl[1] = wdl[1];
    e->wdl[2] = wdl[2];
    e->entropy = entropy;
    e->has_q = (uint8_t)(has_q ? 1 : 0);
    if (q_cp > 30000) q_cp = 30000;
    if (q_cp < -30000) q_cp = -30000;
    e->q_cp = (int16_t)q_cp;

    int kmax = nlegal < NN_CACHE_TOP_K ? nlegal : NN_CACHE_TOP_K;
    // Partial selection sort for top-K priors
    int idx[256];
    for (int i = 0; i < nlegal; i++) idx[i] = i;
    for (int k = 0; k < kmax; k++) {
        int best = k;
        for (int j = k + 1; j < nlegal; j++) {
            if (probs[idx[j]] > probs[idx[best]]) best = j;
        }
        int tmp = idx[k]; idx[k] = idx[best]; idx[best] = tmp;
        e->move_u16[k] = pack_move_u16(legal[idx[k]]);
        e->prior[k] = probs[idx[k]];
    }
    e->num_stored = (uint8_t)kmax;
}

#endif // VIATO_TT_H
