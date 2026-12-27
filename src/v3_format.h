#ifndef VIATO_V3_FORMAT_H
#define VIATO_V3_FORMAT_H

#include <stdint.h>

// Canonical binary specification for ViatoNet V3 (64-Square Chess Transformer, INT8 per-channel quantized)
// Shared contract between train/v3_gpu/export_int8.py and the C11/WASM Stage 3 runtime loader.
#define VIATO_V3_MAGIC        0x3354454E54414956ULL // "VIATNET3"
#define VIATO_V3_VERSION      3u
#define VIATO_V3_QUANT_INT8   3u  // Per-output-channel symmetric int8 (scale float32 per row)

// Default V3 Transformer hyperparameters (~4.2M params -> ~4.3 MB INT8)
#define V3_NUM_SQUARES        64
#define V3_SQ_FEAT_DIM        48
#define V3_GLOBAL_DIM         32
#define V3_ELO_BRACKETS       10  // 1050, 1250, 1450, 1650, 1850, 2050, 2250, 2500, 2750, 3000
#define V3_D_MODEL            256
#define V3_NUM_LAYERS         6
#define V3_NUM_HEADS          8
#define V3_FFN_DIM            768

typedef struct {
    uint64_t magic;           // VIATO_V3_MAGIC
    uint32_t version;         // 3
    uint32_t quant_format;    // 3 = INT8 per-channel, 1 = FP16, 2 = FP32
    uint32_t d_model;
    uint32_t num_layers;
    uint32_t num_heads;
    uint32_t ffn_dim;
    uint32_t sq_feat_dim;
    uint32_t global_dim;
    uint32_t num_tensors;
    uint32_t total_params;
} ViatoV3Header;

// Each tensor in viato-v3-int8.bin follows this directory entry:
// - dtype: 0 = fp32 (biases, norms, small tables), 1 = int8 per-channel (followed by float32 scales[rows] + int8 data[rows*cols])
typedef struct {
    char     name[48];
    uint32_t dtype;
    uint32_t rows;
    uint32_t cols;
    uint32_t data_offset;     // byte offset from start of payload
    uint32_t byte_length;
} ViatoV3TensorDesc;

#endif // VIATO_V3_FORMAT_H
