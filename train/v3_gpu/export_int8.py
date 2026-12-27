"""
ViatoNet V3 INT8 Exporter — Matches src/v3_format.h byte-for-byte!

Binary layout:
  Header (<Q10I = 48 bytes):
    magic=0x3354454E54414956 ("VIATNET3"), version=3, quant_format=3,
    d_model, num_layers, num_heads, ffn_dim, sq_feat_dim, global_dim, num_tensors, total_params
  Tensor Directory (num_tensors * <48s5I = 68 bytes each):
    name[48], dtype (0=fp32, 1=int8_per_channel), rows, cols, data_offset, byte_length
  Payload:
    dtype 0 -> raw float32 array [rows * cols]
    dtype 1 -> float32 scales[rows] + int8 data[rows * cols]  (symmetric per-output-channel quantization)

Usage:
  python train/v3_gpu/export_int8.py --ckpt checkpoints/best_v3.pt --out data/viato-v3-int8.bin
  python train/v3_gpu/export_int8.py --verify-format   # pure-stdlib roundtrip check (no PyTorch needed)
"""

import argparse
import os
import struct

VIATO_V3_MAGIC = 0x3354454E54414956  # "VIATNET3"
VIATO_V3_VERSION = 3
VIATO_V3_QUANT_INT8 = 3
HEADER_FMT = "<Q10I"
DESC_FMT = "<48s5I"


def quantize_row_int8_py(row_vals: list[float]):
    max_abs = max((abs(v) for v in row_vals), default=0.0)
    scale = (max_abs / 127.0) if max_abs > 1e-12 else 1.0
    inv = 1.0 / scale
    q = [max(-127, min(127, int(round(v * inv)))) for v in row_vals]
    return scale, q


def pack_tensors(meta: dict, tensors: list[tuple[str, int, int, int, bytes]]) -> bytes:
    payload = bytearray()
    descs = bytearray()
    total_params = 0

    for name, dtype, rows, cols, raw in tensors:
        name_b = name.encode("ascii", errors="ignore")[:47].ljust(48, b"\x00")
        offset = len(payload)
        payload.extend(raw)
        pad = (-len(payload)) % 4
        if pad:
            payload.extend(b"\x00" * pad)
        descs.extend(struct.pack(DESC_FMT, name_b, dtype, rows, cols, offset, len(raw)))
        total_params += rows * cols

    hdr = struct.pack(
        HEADER_FMT,
        VIATO_V3_MAGIC,
        VIATO_V3_VERSION,
        VIATO_V3_QUANT_INT8,
        meta["d_model"],
        meta["num_layers"],
        meta["num_heads"],
        meta["ffn_dim"],
        meta["sq_feat_dim"],
        meta["global_dim"],
        len(tensors),
        total_params,
    )
    return hdr + bytes(descs) + bytes(payload)


def verify_format_roundtrip():
    assert struct.calcsize(HEADER_FMT) == 48, f"Header must be 48B, got {struct.calcsize(HEADER_FMT)}"
    assert struct.calcsize(DESC_FMT) == 68, f"Desc must be 68B, got {struct.calcsize(DESC_FMT)}"

    w0 = [0.25, -0.5, 0.75, -1.0]
    sc, q = quantize_row_int8_py(w0)
    raw_i8 = struct.pack("<f4b", sc, *q)
    raw_f32 = struct.pack("<4f", *w0)
    blob = pack_tensors(
        {"d_model": 256, "num_layers": 6, "num_heads": 8, "ffn_dim": 768, "sq_feat_dim": 48, "global_dim": 32},
        [("test.weight", 1, 1, 4, raw_i8), ("test.bias", 0, 1, 4, raw_f32)],
    )
    magic, ver, qfmt, dm, nl, nh, ffn, sf, gd, nt, tp = struct.unpack_from(HEADER_FMT, blob, 0)
    assert magic == VIATO_V3_MAGIC and ver == 3 and qfmt == 3 and nt == 2 and tp == 8
    d0 = struct.unpack_from(DESC_FMT, blob, 48)
    d1 = struct.unpack_from(DESC_FMT, blob, 48 + 68)
    assert d0[0].rstrip(b"\x00") == b"test.weight" and d0[1] == 1 and d0[5] == 8
    assert d1[0].rstrip(b"\x00") == b"test.bias" and d1[1] == 0 and d1[5] == 16
    p_base = 48 + 2 * 68
    sc_u, *q_u = struct.unpack_from("<f4b", blob, p_base + d0[4])
    max_err = max(abs(w0[i] - sc_u * q_u[i]) for i in range(4))
    assert max_err < 0.01, f"Quant error too high: {max_err}"
    print(
        f"[PASS] V3 INT8 format roundtrip verified | header=48B desc=68B "
        f"magic={blob[:8].decode()} max_err={max_err:.6f} blob={len(blob)}B"
    )


def export_checkpoint(ckpt_path: str, out_path: str):
    import numpy as np
    import torch
    from model_v3 import ViatoNetV3

    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = ckpt["model"] if "model" in ckpt else ckpt
    model = ViatoNetV3()
    model.load_state_dict(sd, strict=False)
    state = model.state_dict()

    tensors = []
    fp32_bytes = 0
    max_q_err = 0.0
    for name, tensor in state.items():
        arr = tensor.detach().float().cpu().numpy()
        fp32_bytes += arr.size * 4
        if name.startswith("time_fc"):
            continue
        if arr.ndim == 2 and arr.shape[0] >= 16 and arr.shape[1] >= 16:
            rows, cols = arr.shape
            max_abs = np.max(np.abs(arr), axis=1)
            scales = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0).astype(np.float32)
            q = np.clip(np.rint(arr / scales[:, None]), -127, 127).astype(np.int8)
            err = float(np.max(np.abs(arr - q.astype(np.float32) * scales[:, None])))
            if err > max_q_err:
                max_q_err = err
            raw = scales.tobytes() + q.tobytes()
            tensors.append((name, 1, rows, cols, raw))
        else:
            flat = arr.reshape(-1).astype(np.float32)
            rows = int(arr.shape[0]) if arr.ndim >= 1 else 1
            cols = int(flat.size // max(1, rows))
            tensors.append((name, 0, rows, cols, flat.tobytes()))

    blob = pack_tensors(
        {
            "d_model": model.d_model,
            "num_layers": model.num_layers,
            "num_heads": model.num_heads,
            "ffn_dim": model.ffn_dim,
            "sq_feat_dim": model.sq_feat_dim,
            "global_dim": model.global_dim,
        },
        tensors,
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(blob)

    print(
        f"Exported {out_path}: {len(blob)/1024/1024:.2f} MB (INT8) vs {fp32_bytes/1024/1024:.2f} MB (FP32) "
        f"| ratio={fp32_bytes/len(blob):.2f}x | tensors={len(tensors)} | max_q_err={max_q_err:.5f}"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/best_v3.pt")
    p.add_argument("--out", default="data/viato-v3-int8.bin")
    p.add_argument("--verify-format", action="store_true")
    args = p.parse_args()
    if args.verify_format:
        verify_format_roundtrip()
    else:
        export_checkpoint(args.ckpt, args.out)


if __name__ == "__main__":
    main()
