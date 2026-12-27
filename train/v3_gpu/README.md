# ViatoNet V3 GPU Training Suite (Stage 2)

64-Square Chess Transformer (**~4.2M–4.6M params**, ~4.5 MB symmetric per-channel INT8) targeting **>=50% Top-1 (Bullet, Blitz, Rapid)** and **>=80% mean Top-3** on **100K+ unseen Chess.com turns (1000–3000 Elo, 0% Stockfish)**.

## Files

| File | Purpose |
|---|---|
| `model_v3.py` | `ViatoNetV3`: 6-layer Pre-Norm Transformer (`d_model=256`, `8` heads, `ffn=768`), 2D relative chess geometry attention bias (`15x15`), AdaLN/FiLM 10-bracket Elo conditioning (`1050–3000`), bilinear `64x64` spatial policy head + WDL value head. |
| `dataset_v3.py` | Streaming encoder from Chess.com / Lichess TSV (`train/collect_chesscom.py`, `train/collect_v2_corpus.py`) to canonical `(64, 48)` square features (including `t-1` history, attacks, pins, hanging pieces, pawn structure) + `(32,)` global context (TC, Platform, Clock pressure). |
| `train_v3.py` | Mixed-precision (`bf16`/`fp16`) AdamW GPU trainer with `DataParallel` multi-GPU support, cosine LR + warmup, resume checkpoints, and unseen Chess.com validation metrics (`Top-1`, `Top-3`, `policy_loss`, `wdl_brier`). |
| `export_int8.py` | Exports `best_v3.pt` to `viato-v3-int8.bin` matching `src/v3_format.h` (`VIATNET3`, 48B header, 68B tensor descriptors, symmetric per-output-channel INT8). |
| `ViatoNet_V3_GPU_Training.ipynb` | Ready-to-upload Colab / Kaggle notebook covering setup, disjoint Chess.com data collection, training, full Bullet/Blitz/Rapid evaluation, and INT8 export. |

## Quick Run (Colab T4/L4/A100 or Kaggle 2×T4)

1. Upload `train/v3_gpu/ViatoNet_V3_GPU_Training.ipynb` to **Google Colab** or **Kaggle Notebooks** and select a **GPU** accelerator.
2. Run cells top-to-bottom. The notebook clones `vadchil/viato-engine`, installs `requirements.txt`, collects disjoint Chess.com training months (`2026/09, 2026/08, 2026/07`, excluding holdout usernames), trains `ViatoNetV3`, validates on unseen `2026/11, 2026/10` Chess.com turns, and exports `viato-v3-int8.bin`.
3. Download `viato-v3-int8.bin` into `data/viato-v3-int8.bin` for Stage 3 WASM SIMD128 loader integration.

## Format Verification (No GPU Required)

```bash
python train/v3_gpu/export_int8.py --verify-format
```
