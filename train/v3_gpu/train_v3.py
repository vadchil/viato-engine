"""
ViatoNet V3 GPU Trainer (Kaggle 2xT4 / Colab T4/L4/A100, 0% Stockfish)

Usage:
  python train/v3_gpu/train_v3.py \
    --train-chesscom data/chesscom_train.tsv \
    --train-lichess data/v2_train_games.tsv \
    --val-chesscom data/chesscom_unseen_100k.tsv \
    --epochs 6 --batch-size 512 --lr 6e-4 --out checkpoints/best_v3.pt
"""

import argparse
import math
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset_v3 import TsvChessIterableDataset
from model_v3 import ViatoNetV3


def make_loader(tsv_specs, batch_size, sample_prob, workers=2, seed=42, max_games=0):
    ds = TsvChessIterableDataset(tsv_specs, sample_prob=sample_prob, seed=seed, max_games=max_games)
    return DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def has_native_bf16() -> bool:
    """Return True only when CUDA supports native (non-emulated) BF16 (Ampere SM 8.0+)."""
    if not torch.cuda.is_available():
        return False
    try:
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            return False
    except TypeError:
        pass
    major, _minor = torch.cuda.get_device_capability()
    return major >= 8


def masked_policy_loss(logits: torch.Tensor, target: torch.Tensor, legal_mask: torch.Tensor, eps: float = 0.0) -> torch.Tensor:
    """Cross-entropy over legal moves only; distributes label smoothing strictly across legal moves."""
    logits_f = logits.float().masked_fill(~legal_mask, -1e9)
    log_probs = F.log_softmax(logits_f, dim=-1)
    nll = -log_probs.gather(dim=-1, index=target.unsqueeze(-1)).squeeze(-1)
    if eps <= 0.0:
        return nll.mean()
    legal_f = legal_mask.float()
    n_legal = legal_f.sum(dim=-1).clamp(min=1.0)
    smooth_loss = -(log_probs.masked_fill(~legal_mask, 0.0) * legal_f).sum(dim=-1) / n_legal
    return ((1.0 - eps) * nll + eps * smooth_loss).mean()


@torch.no_grad()
def evaluate(model, loader, device, max_batches: int = 0):
    model.eval()
    tot = 0
    top1 = 0
    top3 = 0
    pol_loss_sum = 0.0
    val_loss_sum = 0.0
    brier_sum = 0.0

    eval_dtype = torch.bfloat16 if has_native_bf16() else torch.float16
    for bi, batch in enumerate(loader):
        if max_batches > 0 and bi >= max_batches:
            break
        sq, glob, rbf, mask, target, _promo, wdl_t, _lt = [x.to(device, non_blocking=True) for x in batch]
        with torch.amp.autocast("cuda", dtype=eval_dtype, enabled=device.type == "cuda"):
            out = model(sq, glob, rbf, mask)

        logits = out["policy_logits"].float().masked_fill(~mask, -1e9)
        wdl_logits = out["wdl_logits"].float()
        pl = F.cross_entropy(logits, target, reduction="sum")
        vl = F.cross_entropy(wdl_logits, wdl_t, reduction="sum")

        probs_wdl = F.softmax(wdl_logits, dim=-1)
        exp_score = probs_wdl[:, 0] + 0.5 * probs_wdl[:, 1]
        y_score = torch.where(wdl_t == 0, 1.0, torch.where(wdl_t == 1, 0.5, 0.0))
        brier_sum += float(((exp_score - y_score) ** 2).sum().item())

        preds3 = torch.topk(logits, k=3, dim=-1).indices
        top1 += int((preds3[:, 0] == target).sum().item())
        top3 += int((preds3 == target.unsqueeze(-1)).any(dim=-1).sum().item())
        pol_loss_sum += float(pl.item())
        val_loss_sum += float(vl.item())
        tot += int(target.size(0))

    if tot == 0:
        return {"n": 0, "top1": 0.0, "top3": 0.0, "ploss": 9.9, "vloss": 9.9, "brier": 1.0}
    return {
        "n": tot,
        "top1": 100.0 * top1 / tot,
        "top3": 100.0 * top3 / tot,
        "ploss": pol_loss_sum / tot,
        "vloss": val_loss_sum / tot,
        "brier": brier_sum / tot,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-chesscom", default="")
    p.add_argument("--train-lichess", default="data/v2_train_games.tsv")
    p.add_argument("--val-chesscom", default="data/chesscom_unseen_100k.tsv")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--warmup-steps", type=int, default=600)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--label-smoothing", type=float, default=0.01)
    p.add_argument("--val-weight", type=float, default=0.45)
    p.add_argument("--time-weight", type=float, default=0.08)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--sample-prob", type=float, default=0.60)
    p.add_argument("--val-max-batches", type=int, default=80)
    p.add_argument("--out", default="checkpoints/best_v3.pt")
    p.add_argument("--resume", default="")
    p.add_argument("--smoke-test", action="store_true", help="Run a tiny forward/backward test with random tensors")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ViatoNetV3().to(device)
    print(f"ViatoNet V3 ready on {device} | params={model.count_params():,} ({model.count_params()/1e6:.2f}M)")

    if args.smoke_test:
        B = 4
        sq = torch.randn(B, 64, 48, device=device)
        gl = torch.randn(B, 32, device=device)
        rbf = torch.softmax(torch.randn(B, 10, device=device), dim=-1)
        mask = torch.zeros(B, 4096, dtype=torch.bool, device=device)
        mask[:, :32] = True
        tgt = torch.randint(0, 32, (B,), device=device)
        out = model(sq, gl, rbf, mask)
        loss = masked_policy_loss(out["policy_logits"], tgt, mask, eps=args.label_smoothing)
        assert torch.isfinite(loss), f"Non-finite smoke-test loss: {loss}"
        loss.backward()
        print("SMOKE_TEST_OK", {k: list(v.shape) for k, v in out.items()}, "loss=", round(float(loss.item()), 4))
        return

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if torch.cuda.device_count() > 1:
        print(f"Using DataParallel across {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))
    use_bf16 = has_native_bf16()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = device.type == "cuda" and not use_bf16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    prec_name = "cpu-fp32" if device.type != "cuda" else ("native-bf16" if use_bf16 else "fp16+gradscaler")
    cap_str = f"SM {'.'.join(map(str, torch.cuda.get_device_capability()))}" if device.type == "cuda" else "CPU"
    print(f"Precision mode: {prec_name} ({cap_str}) | lr={args.lr} | warmup={args.warmup_steps} | batch={args.batch_size}", flush=True)

    start_epoch = 1
    best_ploss = 1e9
    step = 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        raw_m = model.module if isinstance(model, nn.DataParallel) else model
        raw_m.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        step = ckpt.get("step", 0)
        best_ploss = ckpt.get("best_ploss", 1e9)
        print(f"Resumed from {args.resume} at epoch {start_epoch}, best_ploss={best_ploss:.4f}")

    train_specs = []
    if args.train_chesscom and os.path.exists(args.train_chesscom):
        train_specs.append((args.train_chesscom, 1))
    if args.train_lichess and os.path.exists(args.train_lichess):
        train_specs.append((args.train_lichess, 0))
    if not train_specs:
        raise FileNotFoundError("No valid training TSV found! Provide --train-chesscom and/or --train-lichess.")

    val_specs = [(args.val_chesscom, 1)] if args.val_chesscom and os.path.exists(args.val_chesscom) else []
    val_loader = make_loader(val_specs, args.batch_size, sample_prob=1.0, workers=1, seed=999) if val_specs else None

    consec_nan = 0
    consec_grad_nan = 0
    for ep in range(start_epoch, args.epochs + 1):
        model.train()
        t0 = time.time()
        tr_loader = make_loader(train_specs, args.batch_size, sample_prob=args.sample_prob, workers=args.workers, seed=100 + ep)
        run_p, run_v, run_n, run_t1 = 0.0, 0.0, 0, 0

        for batch in tr_loader:
            sq, glob, rbf, mask, target, promo, wdl_t, log_dt = [x.to(device, non_blocking=True) for x in batch]
            step += 1
            if step < args.warmup_steps:
                lr = args.lr * (step / float(args.warmup_steps))
            else:
                decay = min(1.0, (step - args.warmup_steps) / max(1, 35000))
                lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * decay))
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                out = model(sq, glob, rbf, mask)

            loss_p = masked_policy_loss(out["policy_logits"], target, mask, eps=args.label_smoothing)
            loss_v = F.cross_entropy(out["wdl_logits"].float(), wdl_t)
            loss_t = F.smooth_l1_loss(out["log_time_pred"].float(), log_dt.float())
            pm = promo >= 0
            loss_pr = F.cross_entropy(out["promo_logits"].float()[pm], promo[pm]) if pm.any() else torch.tensor(0.0, device=device)
            loss = loss_p + args.val_weight * loss_v + args.time_weight * loss_t + 0.1 * loss_pr

            if not torch.isfinite(loss):
                consec_nan += 1
                print(
                    f"[WARN Ep {ep} Step {step}] Non-finite loss: p={float(loss_p):.4f} v={float(loss_v):.4f} "
                    f"t={float(loss_t):.4f} pr={float(loss_pr):.4f} lr={lr:.2e} ({consec_nan}/10) -- skipping",
                    flush=True,
                )
                if consec_nan >= 10:
                    raise RuntimeError(f"Aborting: {consec_nan} consecutive non-finite loss steps (last step={step})")
                continue
            consec_nan = 0

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(grad_norm):
                consec_grad_nan += 1
                limit = 32 if use_scaler else 10
                if consec_grad_nan <= 5 or consec_grad_nan % 5 == 0 or consec_grad_nan >= limit:
                    print(
                        f"[WARN Ep {ep} Step {step}] Non-finite grad_norm={float(grad_norm)} lr={lr:.2e} "
                        f"scale={scaler.get_scale() if use_scaler else 1.0:.1f} ({consec_grad_nan}/{limit})",
                        flush=True,
                    )
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() < 1.0 or consec_grad_nan >= limit:
                        raise RuntimeError(f"Aborting: FP16 GradScaler diverged (scale={scaler.get_scale()}, consec={consec_grad_nan})")
                elif consec_grad_nan >= limit:
                    raise RuntimeError(f"Aborting: {consec_grad_nan} consecutive non-finite grad steps (last step={step})")
                continue
            consec_grad_nan = 0
            scaler.step(optimizer)
            scaler.update()

            bsz = int(target.size(0))
            run_p += float(loss_p.item()) * bsz
            run_v += float(loss_v.item()) * bsz
            run_t1 += int((out["policy_logits"].argmax(dim=-1) == target).sum().item())
            run_n += bsz

            if step % 250 == 0:
                print(
                    f"[Ep {ep} Step {step:6d}] lr={lr:.2e} tr_p={run_p/run_n:.4f} tr_top1={100*run_t1/run_n:.2f}% "
                    f"({run_n/(time.time()-t0):.0f} pos/s)",
                    flush=True,
                )

        if val_loader is not None:
            raw_m = model.module if isinstance(model, nn.DataParallel) else model
            vm = evaluate(raw_m, val_loader, device, max_batches=args.val_max_batches)
            is_best = vm["ploss"] < best_ploss
            print(
                f"EPOCH {ep}/{args.epochs} ({time.time()-t0:.1f}s) | TR Top1={100*run_t1/max(1,run_n):.2f}% p={run_p/max(1,run_n):.4f} "
                f"| VAL Chess.com (n={vm['n']}) Top1={vm['top1']:.2f}% Top3={vm['top3']:.2f}% "
                f"p={vm['ploss']:.4f} v={vm['vloss']:.4f} brier={vm['brier']:.4f} {'[BEST]' if is_best else ''}",
                flush=True,
            )
            if is_best:
                best_ploss = vm["ploss"]
                torch.save({"epoch": ep, "step": step, "best_ploss": best_ploss, "model": raw_m.state_dict(), "optimizer": optimizer.state_dict()}, args.out)
                print(f"Saved best checkpoint -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
