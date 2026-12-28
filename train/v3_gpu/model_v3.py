"""
ViatoNet V3 — 64-Square Chess Transformer for Human Move Prediction (Elo 1000-3000+, 0% Stockfish)

Architecture matches src/v3_format.h:
  - Input per square: (B, 64, 48) -> piece occupancy, t-1 history, attacks, hanging/last-move flags, pawn structure
  - Global context:   (B, 32)     -> castling, phase, material, king safety, TC (Bullet/Blitz/Rapid), Platform, Clock
  - Elo conditioning: (B, 10)     -> Gaussian RBF over 10 brackets (1050..3000) injected via AdaLN / FiLM per block
  - Trunk:            6 Pre-Norm Transformer blocks (d_model=256, nhead=8, ffn=768) with learned 2D relative
                      chess-board attention bias (15x15 dr/df table per head)
  - Policy Head:      Factorized spatial attention (64x64 From->To logits via Q*K/sqrt(d) + relative move bias
                      + promotion head for 8th-rank promotions) -> flat 4096 logits (+4 promo bias channel)
  - Value Head:       WDL 3-class head conditioned on Elo + global context
  - Aux Risk Head:    Optional move blunder-likelihood / think-time regularization head (dropped at INT8 runtime)

Estimated parameters (~4.2M-4.6M params -> ~4.4-4.8 MB symmetric per-channel INT8).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

V3_NUM_SQUARES = 64
V3_SQ_FEAT_DIM = 48
V3_GLOBAL_DIM = 32
V3_ELO_BRACKETS = 10
V3_D_MODEL = 256
V3_NUM_LAYERS = 6
V3_NUM_HEADS = 8
V3_FFN_DIM = 768

ELO_CENTERS_V3 = [
    1050.0, 1250.0, 1450.0, 1650.0, 1850.0,
    2050.0, 2250.0, 2500.0, 2750.0, 3000.0,
]


def compute_elo_rbf_tensor(elo: torch.Tensor, sigma: float = 220.0) -> torch.Tensor:
    """Compute normalized 10-bracket Gaussian RBF weights for Elo in [1000, 3000+]."""
    centers = torch.tensor(ELO_CENTERS_V3, dtype=elo.dtype, device=elo.device)
    elo_c = elo.clamp(900.0, 3200.0).unsqueeze(-1)
    w = torch.exp(-((elo_c - centers) ** 2) / (2.0 * sigma * sigma))
    return w / (w.sum(dim=-1, keepdim=True) + 1e-8)


def build_rel_pos_index() -> torch.Tensor:
    """Map every (sq_i, sq_j) pair in 64x64 to a 15x15 (dr+7)*15 + (df+7) relative index."""
    idx = torch.zeros(64, 64, dtype=torch.long)
    for i in range(64):
        ri, fi = divmod(i, 8)
        for j in range(64):
            rj, fj = divmod(j, 8)
            idx[i, j] = (rj - ri + 7) * 15 + (fj - fi + 7)
    return idx


class RelMultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.05):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)
        # Relative 2D chess geometry bias (15x15 = 225 offsets per head)
        self.rel_bias = nn.Parameter(torch.zeros(num_heads, 225))
        self.register_buffer("rel_idx", build_rel_pos_index(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, 64, D)
        scale = 1.0 / math.sqrt(self.head_dim)
        attn = (q.float() @ k.float().transpose(-2, -1)) * scale
        bias = self.rel_bias.float()[:, self.rel_idx].unsqueeze(0)  # (1, H, 64, 64)
        attn = F.softmax(attn + bias, dim=-1).to(v.dtype)
        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, N, C)
        return self.proj_drop(self.proj(out))


class AdaLNTransformerBlock(nn.Module):
    """Pre-Norm Transformer block modulated by FiLM/AdaLN Elo + TimeControl conditioning."""

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int, cond_dim: int, dropout: float = 0.05):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = RelMultiHeadSelfAttention(d_model, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn_fc1 = nn.Linear(d_model, ffn_dim)
        self.ffn_fc2 = nn.Linear(ffn_dim, d_model)
        self.drop = nn.Dropout(dropout)
        # Adaptive scale/shift (gamma1, beta1, gamma2, beta2) from conditioning vector
        self.cond_proj = nn.Linear(cond_dim, 4 * d_model)
        nn.init.zeros_(self.cond_proj.weight)
        nn.init.zeros_(self.cond_proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        g1, b1, g2, b2 = self.cond_proj(cond).chunk(4, dim=-1)
        h = self.norm1(x) * (1.0 + torch.tanh(g1).unsqueeze(1)) + b1.unsqueeze(1)
        x = x + self.attn(h)
        h2 = self.norm2(x) * (1.0 + torch.tanh(g2).unsqueeze(1)) + b2.unsqueeze(1)
        x = x + self.drop(self.ffn_fc2(F.gelu(self.ffn_fc1(h2))))
        return x


class ViatoNetV3(nn.Module):
    def __init__(
        self,
        d_model: int = V3_D_MODEL,
        num_layers: int = V3_NUM_LAYERS,
        num_heads: int = V3_NUM_HEADS,
        ffn_dim: int = V3_FFN_DIM,
        sq_feat_dim: int = V3_SQ_FEAT_DIM,
        global_dim: int = V3_GLOBAL_DIM,
        elo_dim: int = V3_ELO_BRACKETS,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim
        self.sq_feat_dim = sq_feat_dim
        self.global_dim = global_dim
        self.elo_dim = elo_dim

        # Input projection + absolute square embedding
        self.sq_embed = nn.Linear(sq_feat_dim, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)

        # Conditioning encoder: Elo RBF (10) + Global Context (32) -> d_model
        self.cond_fc1 = nn.Linear(global_dim + elo_dim, d_model)
        self.cond_fc2 = nn.Linear(d_model, d_model)

        self.blocks = nn.ModuleList(
            [AdaLNTransformerBlock(d_model, num_heads, ffn_dim, d_model, dropout=dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # Spatial Attention Policy Head (64x64 From->To logits + relative geometry bias)
        self.pol_from = nn.Linear(d_model, d_model)
        self.pol_to = nn.Linear(d_model, d_model)
        self.pol_from_bias = nn.Linear(d_model, 1)
        self.pol_to_bias = nn.Linear(d_model, 1)
        self.pol_rel_bias = nn.Parameter(torch.zeros(225))
        self.register_buffer("rel_idx", build_rel_pos_index(), persistent=False)

        # Promotion head (Q, R, B, N preference from destination tokens)
        self.promo_head = nn.Linear(d_model, 4)

        # WDL Value head (pooled board + conditioning)
        self.val_fc1 = nn.Linear(d_model * 2, 128)
        self.val_fc2 = nn.Linear(128, 3)

        # Auxiliary human think-time / uncertainty head (log1p seconds)
        self.time_fc1 = nn.Linear(d_model * 2, 64)
        self.time_fc2 = nn.Linear(64, 1)

    def forward(
        self,
        sq_feats: torch.Tensor,      # (B, 64, 48)
        glob_feats: torch.Tensor,    # (B, 32)
        elo_rbf: torch.Tensor,       # (B, 10)
        legal_mask: torch.Tensor | None = None,  # (B, 4096) bool
    ):
        cond_in = torch.cat([glob_feats, elo_rbf], dim=-1)
        cond = F.gelu(self.cond_fc2(F.gelu(self.cond_fc1(cond_in))))

        x = self.sq_embed(sq_feats) + self.pos_embed
        for blk in self.blocks:
            x = blk(x, cond)
        x = self.final_norm(x)  # (B, 64, D)

        # 64x64 bilinear spatial policy logits (computed in FP32 so -1e9 mask cannot overflow FP16)
        q = self.pol_from(x).float()  # (B, 64, D)
        k = self.pol_to(x).float()    # (B, 64, D)
        pair_logits = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_model)
        fb = self.pol_from_bias(x).float()                  # (B, 64, 1)
        tb = self.pol_to_bias(x).float().transpose(-2, -1)  # (B, 1, 64)
        rb = self.pol_rel_bias.float()[self.rel_idx].unsqueeze(0)  # (1, 64, 64)
        policy_logits = (pair_logits + fb + tb + rb).view(x.size(0), 4096)

        if legal_mask is not None:
            policy_logits = policy_logits.masked_fill(~legal_mask, -1e9)

        promo_logits = self.promo_head(x.mean(dim=1))  # (B, 4)

        pooled = torch.cat([x.mean(dim=1), cond], dim=-1)
        wdl_logits = self.val_fc2(F.gelu(self.val_fc1(pooled)))
        log_time_pred = self.time_fc2(F.gelu(self.time_fc1(pooled))).squeeze(-1)

        return {
            "policy_logits": policy_logits,
            "promo_logits": promo_logits,
            "wdl_logits": wdl_logits,
            "log_time_pred": log_time_pred,
        }

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
