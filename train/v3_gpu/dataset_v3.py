"""
ViatoNet V3 Dataset & Feature Encoder (Chess.com + Lichess TSV -> 64x48 spatial tensor + 32 global ctx)
Strictly 0% Stockfish. Encodes side-to-move canonical perspective (rank 0 = mover back rank).
"""

import math
import os
import random
import chess
import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset

from model_v3 import ELO_CENTERS_V3, V3_GLOBAL_DIM, V3_SQ_FEAT_DIM

PIECE_VALUES = {
    chess.PAWN: 100.0,
    chess.KNIGHT: 320.0,
    chess.BISHOP: 330.0,
    chess.ROOK: 500.0,
    chess.QUEEN: 900.0,
    chess.KING: 0.0,
}
PROMO_IDX = {chess.QUEEN: 0, chess.ROOK: 1, chess.BISHOP: 2, chess.KNIGHT: 3}


def rel_sq(sq: int, us: chess.Color) -> int:
    return sq if us == chess.WHITE else (sq ^ 56)


def elo_rbf_np(elo: float, sigma: float = 220.0) -> np.ndarray:
    e = min(3200.0, max(900.0, float(elo)))
    centers = np.asarray(ELO_CENTERS_V3, dtype=np.float32)
    w = np.exp(-((e - centers) ** 2) / (2.0 * sigma * sigma))
    s = float(w.sum())
    return (w / s).astype(np.float32) if s > 1e-6 else np.full(10, 0.1, dtype=np.float32)


def encode_position(
    board: chess.Board,
    prev_board: chess.Board | None,
    last_move: chess.Move | None,
    mover_elo: float,
    tc_class: int,
    platform: int,
    clk_sec: float,
):
    """
    Encode board into:
      sq_feats:   (64, 48) float32
      glob_feats: (32,) float32
      elo_rbf:    (10,) float32
      legal_mask: (4096,) bool
    """
    us = board.turn
    them = not us
    sq_feats = np.zeros((64, V3_SQ_FEAT_DIM), dtype=np.float32)

    our_pawns = board.pieces(chess.PAWN, us)
    their_pawns = board.pieces(chess.PAWN, them)

    # Precompute attack bitboards for speed
    our_pawn_atk = 0
    for s in our_pawns:
        our_pawn_atk |= int(board.attacks(s))
    their_pawn_atk = 0
    for s in their_pawns:
        their_pawn_atk |= int(board.attacks(s))

    our_atk = 0
    their_atk = 0
    for s in chess.SQUARES:
        p = board.piece_at(s)
        if not p:
            continue
        atk = int(board.attacks(s))
        if p.color == us:
            our_atk |= atk
        else:
            their_atk |= atk

    our_king_sq = board.king(us)
    their_king_sq = board.king(them)

    # Fill 64x48 spatial tensor
    # 0..5: our piece (P,N,B,R,Q,K) | 6..11: enemy piece
    # 12..17: prev board our piece | 18..23: prev board enemy piece (temporal history t-1)
    # 24: our_atk | 25: their_atk | 26: our_pawn_atk | 27: their_pawn_atk
    # 28: our_defended_and_attacked | 29: hanging (ours or theirs)
    # 30: last_from | 31: last_to | 32: is_pinned | 33: ep_target
    # 34: passed_pawn | 35: isolated_pawn | 36: doubled_pawn | 37: king_ring_us
    # 38: king_ring_them | 39: center4 | 40: center16 | 41: back_rank_unmoved_minor
    # 42: rank_norm | 43: file_norm | 44: corner_castle_us | 45: corner_castle_them
    # 46: last_move_attacks_sq | 47: bias_one
    last_atk = int(board.attacks(last_move.to_square)) if last_move is not None else 0
    our_king_ring = int(chess.BB_KING_ATTACKS[our_king_sq]) if our_king_sq is not None else 0
    their_king_ring = int(chess.BB_KING_ATTACKS[their_king_sq]) if their_king_sq is not None else 0

    for sq in range(64):
        rsq = rel_sq(sq, us)
        r, f = divmod(rsq, 8)
        bit = 1 << sq

        p = board.piece_at(sq)
        if p is not None:
            idx = (p.piece_type - 1) + (0 if p.color == us else 6)
            sq_feats[rsq, idx] = 1.0
            if (p.color == us and (their_atk & bit) and not (our_atk & bit) and p.piece_type != chess.KING):
                sq_feats[rsq, 29] = 1.0
            elif (p.color == them and (our_atk & bit) and not (their_atk & bit) and p.piece_type != chess.KING):
                sq_feats[rsq, 29] = -1.0
            if (their_atk & bit) and (our_atk & bit):
                sq_feats[rsq, 28] = 1.0
            if p.color == us and board.is_pinned(us, sq):
                sq_feats[rsq, 32] = 1.0
            if p.piece_type == chess.PAWN:
                opp_bb = their_pawns if p.color == us else our_pawns
                own_bb = our_pawns if p.color == us else their_pawns
                file_mask = chess.BB_FILES[chess.square_file(sq)]
                if bin(int(own_bb) & int(file_mask)).count("1") >= 2:
                    sq_feats[rsq, 36] = 1.0
                adj = 0
                sf = chess.square_file(sq)
                if sf > 0:
                    adj |= int(chess.BB_FILES[sf - 1])
                if sf < 7:
                    adj |= int(chess.BB_FILES[sf + 1])
                if (int(own_bb) & adj) == 0:
                    sq_feats[rsq, 35] = 1.0
                front = (int(file_mask) | adj)
                sr = chess.square_rank(sq)
                passed = True
                for osq in opp_bb:
                    if (front & (1 << osq)):
                        orr = chess.square_rank(osq)
                        if (p.color == chess.WHITE and orr > sr) or (p.color == chess.BLACK and orr < sr):
                            passed = False
                            break
                if passed:
                    sq_feats[rsq, 34] = 1.0 if p.color == us else -1.0
            if p.color == us and p.piece_type in (chess.KNIGHT, chess.BISHOP) and r == 0:
                sq_feats[rsq, 41] = 1.0

        if prev_board is not None:
            pp = prev_board.piece_at(sq)
            if pp is not None:
                pidx = 12 + (pp.piece_type - 1) + (0 if pp.color == us else 6)
                sq_feats[rsq, pidx] = 1.0

        if our_atk & bit:
            sq_feats[rsq, 24] = 1.0
        if their_atk & bit:
            sq_feats[rsq, 25] = 1.0
        if our_pawn_atk & bit:
            sq_feats[rsq, 26] = 1.0
        if their_pawn_atk & bit:
            sq_feats[rsq, 27] = 1.0
        if last_move is not None:
            if sq == last_move.from_square:
                sq_feats[rsq, 30] = 1.0
            if sq == last_move.to_square:
                sq_feats[rsq, 31] = 1.0
            if last_atk & bit:
                sq_feats[rsq, 46] = 1.0
        if board.ep_square == sq:
            sq_feats[rsq, 33] = 1.0
        if our_king_ring & bit:
            sq_feats[rsq, 37] = 1.0
        if their_king_ring & bit:
            sq_feats[rsq, 38] = 1.0
        if 3 <= r <= 4 and 3 <= f <= 4:
            sq_feats[rsq, 39] = 1.0
        if 2 <= r <= 5 and 2 <= f <= 5:
            sq_feats[rsq, 40] = 1.0
        sq_feats[rsq, 42] = r / 7.0
        sq_feats[rsq, 43] = f / 7.0
        if r == 0 and f in (0, 4, 7):
            sq_feats[rsq, 44] = 1.0
        if r == 7 and f in (0, 4, 7):
            sq_feats[rsq, 45] = 1.0
        sq_feats[rsq, 47] = 1.0

    # Global context (32)
    g = np.zeros(V3_GLOBAL_DIM, dtype=np.float32)
    g[0] = 1.0 if board.has_kingside_castling_rights(us) else 0.0
    g[1] = 1.0 if board.has_queenside_castling_rights(us) else 0.0
    g[2] = 1.0 if board.has_kingside_castling_rights(them) else 0.0
    g[3] = 1.0 if board.has_queenside_castling_rights(them) else 0.0
    g[4] = 1.0 if board.is_check() else 0.0

    npm = 0.0
    mat_cp = 0.0
    for pt, val in PIECE_VALUES.items():
        cu = len(board.pieces(pt, us))
        ct = len(board.pieces(pt, them))
        diff = cu - ct
        if pt == chess.PAWN:
            g[6] = diff * 0.25
        elif pt == chess.KNIGHT:
            g[7] = diff * 0.5
        elif pt == chess.BISHOP:
            g[8] = diff * 0.5
        elif pt == chess.ROOK:
            g[9] = diff * 0.5
        elif pt == chess.QUEEN:
            g[10] = float(diff)
        if pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
            npm += (cu + ct) * val
        mat_cp += diff * val
    g[5] = min(1.0, npm / 6200.0)
    g[11] = math.tanh(mat_cp / 500.0)
    g[12] = 1.0 if len(board.pieces(chess.BISHOP, us)) >= 2 else 0.0
    g[13] = 1.0 if len(board.pieces(chess.BISHOP, them)) >= 2 else 0.0
    g[14] = float((sq_feats[:, 34] > 0.5).sum()) * 0.25
    g[15] = float((sq_feats[:, 34] < -0.5).sum()) * 0.25
    g[16] = float(bin(our_king_ring & int(our_pawns)).count("1")) * 0.333
    g[17] = float(bin(their_king_ring & int(their_pawns)).count("1")) * 0.333
    g[18] = float(bin(our_king_ring & their_atk).count("1")) * 0.125
    g[19] = float(bin(their_king_ring & our_atk).count("1")) * 0.125
    g[20] = float(bin(our_atk & 0x0000001818000000).count("1")) * 0.25
    g[21] = float(bin(their_atk & 0x0000001818000000).count("1")) * 0.25
    g[22] = min(1.0, board.halfmove_clock * 0.02)
    g[23 + min(2, max(0, tc_class))] = 1.0      # 23=Bullet, 24=Blitz, 25=Rapid
    g[26 + min(2, max(0, platform))] = 1.0      # 26=Lichess, 27=Chess.com, 28=FIDE
    cs = max(0.0, float(clk_sec))
    g[29] = 1.0 if cs < 8.0 else 0.0            # Panic (<8s)
    g[30] = 1.0 if 8.0 <= cs <= 30.0 else 0.0   # Stress (8-30s)
    g[31] = min(1.0, math.log1p(cs) / 6.5)      # Smooth log clock

    legal_mask = np.zeros(4096, dtype=np.bool_)
    for m in board.legal_moves:
        rf = rel_sq(m.from_square, us)
        rt = rel_sq(m.to_square, us)
        legal_mask[rf * 64 + rt] = True

    return sq_feats, g, elo_rbf_np(mover_elo), legal_mask


class TsvChessIterableDataset(IterableDataset):
    """Streams TSV files generated by collect_chesscom.py / collect_v2_corpus.py into PyTorch tensors."""

    def __init__(self, tsv_specs: list[tuple[str, int]], sample_prob: float = 0.55, seed: int = 42, max_games: int = 0):
        """
        tsv_specs: list of (path, platform_id) where 0=lichess, 1=chesscom, 2=fide
        """
        super().__init__()
        self.tsv_specs = tsv_specs
        self.sample_prob = sample_prob
        self.seed = seed
        self.max_games = max_games

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        num_workers = worker_info.num_workers if worker_info is not None else 1
        rng = random.Random(self.seed + worker_id)
        line_idx = 0
        for path, platform in self.tsv_specs:
            if not os.path.exists(path):
                continue
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if self.max_games > 0 and line_idx >= self.max_games:
                        return
                    cur_idx = line_idx
                    line_idx += 1
                    if (cur_idx % num_workers) != worker_id:
                        continue
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 9:
                        continue
                    tc_cls = int(parts[1])
                    welo = float(parts[2])
                    belo = float(parts[3])
                    res = int(parts[4])
                    base_t = float(parts[5])
                    inc_t = float(parts[6])
                    san_moves = parts[7].split()
                    clks = [float(x) for x in parts[8].split(",")] if parts[8] else []

                    board = chess.Board()
                    prev_board = None
                    last_move = None

                    for ply, san in enumerate(san_moves):
                        try:
                            m = board.parse_san(san)
                        except ValueError:
                            break
                        if ply >= 2 and board.legal_moves.count() >= 2 and rng.random() <= self.sample_prob:
                            us = board.turn
                            mover_elo = welo if us == chess.WHITE else belo
                            clk_before = clks[ply - 2] if (ply >= 2 and ply - 2 < len(clks)) else base_t
                            clk_after = clks[ply] if ply < len(clks) else clk_before
                            dt = max(0.05, min(180.0, (clk_before - clk_after) + inc_t))

                            sq_f, glob_f, rbf, mask = encode_position(
                                board, prev_board, last_move, mover_elo, tc_cls, platform, clk_before
                            )
                            rf = rel_sq(m.from_square, us)
                            rt = rel_sq(m.to_square, us)
                            target_idx = rf * 64 + rt
                            promo_t = PROMO_IDX.get(m.promotion, -1)

                            if res == 1:
                                wdl = 1
                            elif (res == 2 and us == chess.WHITE) or (res == 0 and us == chess.BLACK):
                                wdl = 0
                            else:
                                wdl = 2

                            yield (
                                torch.from_numpy(sq_f),
                                torch.from_numpy(glob_f),
                                torch.from_numpy(rbf),
                                torch.from_numpy(mask),
                                torch.tensor(target_idx, dtype=torch.long),
                                torch.tensor(promo_t, dtype=torch.long),
                                torch.tensor(wdl, dtype=torch.long),
                                torch.tensor(math.log1p(dt), dtype=torch.float32),
                            )

                        prev_board = board.copy(stack=False)
                        last_move = m
                        board.push(m)
