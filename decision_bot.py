"""Bot 2: Jev-style calibrated decision model for the Two-Bot Chess Arena."""

from dataclasses import dataclass
import math
import time
from typing import Callable, Sequence

import chess

from eval_harness import cp_to_win_prob

PIECE_TYPES = [
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING,
]
PIECE_VALUES_CP = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}


@dataclass
class DecisionMoveResult:
    chosen_uci: str
    mover_win_prob: float
    move_probs: dict[str, float]
    is_legal_first_try: bool
    latency_ms: float


def board_to_features(board: chess.Board) -> list[float]:
    """
    Encode a chess.Board as a fixed-length 773-dim feature vector:
    - 12 piece planes x 64 squares (768 floats, 0.0 or 1.0)
    - 1 side-to-move flag (1.0 if White to move, 0.0 if Black)
    - 4 castling-rights flags (WK, WQ, BK, BQ)
    """
    feats = [0.0] * (12 * 64 + 5)
    for color_idx, color in enumerate((chess.WHITE, chess.BLACK)):
        for pt_idx, piece_type in enumerate(PIECE_TYPES):
            plane_offset = (color_idx * 6 + pt_idx) * 64
            for sq in board.pieces(piece_type, color):
                feats[plane_offset + sq] = 1.0

    base = 12 * 64
    feats[base] = 1.0 if board.turn == chess.WHITE else 0.0
    feats[base + 1] = 1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0
    feats[base + 2] = 1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0
    feats[base + 3] = 1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0
    feats[base + 4] = 1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0
    return feats


def brier_loss(preds: Sequence[float], targets: Sequence[float]) -> float:
    """Proper scoring rule: mean squared error between predicted probabilities and outcomes."""
    if not preds:
        return 0.0
    return sum((p - y) ** 2 for p, y in zip(preds, targets)) / len(preds)


def expected_calibration_error(
    preds: Sequence[float],
    targets: Sequence[float],
    n_bins: int = 10,
) -> float:
    """Measure how closely predicted probabilities match empirical frequencies across bins."""
    n = len(preds)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        indices = [
            i
            for i, p in enumerate(preds)
            if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)
        ]
        if not indices:
            continue
        avg_pred = sum(preds[i] for i in indices) / len(indices)
        avg_target = sum(targets[i] for i in indices) / len(indices)
        ece += (len(indices) / n) * abs(avg_pred - avg_target)
    return ece


def material_baseline_scorer(board: chess.Board) -> float:
    """
    Simple starter scorer returning White's estimated win probability in [0, 1].
    Will be swapped for a trained PyTorch calibrated decision model in Subskill 5.
    """
    if board.is_checkmate():
        # Side to move is checkmated, so the *other* side won.
        return 0.0 if board.turn == chess.WHITE else 1.0
    if board.is_stalemate() or board.is_insufficient_material():
        return 0.5

    white_cp = 0
    for piece_type, value in PIECE_VALUES_CP.items():
        white_cp += value * len(board.pieces(piece_type, chess.WHITE))
        white_cp -= value * len(board.pieces(piece_type, chess.BLACK))
    return cp_to_win_prob(white_cp)


class DecisionChessBot:
    """
    System-One decision bot: scores every legal move's resulting board state
    with a calibrated White-win-probability model and picks the best legal move.
    Structurally guaranteed to have 0% illegal moves.
    """

    def __init__(self, name: str, score_white_win_fn: Callable[[chess.Board], float]):
        self.name = name
        self.score_white_win_fn = score_white_win_fn

    def choose_move(self, board: chess.Board) -> DecisionMoveResult:
        t0 = time.perf_counter()
        mover_is_white = board.turn == chess.WHITE
        move_probs: dict[str, float] = {}

        for move in board.legal_moves:
            board.push(move)
            p_white = self.score_white_win_fn(board)
            board.pop()
            p_mover = p_white if mover_is_white else (1.0 - p_white)
            move_probs[move.uci()] = p_mover

        best_uci = max(move_probs, key=lambda uci: move_probs[uci])
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return DecisionMoveResult(
            chosen_uci=best_uci,
            mover_win_prob=move_probs[best_uci],
            move_probs=move_probs,
            is_legal_first_try=True,
            latency_ms=latency_ms,
        )


if __name__ == "__main__":
    # Tactical check: Black to move, pawn on e6 can capture a hanging White Queen on d5!
    b = chess.Board("4k3/8/4p3/3Q4/8/8/8/4K3 b - - 0 1")
    bot = DecisionChessBot("material-baseline", material_baseline_scorer)
    res = bot.choose_move(b)
    print(f"Feature vector dim: {len(board_to_features(b))}")
    print(f"Black's chosen move: {res.chosen_uci} (win_prob={res.mover_win_prob:.3f}, latency={res.latency_ms:.2f}ms)")
    print(f"Brier check (honest 0.5 vs overconfident 0.9 on 50/50): "
          f"{brier_loss([0.5, 0.5], [1, 0]):.2f} vs {brier_loss([0.9, 0.9], [1, 0]):.2f}")
