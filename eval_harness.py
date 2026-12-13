"""Stockfish-based move verifier and win-probability eval harness."""

import math
import os
from dataclasses import dataclass
from pathlib import Path
import shutil
from typing import Optional

import chess
import chess.engine

from board_env import apply_move

# Lichess win-probability scaling constant for centipawns
LICHESS_CP_COEFF = 0.00368208


def cp_to_win_prob(cp: float) -> float:
    """Convert centipawns (from mover's POV) into win probability in [0, 1]."""
    clamped = max(-10000.0, min(10000.0, float(cp)))
    return 1.0 / (1.0 + math.exp(-LICHESS_CP_COEFF * clamped))


def score_to_mover_win_prob(score: chess.engine.PovScore, mover: chess.Color) -> float:
    """Convert a python-chess PovScore into win probability from `mover`'s POV."""
    pov = score.pov(mover)
    if pov.is_mate():
        mate_in = pov.mate()
        assert mate_in is not None
        return 1.0 if mate_in > 0 else 0.0
    cp = pov.score()
    assert cp is not None
    return cp_to_win_prob(cp)


@dataclass
class MoveEval:
    move_uci: str
    legal: bool
    reason: str
    win_prob_before: Optional[float] = None
    win_prob_after: Optional[float] = None
    win_prob_loss: Optional[float] = None


def find_stockfish_path() -> Optional[str]:
    """Locate a Stockfish executable from env, PATH, or WinGet Packages."""
    env_path = os.environ.get("STOCKFISH_PATH")
    if env_path and Path(env_path).is_file():
        return env_path

    which_path = shutil.which("stockfish")
    if which_path:
        return which_path

    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        winget_pkgs = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if winget_pkgs.is_dir():
            for exe in winget_pkgs.glob("Stockfish*/*/*.exe"):
                return str(exe)
            for exe in winget_pkgs.glob("Stockfish*/*.exe"):
                return str(exe)
    return None


class StockfishGrader:
    """Grades candidate moves and board positions using Stockfish win probabilities."""

    def __init__(
        self,
        engine_path: Optional[str] = None,
        depth: int = 10,
        time_limit: Optional[float] = None,
    ):
        resolved = engine_path or find_stockfish_path()
        if not resolved:
            raise FileNotFoundError(
                "Stockfish executable not found. Install it (e.g. `winget install Stockfish.Stockfish`) "
                "or set STOCKFISH_PATH."
            )
        self.engine_path = resolved
        self.engine = chess.engine.SimpleEngine.popen_uci(resolved)
        self.limit = (
            chess.engine.Limit(time=time_limit)
            if time_limit is not None
            else chess.engine.Limit(depth=depth)
        )

    def __enter__(self) -> "StockfishGrader":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def close(self) -> None:
        self.engine.quit()

    def score_white_win(self, board: chess.Board) -> float:
        """Return Stockfish's estimated probability in [0, 1] that White wins from `board`."""
        if board.is_checkmate():
            return 0.0 if board.turn == chess.WHITE else 1.0
        if board.is_stalemate() or board.is_insufficient_material():
            return 0.5
        info = self.engine.analyse(board, self.limit)
        return score_to_mover_win_prob(info["score"], chess.WHITE)

    def grade_move(self, fen: str, raw_move: str) -> MoveEval:
        board = chess.Board(fen)
        mover = board.turn

        info_before = self.engine.analyse(board, self.limit)
        wp_before = score_to_mover_win_prob(info_before["score"], mover)

        ok, reason = apply_move(board, raw_move)
        if not ok:
            return MoveEval(
                move_uci=raw_move,
                legal=False,
                reason=reason,
                win_prob_before=wp_before,
                win_prob_after=0.0,
                win_prob_loss=wp_before,  # illegal move forfeits the position
            )

        info_after = self.engine.analyse(board, self.limit)
        wp_after = score_to_mover_win_prob(info_after["score"], mover)
        loss = max(0.0, wp_before - wp_after)
        return MoveEval(
            move_uci=raw_move.strip().lower(),
            legal=True,
            reason="ok",
            win_prob_before=wp_before,
            win_prob_after=wp_after,
            win_prob_loss=loss,
        )


if __name__ == "__main__":
    # Verify our Position A vs Position B math and Black POV flip!
    loss_a = cp_to_win_prob(500) - cp_to_win_prob(350)
    loss_b = cp_to_win_prob(0) - cp_to_win_prob(-150)
    print(f"Position A (+500 -> +350) win-prob loss: {loss_a:.3f}")
    print(f"Position B (   0 -> -150) win-prob loss: {loss_b:.3f}")

    # Verify Black POV: White goes from +100 to +300 -> Black's win prob drops!
    s_before = chess.engine.PovScore(chess.engine.Cp(100), chess.WHITE)
    s_after = chess.engine.PovScore(chess.engine.Cp(300), chess.WHITE)
    black_before = score_to_mover_win_prob(s_before, chess.BLACK)
    black_after = score_to_mover_win_prob(s_after, chess.BLACK)
    print(f"Black blunder (+100 -> +300 white POV): loss = {black_before - black_after:.3f}")

    sf_path = find_stockfish_path()
    if sf_path:
        print(f"\nFound Stockfish: {sf_path}")
        with StockfishGrader(sf_path, depth=10) as sf:
            start_fen = chess.STARTING_FEN
            print("Grade 1. e2e4:", sf.grade_move(start_fen, "e2e4"))
            print("Grade 1. f2f3 (weak):", sf.grade_move(start_fen, "f2f3"))
            print("Grade 1. e1e8 (illegal):", sf.grade_move(start_fen, "e1e8"))
    else:
        print("\nStockfish not found on this machine.")
