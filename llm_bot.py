"""Bot 1: LLM-based chess player with PGN+FEN prompting, first-try legality logging, and RL reward helper."""

from dataclasses import dataclass
import re
import time
from typing import Callable

import chess
import chess.pgn

from board_env import get_legal_ucis

UCI_PATTERN = re.compile(r"\b([a-h][1-8][a-h][1-8][qrbn]?)\b", re.IGNORECASE)


@dataclass
class BotMoveResult:
    raw_response: str
    parsed_uci: str
    is_legal_first_try: bool
    reason: str
    latency_ms: float


def board_to_pgn_moves(board: chess.Board) -> str:
    """Format the board's move stack as a standard PGN move list (e.g., '1. e4 e5 2. Nf3')."""
    if not board.move_stack:
        return "(opening position, no moves played yet)"
    game = chess.pgn.Game.from_board(board)
    exporter = chess.pgn.StringExporter(headers=False, variations=False, comments=False)
    return game.accept(exporter).strip()


def build_chess_prompt(board: chess.Board) -> str:
    """Build a prompt with PGN move history + FEN so a pretrained LLM gets full context."""
    side = "White" if board.turn == chess.WHITE else "Black"
    pgn = board_to_pgn_moves(board)
    return (
        "You are playing a game of chess.\n"
        f"Move history (PGN): {pgn}\n"
        f"Current FEN: {board.fen()}\n"
        f"Side to move: {side}\n"
        "Respond with ONLY your chosen move in UCI format (e.g., e2e4 or e7e8q)."
    )


def parse_uci_from_response(text: str) -> str:
    """Extract the first UCI-like token from an LLM's raw response."""
    match = UCI_PATTERN.search(text.strip())
    return match.group(1).lower() if match else text.strip().lower()


def compute_rl_reward(
    is_legal: bool,
    win_prob_loss: float | None,
    illegal_penalty: float = -1.5,
) -> float:
    """
    Compute the verifier-backed RL reward for a single move.

    - Legal moves get `-win_prob_loss` in [-1.0, 0.0] (0.0 = best move).
    - Illegal moves get `illegal_penalty` (default -1.5), strictly worse than
      even the worst legal blunder so the model cannot reward-hack by bailing out.
    """
    if not is_legal or win_prob_loss is None:
        return illegal_penalty
    return -max(0.0, win_prob_loss)


class LLMChessBot:
    """Wrapper around any text-generation function that logs first-try legality and latency."""

    def __init__(self, name: str, generate_fn: Callable[[str], str]):
        self.name = name
        self.generate_fn = generate_fn

    def choose_move(self, board: chess.Board) -> BotMoveResult:
        prompt = build_chess_prompt(board)
        t0 = time.perf_counter()
        raw = self.generate_fn(prompt)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        uci = parse_uci_from_response(raw)
        legal_ucis = set(get_legal_ucis(board))

        if uci in legal_ucis:
            return BotMoveResult(
                raw_response=raw,
                parsed_uci=uci,
                is_legal_first_try=True,
                reason="ok",
                latency_ms=latency_ms,
            )

        try:
            chess.Move.from_uci(uci)
            reason = f"illegal_move: {uci!r}"
        except ValueError:
            reason = f"invalid_uci: {uci!r}"

        return BotMoveResult(
            raw_response=raw,
            parsed_uci=uci,
            is_legal_first_try=False,
            reason=reason,
            latency_ms=latency_ms,
        )


if __name__ == "__main__":
    b = chess.Board()
    b.push_uci("e2e4")
    b.push_uci("e7e5")

    print("--- Sample Prompt ---")
    print(build_chess_prompt(b))
    print()

    good_bot = LLMChessBot("mock-good", lambda _prompt: "g1f3")
    bad_bot = LLMChessBot("mock-illegal", lambda _prompt: "e1e8")

    res_good = good_bot.choose_move(b)
    res_bad = bad_bot.choose_move(b)
    print("Good bot result:", res_good, "reward (loss=0.02):", compute_rl_reward(res_good.is_legal_first_try, 0.02))
    print("Bad bot result: ", res_bad, "reward:", compute_rl_reward(res_bad.is_legal_first_try, None))
