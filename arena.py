"""
Color-swapped head-to-head Arena & Blunder Analysis for the Two-Bot Chess Arena.

Features:
- Paired color-swapped matches from diverse openings (eliminates White first-move bias)
- Per-move logging: is_legal_first_try, win_prob_loss, ply, latency_ms
- Phase-sliced blunder report (Opening 1-16, Middlegame 17-40, Endgame 41+)
"""

from dataclasses import dataclass, field
from pathlib import Path
import statistics
from typing import Callable, Protocol

import chess

from decision_bot import DecisionChessBot, material_baseline_scorer
from train_decision_bot import CalibratedMLP

OPENING_FENS = [
    chess.STARTING_FEN,
    # Sicilian Defense (1. e4 c5)
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2",
    # Queen's Gambit (1. d4 d5 2. c4)
    "rnbqkbnr/ppp1pppp/8/3p4/2PP4/8/PP2PPPP/RNBQKBNR b KQkq c3 0 2",
    # Italian Game (1. e4 e5 2. Nf3 Nc6 3. Bc4)
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
]


class ArenaBot(Protocol):
    name: str

    def choose_move(self, board: chess.Board): ...


@dataclass
class BotStats:
    name: str
    wins: int = 0
    draws: int = 0
    losses: int = 0
    illegal_forfeits: int = 0
    total_moves: int = 0
    legal_first_try_moves: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    win_prob_losses: list[float] = field(default_factory=list)
    phase_losses: dict[str, list[float]] = field(
        default_factory=lambda: {"opening": [], "middlegame": [], "endgame": []}
    )

    def score_pct(self) -> float:
        games = self.wins + self.draws + self.losses
        return 0.0 if games == 0 else 100.0 * (self.wins + 0.5 * self.draws) / games


def _phase_for_ply(ply: int) -> str:
    if ply <= 16:
        return "opening"
    if ply <= 40:
        return "middlegame"
    return "endgame"


def _extract_move_fields(res) -> tuple[str, bool, float]:
    """Normalize DecisionMoveResult and BotMoveResult into (uci, is_legal, latency_ms)."""
    uci = getattr(res, "chosen_uci", None)
    if uci is None:
        uci = getattr(res, "parsed_uci", "")
    return uci, bool(res.is_legal_first_try), float(res.latency_ms)


def play_single_game(
    white_bot: ArenaBot,
    black_bot: ArenaBot,
    white_stats: BotStats,
    black_stats: BotStats,
    start_fen: str,
    eval_white_win_fn: Callable[[chess.Board], float],
    max_plies: int = 120,
) -> str:
    """Play one game from `start_fen`, logging per-move legality, latency, and win_prob_loss."""
    board = chess.Board(start_fen)

    for ply in range(1, max_plies + 1):
        if board.is_game_over():
            break

        mover_is_white = board.turn == chess.WHITE
        bot = white_bot if mover_is_white else black_bot
        stats = white_stats if mover_is_white else black_stats
        opp_stats = black_stats if mover_is_white else white_stats

        # Estimate best available win prob before the move (via eval_white_win_fn over legal moves)
        best_p_mover = 0.0
        for mv in board.legal_moves:
            board.push(mv)
            p_w = eval_white_win_fn(board)
            board.pop()
            p_m = p_w if mover_is_white else (1.0 - p_w)
            if p_m > best_p_mover:
                best_p_mover = p_m

        res = bot.choose_move(board)
        uci, is_legal, latency_ms = _extract_move_fields(res)
        stats.total_moves += 1
        stats.latencies_ms.append(latency_ms)

        if not is_legal:
            stats.illegal_forfeits += 1
            stats.losses += 1
            opp_stats.wins += 1
            return f"forfeit_illegal:{bot.name}"

        stats.legal_first_try_moves += 1
        board.push_uci(uci)

        p_after_w = eval_white_win_fn(board)
        p_after_mover = p_after_w if mover_is_white else (1.0 - p_after_w)
        loss = max(0.0, best_p_mover - p_after_mover)
        stats.win_prob_losses.append(loss)
        stats.phase_losses[_phase_for_ply(ply)].append(loss)

    outcome = board.outcome()
    if outcome is None or outcome.winner is None:
        white_stats.draws += 1
        black_stats.draws += 1
        return "draw"
    if outcome.winner == chess.WHITE:
        white_stats.wins += 1
        black_stats.losses += 1
        return f"win:{white_bot.name}"
    black_stats.wins += 1
    white_stats.losses += 1
    return f"win:{black_bot.name}"


def run_paired_arena(
    bot_a: ArenaBot,
    bot_b: ArenaBot,
    openings: list[str] = OPENING_FENS,
    eval_white_win_fn: Callable[[chess.Board], float] = material_baseline_scorer,
    max_plies: int = 100,
) -> tuple[BotStats, BotStats]:
    """Run color-swapped paired games so neither bot gets a first-move color advantage."""
    stats_a = BotStats(name=bot_a.name)
    stats_b = BotStats(name=bot_b.name)

    for fen in openings:
        # Game 1: bot_a = White, bot_b = Black
        play_single_game(bot_a, bot_b, stats_a, stats_b, fen, eval_white_win_fn, max_plies=max_plies)
        # Game 2: bot_b = White, bot_a = Black (color swap!)
        play_single_game(bot_b, bot_a, stats_b, stats_a, fen, eval_white_win_fn, max_plies=max_plies)

    return stats_a, stats_b


def print_report(stats_a: BotStats, stats_b: BotStats, blunder_threshold: float = 0.20) -> None:
    print("\n=== Color-Swapped Arena & Blunder Analysis ===")
    for s in (stats_a, stats_b):
        legality = 100.0 * s.legal_first_try_moves / max(1, s.total_moves)
        avg_lat = statistics.mean(s.latencies_ms) if s.latencies_ms else 0.0
        avg_wpl = statistics.mean(s.win_prob_losses) if s.win_prob_losses else 0.0
        blunders = sum(1 for x in s.win_prob_losses if x > blunder_threshold)
        blunder_pct = 100.0 * blunders / max(1, len(s.win_prob_losses))

        print(f"\nBot: {s.name}")
        print(f"  Record (W-D-L): {s.wins}-{s.draws}-{s.losses} ({s.score_pct():.1f}%) | Illegal forfeits: {s.illegal_forfeits}")
        print(f"  First-try legality: {legality:.1f}% | Mean latency: {avg_lat:.2f} ms/move")
        print(f"  Mean win_prob_loss: {avg_wpl:.4f} | Blunders (>{blunder_threshold:.2f}): {blunder_pct:.1f}%")
        for phase in ("opening", "middlegame", "endgame"):
            vals = s.phase_losses[phase]
            if vals:
                p_blund = 100.0 * sum(1 for x in vals if x > blunder_threshold) / len(vals)
                print(f"    {phase:<11}: {len(vals):>3} moves | mean_loss={statistics.mean(vals):.4f} | blunder_rate={p_blund:.1f}%")
            else:
                print(f"    {phase:<11}:   0 moves")


if __name__ == "__main__":
    weights = Path(__file__).parent / "decision_bot_weights.npz"
    if weights.exists():
        mlp = CalibratedMLP.load(weights)
        bot_trained = DecisionChessBot("Bot2-TrainedMLP", mlp.score_board)
    else:
        bot_trained = DecisionChessBot("Bot2-MaterialFallback", material_baseline_scorer)

    bot_baseline = DecisionChessBot("Baseline-Material", material_baseline_scorer)
    sa, sb = run_paired_arena(bot_trained, bot_baseline, max_plies=80)
    print_report(sa, sb)
