"""
Synthetic chess data generation and calibrated Brier-loss training for Bot 2.

Implements:
- Noisy game generation (includes blunders to avoid Stockfish-vs-Stockfish distribution shift)
- Whole-game train/val split (prevents move-N-in-train / move-(N+1)-in-val leakage)
- 2-layer neural network with sigmoid output trained directly on Brier loss (p - y)^2
- Early stopping on held-out validation Brier loss
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import random
from typing import Callable

import chess
import numpy as np

from decision_bot import (
    board_to_features,
    expected_calibration_error,
    material_baseline_scorer,
)
from eval_harness import StockfishGrader, find_stockfish_path


@dataclass
class GameRecord:
    game_id: int
    features: list[list[float]]
    targets: list[float]


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def generate_synthetic_games(
    num_games: int,
    label_fn: Callable[[chess.Board], float],
    max_plies: int = 40,
    random_move_prob: float = 0.35,
    seed: int = 42,
) -> list[GameRecord]:
    """
    Generate synthetic chess games with noisy moves so the dataset contains
    both balanced positions and tactical blunders, labeled by `label_fn`.
    """
    rng = random.Random(seed)
    games: list[GameRecord] = []

    for game_id in range(num_games):
        board = chess.Board()
        feats: list[list[float]] = []
        targets: list[float] = []

        for _ in range(max_plies):
            if board.is_game_over():
                break
            legal = list(board.legal_moves)
            if not legal:
                break

            # Mix random moves with greedy teacher moves to cover blundered states
            if rng.random() < random_move_prob:
                chosen = rng.choice(legal)
            else:
                mover_is_white = board.turn == chess.WHITE
                best_score = -1.0
                chosen = legal[0]
                for mv in rng.sample(legal, min(len(legal), 8)):
                    board.push(mv)
                    p_w = label_fn(board)
                    board.pop()
                    score = p_w if mover_is_white else (1.0 - p_w)
                    if score > best_score:
                        best_score = score
                        chosen = mv

            board.push(chosen)
            feats.append(board_to_features(board))
            targets.append(float(label_fn(board)))

        if feats:
            games.append(GameRecord(game_id=game_id, features=feats, targets=targets))
    return games


def split_games_train_val(
    games: list[GameRecord],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split strictly by whole game_id so no game leaks across train and validation."""
    rng = random.Random(seed)
    shuffled = list(games)
    rng.shuffle(shuffled)

    val_count = max(1, int(len(shuffled) * val_fraction))
    val_games = shuffled[:val_count]
    train_games = shuffled[val_count:]

    def stack(records: list[GameRecord]) -> tuple[np.ndarray, np.ndarray]:
        xs = [f for g in records for f in g.features]
        ys = [y for g in records for y in g.targets]
        return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)

    x_train, y_train = stack(train_games)
    x_val, y_val = stack(val_games)
    return x_train, y_train, x_val, y_val


class CalibratedMLP:
    """Small 2-layer neural network (773 -> hidden -> 1 + sigmoid) trained on Brier loss."""

    def __init__(self, input_dim: int = 773, hidden_dim: int = 64, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.w1 = (rng.standard_normal((input_dim, hidden_dim)) * np.sqrt(2.0 / input_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.w2 = (rng.standard_normal((hidden_dim, 1)) * np.sqrt(1.0 / hidden_dim)).astype(np.float32)
        self.b2 = np.zeros(1, dtype=np.float32)

    def predict(self, x: np.ndarray) -> np.ndarray:
        h = np.maximum(0.0, x @ self.w1 + self.b1)
        z = (h @ self.w2 + self.b2).squeeze(-1)
        return sigmoid(z)

    def score_board(self, board: chess.Board) -> float:
        x = np.asarray([board_to_features(board)], dtype=np.float32)
        return float(self.predict(x)[0])

    def train_step(self, x: np.ndarray, y: np.ndarray, lr: float = 0.05) -> float:
        n = x.shape[0]
        h_pre = x @ self.w1 + self.b1
        h = np.maximum(0.0, h_pre)
        z = (h @ self.w2 + self.b2).squeeze(-1)
        p = sigmoid(z)

        # Brier loss = mean((p - y)^2)
        loss = float(np.mean((p - y) ** 2))

        # Backprop through Brier loss + sigmoid
        d_loss_dp = (2.0 / n) * (p - y)
        d_loss_dz = (d_loss_dp * p * (1.0 - p))[:, None]

        dw2 = h.T @ d_loss_dz
        db2 = np.sum(d_loss_dz, axis=0)

        d_h = d_loss_dz @ self.w2.T
        d_h_pre = d_h * (h_pre > 0.0)

        dw1 = x.T @ d_h_pre
        db1 = np.sum(d_h_pre, axis=0)

        self.w2 -= lr * dw2
        self.b2 -= lr * db2
        self.w1 -= lr * dw1
        self.b1 -= lr * db1
        return loss

    def state_dict(self) -> dict[str, np.ndarray]:
        return {
            "w1": self.w1.copy(),
            "b1": self.b1.copy(),
            "w2": self.w2.copy(),
            "b2": self.b2.copy(),
        }

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        self.w1 = state["w1"].copy()
        self.b1 = state["b1"].copy()
        self.w2 = state["w2"].copy()
        self.b2 = state["b2"].copy()

    def save(self, path: str | Path) -> None:
        np.savez(path, **self.state_dict())

    @classmethod
    def load(cls, path: str | Path) -> "CalibratedMLP":
        data = np.load(path)
        model = cls(input_dim=data["w1"].shape[0], hidden_dim=data["w1"].shape[1])
        model.load_state_dict({k: data[k] for k in ("w1", "b1", "w2", "b2")})
        return model


def train_with_early_stopping(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 0.08,
    patience: int = 5,
    seed: int = 42,
) -> tuple[CalibratedMLP, int, float]:
    """Train CalibratedMLP with early stopping on validation Brier loss."""
    model = CalibratedMLP(input_dim=x_train.shape[1], hidden_dim=64, seed=seed)
    rng = np.random.default_rng(seed)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = model.state_dict()
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        perm = rng.permutation(x_train.shape[0])
        for start in range(0, x_train.shape[0], batch_size):
            idx = perm[start : start + batch_size]
            model.train_step(x_train[idx], y_train[idx], lr=lr)

        train_preds = model.predict(x_train)
        val_preds = model.predict(x_val)
        train_brier = float(np.mean((train_preds - y_train) ** 2))
        val_brier = float(np.mean((val_preds - y_val) ** 2))

        if val_brier < best_val_loss - 1e-5:
            best_val_loss = val_brier
            best_epoch = epoch
            best_state = model.state_dict()
            stale_epochs = 0
        else:
            stale_epochs += 1

        if epoch == 1 or epoch % 5 == 0 or stale_epochs >= patience:
            val_ece = expected_calibration_error(val_preds.tolist(), y_val.tolist())
            print(
                f"Epoch {epoch:02d} | train_brier={train_brier:.4f} "
                f"| val_brier={val_brier:.4f} | val_ece={val_ece:.4f}"
            )

        if stale_epochs >= patience:
            print(f"Early stopping at epoch {epoch} (best epoch: {best_epoch}, val_brier={best_val_loss:.4f})")
            break

    model.load_state_dict(best_state)
    return model, best_epoch, best_val_loss


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate synthetic chess games and train Bot 2 on Brier loss.")
    ap.add_argument("--teacher", choices=("stockfish", "material"), default="stockfish")
    ap.add_argument("--games", type=int, default=25, help="number of noisy synthetic games")
    ap.add_argument("--max-plies", type=int, default=80, help="max plies per game (covers endgames)")
    ap.add_argument("--depth", type=int, default=6, help="Stockfish search depth for labeling")
    ap.add_argument("--epochs", type=int, default=30, help="max training epochs")
    args = ap.parse_args()

    sf_path = find_stockfish_path() if args.teacher == "stockfish" else None
    if args.teacher == "stockfish" and sf_path:
        print(f"Generating {args.games} noisy games (max_plies={args.max_plies}) labeled by Stockfish 19 (depth={args.depth})...")
        with StockfishGrader(sf_path, depth=args.depth) as sf:
            # Use material_baseline_scorer to roll out fast noisy moves, then label every board with Stockfish 19!
            games: list[GameRecord] = []
            rng = random.Random(42)
            for game_id in range(args.games):
                board = chess.Board()
                feats: list[list[float]] = []
                targets: list[float] = []
                for _ in range(args.max_plies):
                    if board.is_game_over():
                        break
                    legal = list(board.legal_moves)
                    if not legal:
                        break
                    if rng.random() < 0.35:
                        chosen = rng.choice(legal)
                    else:
                        mover_is_white = board.turn == chess.WHITE
                        best_score = -1.0
                        chosen = legal[0]
                        for mv in rng.sample(legal, min(len(legal), 8)):
                            board.push(mv)
                            p_w = material_baseline_scorer(board)
                            board.pop()
                            score = p_w if mover_is_white else (1.0 - p_w)
                            if score > best_score:
                                best_score = score
                                chosen = mv
                    board.push(chosen)
                    feats.append(board_to_features(board))
                    targets.append(sf.score_white_win(board))
                if feats:
                    games.append(GameRecord(game_id=game_id, features=feats, targets=targets))
                if (game_id + 1) % 5 == 0:
                    print(f"  Labeled {game_id + 1}/{args.games} games with Stockfish...")
    else:
        print(f"Generating {args.games} noisy synthetic games (material baseline teacher)...")
        games = generate_synthetic_games(
            num_games=args.games,
            label_fn=material_baseline_scorer,
            max_plies=args.max_plies,
        )

    x_tr, y_tr, x_va, y_va = split_games_train_val(games, val_fraction=0.2)
    print(f"Train positions: {len(x_tr)} | Val positions: {len(x_va)} (split by whole games)")

    model, best_ep, best_loss = train_with_early_stopping(x_tr, y_tr, x_va, y_va, epochs=args.epochs)
    weights_path = Path(__file__).parent / "decision_bot_weights.npz"
    model.save(weights_path)
    print(f"Saved best checkpoint (epoch {best_ep}, val_brier={best_loss:.4f}) to {weights_path.name}")
