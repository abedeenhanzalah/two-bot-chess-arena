"""Board state helpers and strict move validation for the Two-Bot Chess Arena."""

import chess


def get_legal_ucis(board: chess.Board) -> list[str]:
    """Return all legal moves in the current position as UCI strings."""
    return [move.uci() for move in board.legal_moves]


def apply_move(board: chess.Board, raw_move: str) -> tuple[bool, str]:
    """
    Safely parse and validate a UCI move before applying it to `board`.

    Returns:
        (True, "ok") if applied, or (False, reason) if invalid/illegal.
    """
    cleaned = raw_move.strip().lower()
    try:
        move = chess.Move.from_uci(cleaned)
    except ValueError:
        return False, f"invalid_uci: {raw_move!r}"

    if move not in board.legal_moves:
        return False, f"illegal_move: {cleaned!r}"

    board.push(move)
    return True, "ok"


def get_state_summary(board: chess.Board) -> dict:
    """Return the board FEN, recent UCI move history, and legal UCI moves."""
    return {
        "fen": board.fen(),
        "turn": "white" if board.turn == chess.WHITE else "black",
        "move_history_uci": [m.uci() for m in board.move_stack],
        "legal_moves_uci": get_legal_ucis(board),
        "is_repetition_risk": board.can_claim_threefold_repetition(),
    }


if __name__ == "__main__":
    b = chess.Board()
    print("Initial FEN:", b.fen())
    print("Legal moves count:", len(get_legal_ucis(b)))
    print("Try 'e2e4':", apply_move(b, "e2e4"))
    print("Try 'e2e9' (bad syntax):", apply_move(b, "e2e9"))
    print("Try 'e7e4' (illegal):", apply_move(b, "e7e4"))
    print("FEN after 1. e4:", b.fen())
