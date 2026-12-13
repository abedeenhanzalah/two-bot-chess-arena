"""
Local RTX 5050 Arena for Bot 2 v9 FINAL BOSS (207.8M LC0 BT4 EMA + C++17 MCTS-Solver).

Modes:
  1. --mode bench  : Quick 3-move RTX 5050 speed calibration
  2. --mode elo    : Multi-opening Stockfish 19 gauntlet + Exact MLE Elo & 95% CI
  3. --mode llm    : Color-swapped matches vs Claude Opus 5.5 (High) & Gemini 4 Neon (High)
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import chess.syzygy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_harness import find_stockfish_path, score_to_mover_win_prob

HERE = Path(__file__).resolve().parent
NUM_IN_FEATS = 18

if os.name == "nt" and os.path.isdir(r"C:\mingw64\bin"):
    os.add_dll_directory(r"C:\mingw64\bin")


# ============================ MODEL ARCHITECTURE (EXACT v9) ============================
class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w12 = nn.Linear(d_model, d_ff * 2, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class LC0BT4Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, smol_c: int = 32, smol_h: int = 256, smol_g: int = 256):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.smol_c = nn.Linear(d_model, smol_c, bias=False)
        self.smol_fc1 = nn.Linear(64 * smol_c, smol_h)
        self.smol_ln1 = nn.LayerNorm(smol_h)
        self.smol_fc2 = nn.Linear(smol_h, n_heads * smol_g)
        self.smol_ln2 = nn.LayerNorm(smol_g)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x, smol_weight: nn.Linear, rel_pos_bias: torch.Tensor):
        B, S, D = x.shape
        h = self.norm1(x)
        sm = self.smol_ln1(F.silu(self.smol_fc1(self.smol_c(h).reshape(B, -1))))
        sm = self.smol_ln2(F.silu(self.smol_fc2(sm).view(B, self.n_heads, -1)))
        q, k, v = self.qkv(h).view(B, S, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        attn_bias = smol_weight(sm).view(B, self.n_heads, 64, 64).to(q.dtype) + rel_pos_bias.to(q.dtype)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        x = x + self.proj(out.transpose(1, 2).contiguous().view(B, S, D))
        return x + self.ffn(self.norm2(x))


class LC0BT4FullNet(nn.Module):
    def __init__(self, in_feats: int = NUM_IN_FEATS, d_model: int = 1024, n_layers: int = 15, n_heads: int = 16, d_ff: int = 2560):
        super().__init__()
        self.in_proj = nn.Linear(in_feats, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        self.in_norm = nn.LayerNorm(d_model)
        self.smol_weight = nn.Linear(256, 64 * 64, bias=False)
        self.rel_pos_bias = nn.Parameter(torch.zeros(1, n_heads, 64, 64))
        self.blocks = nn.ModuleList([LC0BT4Block(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.pol_q = nn.Linear(d_model, 128, bias=False)
        self.pol_k = nn.Linear(d_model, 128, bias=False)
        self.pol_scale = 1.0 / math.sqrt(128)
        self.promo_head = nn.Linear(d_model, 9)
        self.val_tok = nn.Linear(d_model, 64)
        self.wdl_head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 64, 256), nn.SiLU(), nn.Dropout(0.1), nn.Linear(256, 3))
        self.mlh_tok = nn.Linear(d_model, 16)
        self.mlh_head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 16, 128), nn.SiLU(), nn.Linear(128, 1))

    def forward(self, x):
        h = self.in_norm(self.in_proj(x) + self.pos_emb)
        for blk in self.blocks:
            h = blk(h, self.smol_weight, self.rel_pos_bias)
        h = self.final_norm(h)
        base_pol = (torch.bmm(self.pol_q(h), self.pol_k(h).transpose(1, 2)) * self.pol_scale).reshape(h.shape[0], 4096)
        promo_pol = self.promo_head(h[:, 48:56, :]).reshape(h.shape[0], 72)
        pol_logits = torch.cat([base_pol, promo_pol], dim=-1)
        wdl_logits = self.wdl_head(F.silu(self.val_tok(h)))
        mlh_pred = F.softplus(self.mlh_head(F.silu(self.mlh_tok(h))).squeeze(-1))
        return wdl_logits, pol_logits, mlh_pred


# ============================ C++17 v9 ENGINE BINDING ============================
def load_cpp_engine():
    dll = HERE / ("chess_fast_v9.dll" if os.name == "nt" else "libchess_fast_v9.so")
    cf = ctypes.CDLL(str(dll))
    cf.cf_init.argtypes = []
    cf.cf_encode_fen_18ch.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint64)]
    cf.cf_encode_fen_18ch.restype = ctypes.c_int
    cf.cf_mcts_create.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint64]
    cf.cf_mcts_create.restype = ctypes.c_void_p
    cf.cf_mcts_destroy.argtypes = [ctypes.c_void_p]
    cf.cf_mcts_reset.argtypes = [ctypes.c_void_p, ctypes.c_int]
    cf.cf_mcts_advance_uci.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    cf.cf_mcts_begin_search.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float]
    cf.cf_mcts_begin_search.restype = ctypes.c_int
    cf.cf_mcts_collect_batch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint8)]
    cf.cf_mcts_collect_batch.restype = ctypes.c_int
    cf.cf_mcts_apply_batch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
    cf.cf_mcts_finish_search.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
    cf.cf_mcts_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
    SYZ_CB_TYPE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p)
    cf.cf_mcts_set_syzygy_cb.argtypes = [ctypes.c_void_p, SYZ_CB_TYPE]
    cf.cf_init()
    return cf, SYZ_CB_TYPE


class LocalBossBot:
    def __init__(self, ckpt_path: Path, min_sims: int = 8000, max_sims: int = 14000, batch_size: int = 64, contempt: float = 0.0):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.amp_dtype = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

        self.cf, self.syz_cb_type = load_cpp_engine()
        self.net = LC0BT4FullNet().to(self.device)
        sd = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.net.load_state_dict(sd)
        self.net.eval()
        if self.device.type == "cuda":
            self.net = self.net.to(dtype=self.amp_dtype)

        self.min_sims = min_sims
        self.max_sims = max_sims
        self.batch_size = batch_size
        self.contempt = contempt
        self.gpu_lock = threading.Lock()
        syz_dir = HERE / "syzygy"
        self.tablebase = chess.syzygy.open_tablebase(str(syz_dir)) if (syz_dir.exists() and len(list(syz_dir.glob("*.rtbw"))) >= 10) else None
        self.handle = self.cf.cf_mcts_create(1.75, 0.35, contempt, 0.015, 1.15, 1, 42)
        self._syz_cb = None
        if self.tablebase is not None:
            def _probe_leaf_wdl(fen_bytes):
                try:
                    w = self.tablebase.probe_wdl(chess.Board(fen_bytes.decode("ascii")))
                    return 1 if w > 0 else (-1 if w < 0 else 0)
                except Exception:
                    return -99
            self._syz_cb = self.syz_cb_type(_probe_leaf_wdl)
            self.cf.cf_mcts_set_syzygy_cb(self.handle, self._syz_cb)
        self.buf_tok = np.empty((batch_size, 64, NUM_IN_FEATS), dtype=np.uint8)
        self.best_uci = ctypes.create_string_buffer(8)
        self.top16_idx = np.zeros(16, dtype=np.int64)
        self.top16_p = np.zeros(16, dtype=np.float32)
        self.root_wdl = np.zeros(3, dtype=np.float32)
        self.hist: list[int] = []

        # Warm up GPU
        with torch.no_grad():
            _w = torch.zeros((batch_size, 64, NUM_IN_FEATS), device=self.device, dtype=self.amp_dtype if self.device.type == "cuda" else torch.float32)
            _ = self.net(_w)

    def close(self):
        if self.handle:
            self.cf.cf_mcts_destroy(self.handle)
            self.handle = None
        if self.tablebase is not None:
            self.tablebase.close()
            self.tablebase = None

    def make_independent_searcher(self, seed: int = 42):
        """Lightweight independent C++ MCTS handle sharing this bot's GPU model (for parallel LLM matches!)."""
        return _IndependentSearcher(self, seed=seed)

    def reset(self, clear_cache: bool = False):
        self.cf.cf_mcts_reset(self.handle, int(clear_cache))
        self.hist.clear()

    def _board_hash(self, board: chess.Board) -> int:
        h = ctypes.c_uint64(0)
        self.cf.cf_encode_fen_18ch(board.fen(en_passant="fen").encode("ascii"), self.buf_tok[0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.byref(h))
        return int(h.value)

    def advance(self, board_before: chess.Board, move: chess.Move):
        self.hist.append(self._board_hash(board_before))
        self.cf.cf_mcts_advance_uci(self.handle, board_before.fen(en_passant="fen").encode("ascii"), move.uci().encode("ascii"))

    @torch.no_grad()
    def search(self, board: chess.Board) -> tuple[chess.Move, float, tuple[float, float, float]]:
        t0 = time.perf_counter()
        fen_b = board.fen(en_passant="fen").encode("ascii")
        hist_arr = np.asarray(self.hist, dtype=np.uint64)
        hist_ptr = hist_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if len(hist_arr) > 0 else None
        sc = self.cf.cf_mcts_begin_search(self.handle, fen_b, hist_ptr, len(hist_arr), self.min_sims, self.max_sims, 0, self.contempt)

        if sc == 0:
            tok_ptr = self.buf_tok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            target_dtype = self.amp_dtype if self.device.type == "cuda" else torch.float32
            while True:
                B = self.cf.cf_mcts_collect_batch(self.handle, self.batch_size, tok_ptr)
                if B == 0:
                    break
                xb = torch.from_numpy(self.buf_tok[:B]).to(self.device, non_blocking=True).to(dtype=target_dtype)
                xb[..., 17].mul_(0.01)
                wdl_l, pol_l, mlh_p = self.net(xb)
                wdl_np = np.ascontiguousarray(F.softmax(wdl_l.float(), dim=-1).cpu().numpy(), dtype=np.float32)
                pol_np = np.ascontiguousarray(pol_l.float().cpu().numpy(), dtype=np.float32)
                mlh_np = np.ascontiguousarray(mlh_p.float().cpu().numpy(), dtype=np.float32)
                self.cf.cf_mcts_apply_batch(
                    self.handle, B,
                    wdl_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    pol_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    mlh_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )

        self.cf.cf_mcts_finish_search(
            self.handle, 0.0, self.best_uci,
            self.top16_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            self.top16_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.root_wdl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        mv = chess.Move.from_uci(self.best_uci.value.decode("ascii"))
        return mv, (time.perf_counter() - t0) * 1000.0, (float(self.root_wdl[0]), float(self.root_wdl[1]), float(self.root_wdl[2]))

    def cache_hit_pct(self) -> float:
        h, m = ctypes.c_uint64(0), ctypes.c_uint64(0)
        self.cf.cf_mcts_stats(self.handle, ctypes.byref(h), ctypes.byref(m))
        return round(100.0 * h.value / max(1, h.value + m.value), 1)


class _IndependentSearcher:
    def __init__(self, parent: LocalBossBot, seed: int = 42):
        self.p = parent
        self.handle = parent.cf.cf_mcts_create(1.75, 0.35, parent.contempt, 0.015, 1.15, 1, seed)
        self.buf_tok = np.empty((parent.batch_size, 64, NUM_IN_FEATS), dtype=np.uint8)
        self.best_uci = ctypes.create_string_buffer(8)
        self.top16_idx = np.zeros(16, dtype=np.int64)
        self.top16_p = np.zeros(16, dtype=np.float32)
        self.root_wdl = np.zeros(3, dtype=np.float32)
        self.hist: list[int] = []

    def close(self):
        if self.handle:
            self.p.cf.cf_mcts_destroy(self.handle)
            self.handle = None

    def reset(self, clear_cache: bool = False):
        self.p.cf.cf_mcts_reset(self.handle, int(clear_cache))
        self.hist.clear()

    def advance(self, board_before: chess.Board, move: chess.Move):
        h = ctypes.c_uint64(0)
        self.p.cf.cf_encode_fen_18ch(board_before.fen(en_passant="fen").encode("ascii"), self.buf_tok[0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.byref(h))
        self.hist.append(int(h.value))
        self.p.cf.cf_mcts_advance_uci(self.handle, board_before.fen(en_passant="fen").encode("ascii"), move.uci().encode("ascii"))

    @torch.no_grad()
    def search(self, board: chess.Board) -> tuple[chess.Move, float, tuple[float, float, float]]:
        t0 = time.perf_counter()
        fen_b = board.fen(en_passant="fen").encode("ascii")
        hist_arr = np.asarray(self.hist, dtype=np.uint64)
        hist_ptr = hist_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if len(hist_arr) > 0 else None
        sc = self.p.cf.cf_mcts_begin_search(self.handle, fen_b, hist_ptr, len(hist_arr), self.p.min_sims, self.p.max_sims, 0, self.p.contempt)
        if sc == 0:
            tok_ptr = self.buf_tok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            target_dtype = self.p.amp_dtype if self.p.device.type == "cuda" else torch.float32
            while True:
                B = self.p.cf.cf_mcts_collect_batch(self.handle, self.p.batch_size, tok_ptr)
                if B == 0:
                    break
                with self.p.gpu_lock:
                    xb = torch.from_numpy(self.buf_tok[:B]).to(self.p.device, non_blocking=True).to(dtype=target_dtype)
                    xb[..., 17].mul_(0.01)
                    wdl_l, pol_l, mlh_p = self.p.net(xb)
                    wdl_np = np.ascontiguousarray(F.softmax(wdl_l.float(), dim=-1).cpu().numpy(), dtype=np.float32)
                    pol_np = np.ascontiguousarray(pol_l.float().cpu().numpy(), dtype=np.float32)
                    mlh_np = np.ascontiguousarray(mlh_p.float().cpu().numpy(), dtype=np.float32)
                self.p.cf.cf_mcts_apply_batch(
                    self.handle, B,
                    wdl_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    pol_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    mlh_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
        self.p.cf.cf_mcts_finish_search(
            self.handle, 0.0, self.best_uci,
            self.top16_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            self.top16_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.root_wdl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        mv = chess.Move.from_uci(self.best_uci.value.decode("ascii"))
        return mv, (time.perf_counter() - t0) * 1000.0, (float(self.root_wdl[0]), float(self.root_wdl[1]), float(self.root_wdl[2]))


# ============================ EXACT LOGISTIC MLE ELO ============================
def compute_mle_elo(results: list[tuple[float, float]]) -> dict:
    """
    Compute exact logistic Maximum-Likelihood Elo and 95% confidence interval
    from a list of (opponent_elo, score_in_{0, 0.5, 1}) game outcomes.
    """
    if not results:
        return {"elo": None, "ci_lo": None, "ci_hi": None}
    c = math.log(10.0) / 400.0
    r = 3000.0
    for _ in range(80):
        grad = 0.0
        hess = 0.0
        for opp, s in results:
            p = 1.0 / (1.0 + math.exp(-c * (r - opp)))
            grad += c * (s - p)
            hess -= (c * c) * p * (1.0 - p)
        if abs(hess) < 1e-12:
            break
        step = -grad / hess
        r += max(-150.0, min(150.0, step))
        if abs(step) < 1e-6:
            break
    info = sum((c * c) * (1.0 / (1.0 + math.exp(-c * (r - opp)))) * (1.0 - 1.0 / (1.0 + math.exp(-c * (r - opp)))) for opp, _ in results)
    se = (1.0 / math.sqrt(max(info, 1e-12)))
    return {
        "mle_elo": round(r, 1),
        "se_elo": round(se, 1),
        "ci95_lo": round(r - 1.96 * se, 1),
        "ci95_hi": round(r + 1.96 * se, 1),
        "n_games": len(results),
    }


# ============================ MODE 1: LOCAL STOCKFISH ELO GAUNTLET ============================
OPENINGS = [
    ["e2e4", "e7e5", "g1f3", "b8c6"],   # Open Game
    ["e2e4", "c7c5", "g1f3", "d7d6"],   # Sicilian Najdorf/Classical
    ["e2e4", "e7e6", "d2d4", "d7d5"],   # French Defense
    ["e2e4", "c7c6", "d2d4", "d7d5"],   # Caro-Kann
    ["d2d4", "d7d5", "c2c4", "e7e6"],   # Queen's Gambit Declined
    ["d2d4", "g8f6", "c2c4", "g7g6"],   # King's Indian
    ["c2c4", "e7e5", "b1c3", "g8f6"],   # English Reversed Sicilian
    ["g1f3", "d7d5", "d2d4", "g8f6"],   # Reti / Closed
]


def run_elo_gauntlet(bot: LocalBossBot, pairs_per_rung: int = 4):
    sf_path = find_stockfish_path()
    sf = chess.engine.SimpleEngine.popen_uci(sf_path)
    max_elo = sf.options["UCI_Elo"].max if "UCI_Elo" in sf.options else 3190
    print(f"Local Stockfish: {sf_path} (max UCI_Elo={max_elo})")

    rungs = [
        ("SF_Elo_2600", 2600),
        ("SF_Elo_2800", 2800),
        ("SF_Elo_3000", 3000),
        (f"SF_Elo_{max_elo}", max_elo),
    ]
    all_mle_games: list[tuple[float, float]] = []
    ladder_summary = {}
    latencies = []

    for label, elo in rungs:
        sf.configure({"UCI_LimitStrength": True, "UCI_Elo": min(elo, max_elo)})
        w = d = l = 0
        t_r = time.perf_counter()
        for p in range(pairs_per_rung):
            op = OPENINGS[p % len(OPENINGS)]
            for bot_white in (True, False):
                b = chess.Board()
                for u in op:
                    b.push_uci(u)
                bot.reset(clear_cache=False)
                for _ in range(180):
                    if b.is_game_over():
                        break
                    if (b.turn == chess.WHITE) == bot_white:
                        mv, ms, _ = bot.search(b)
                        latencies.append(ms)
                        bot.advance(b, mv)
                        b.push(mv)
                    else:
                        smv = sf.play(b, chess.engine.Limit(time=0.05)).move
                        if smv is None:
                            break
                        bot.advance(b, smv)
                        b.push(smv)
                out = b.outcome()
                if out is None or out.winner is None:
                    d += 1
                    all_mle_games.append((float(elo), 0.5))
                elif (out.winner == chess.WHITE) == bot_white:
                    w += 1
                    all_mle_games.append((float(elo), 1.0))
                else:
                    l += 1
                    all_mle_games.append((float(elo), 0.0))
        pct = round(100.0 * (w + 0.5 * d) / (w + d + l), 1)
        ladder_summary[label] = {"W": w, "D": d, "L": l, "score_pct": pct, "seconds": round(time.perf_counter() - t_r, 1)}
        print(f"  [Local RTX 5050] vs {label}: W={w} D={d} L={l} ({pct}%) [{ladder_summary[label]['seconds']}s]", flush=True)

    sf.quit()
    mle = compute_mle_elo(all_mle_games)
    report = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "min_sims": bot.min_sims,
        "max_sims": bot.max_sims,
        "mean_latency_ms": round(float(np.mean(latencies)), 1) if latencies else None,
        "zobrist_cache_hit_pct": bot.cache_hit_pct(),
        "stockfish_gauntlet": ladder_summary,
        "exact_mle_elo": mle,
    }
    out_p = HERE / "local_boss_elo_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== EXACT LOCAL MLE ELO SUMMARY ===")
    print(json.dumps(report, indent=2), flush=True)
    return report


# ============================ MODE 2: OPUS 5.5 HIGH & NEON HIGH VS BOSS ============================
UCI_RE = re.compile(r"\b([a-h][1-8][a-h][1-8][qrbn]?)\b", re.IGNORECASE)


def ask_llm_move(backend: str, model_id: str, board: chess.Board, move_history_san: list[str], retry_msg: str = "") -> tuple[str | None, str, float]:
    side_str = "White" if board.turn == chess.WHITE else "Black"
    # Build clean numbered PGN string
    pgn_parts = []
    for i in range(0, len(move_history_san), 2):
        mn = i // 2 + 1
        w_m = move_history_san[i]
        b_m = f" {move_history_san[i + 1]}" if i + 1 < len(move_history_san) else ""
        pgn_parts.append(f"{mn}. {w_m}{b_m}")
    pgn_str = " ".join(pgn_parts) if pgn_parts else "(start of game)"

    prompt = (
        f"You are playing a serious chess game as {side_str} against a 3200+ Elo neural chess engine.\n"
        f"Do NOT use any tools, files, shell commands, or web search. Think purely in your head.\n"
        f"Move history (SAN): {pgn_str}\n"
        f"Current FEN: {board.fen()}\n"
        f"{retry_msg}"
        f"Reply with ONLY your chosen legal move in 4-5 character UCI notation (e.g. e2e4, g1f3, e1g1, e7e8q) on the final line, with no extra commentary."
    )
    t0 = time.perf_counter()
    if backend == "claude":
        cmd = ["claude", "--model", model_id, "--effort", "high", "-p", prompt]
    else:
        cmd = ["agy", "--model", model_id, "--disable-slash-commands", "--print", prompt]
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=180,
    )
    ms = (time.perf_counter() - t0) * 1000.0
    raw = (proc.stdout or "").strip()
    matches = UCI_RE.findall(raw)
    uci = matches[-1].lower() if matches else None
    return uci, raw[-200:], ms


def run_llm_showdown(bot: LocalBossBot, models: list[tuple[str, str, str]], games_per_model: int = 2):
    sf_path = find_stockfish_path()
    sf_lim = chess.engine.Limit(depth=12)

    def _play_one_model(idx_and_pair):
        m_idx, (label, backend, model_id) = idx_and_pair
        sf = chess.engine.SimpleEngine.popen_uci(sf_path)
        searcher = bot.make_independent_searcher(seed=100 + m_idx)
        print(f"\n[START] {label} ({model_id}) vs Bot 2 v9 FINAL BOSS ({games_per_model} color-swapped games)", flush=True)
        w = d = l = 0
        games_log = []
        llm_first_try_ok = 0
        llm_total_moves = 0
        llm_illegal_forfeits = 0
        llm_wpl_list = []
        boss_wpl_list = []
        llm_latencies = []

        try:
            for g_idx in range(games_per_model):
                llm_white = (g_idx % 2 == 0)
                b = chess.Board()
                searcher.reset(clear_cache=False)
                san_hist = []
                forfeit_reason = None

                for ply in range(160):
                    if b.is_game_over():
                        break
                    mover_is_llm = ((b.turn == chess.WHITE) == llm_white)
                    mover_color = b.turn
                    wp_before = score_to_mover_win_prob(sf.analyse(b, sf_lim)["score"], mover_color)

                    if mover_is_llm:
                        llm_total_moves += 1
                        chosen_mv = None
                        retry_note = ""
                        for attempt in range(3):
                            uci, raw_tail, ms = ask_llm_move(backend, model_id, b, san_hist, retry_msg=retry_note)
                            llm_latencies.append(ms)
                            if uci:
                                try:
                                    mv_cand = chess.Move.from_uci(uci)
                                    if mv_cand in b.legal_moves:
                                        chosen_mv = mv_cand
                                        if attempt == 0:
                                            llm_first_try_ok += 1
                                        break
                                except Exception:
                                    pass
                            retry_note = f"Your previous output ({uci or raw_tail!r}) was NOT a legal move in this FEN! Check the board carefully and output a strictly LEGAL UCI move.\n"
                        if chosen_mv is None:
                            forfeit_reason = f"{label} failed to output a legal move after 3 tries at ply {ply + 1} (FEN={b.fen()})"
                            llm_illegal_forfeits += 1
                            break
                        san_m = b.san(chosen_mv)
                        san_hist.append(san_m)
                        searcher.advance(b, chosen_mv)
                        b.push(chosen_mv)
                        wp_after = score_to_mover_win_prob(sf.analyse(b, sf_lim)["score"], mover_color)
                        llm_wpl_list.append(max(0.0, wp_before - wp_after))
                        if (ply + 1) % 6 <= 1:
                            print(f"  [{label} G{g_idx+1} ply {ply+1}] {label}: {san_m} (wpl={max(0.0, wp_before-wp_after):.3f}, {ms/1000:.1f}s)", flush=True)
                    else:
                        mv, ms_b, _ = searcher.search(b)
                        san_m = b.san(mv)
                        san_hist.append(san_m)
                        searcher.advance(b, mv)
                        b.push(mv)
                        wp_after = score_to_mover_win_prob(sf.analyse(b, sf_lim)["score"], mover_color)
                        boss_wpl_list.append(max(0.0, wp_before - wp_after))

                pgn_game = chess.pgn.Game()
                pgn_game.headers["White"] = label if llm_white else "Bot 2 v9 FINAL BOSS"
                pgn_game.headers["Black"] = "Bot 2 v9 FINAL BOSS" if llm_white else label
                node = pgn_game
                tmp_b = chess.Board()
                for sm in san_hist:
                    mv_p = tmp_b.parse_san(sm)
                    node = node.add_variation(mv_p)
                    tmp_b.push(mv_p)

                if forfeit_reason:
                    winner_str = "Bot 2 v9 FINAL BOSS (illegal-move forfeit)"
                    l += 1
                    pgn_game.headers["Result"] = "0-1" if llm_white else "1-0"
                else:
                    out = b.outcome()
                    if out is None or out.winner is None:
                        winner_str = f"Draw ({out.termination.name if out else 'max_plies'})"
                        d += 1
                        pgn_game.headers["Result"] = "1/2-1/2"
                    elif (out.winner == chess.WHITE) == llm_white:
                        winner_str = f"{label} ({out.termination.name})"
                        w += 1
                        pgn_game.headers["Result"] = "1-0" if llm_white else "0-1"
                    else:
                        winner_str = f"Bot 2 v9 FINAL BOSS ({out.termination.name})"
                        l += 1
                        pgn_game.headers["Result"] = "0-1" if llm_white else "1-0"

                print(f"  [FINISHED] {label} G{g_idx+1}/{games_per_model} ({'White' if llm_white else 'Black'}): {winner_str} | {len(san_hist)} plies", flush=True)
                games_log.append({
                    "game": g_idx + 1,
                    "llm_color": "White" if llm_white else "Black",
                    "outcome": winner_str,
                    "forfeit_reason": forfeit_reason,
                    "plies": len(san_hist),
                    "pgn": str(pgn_game),
                })
        finally:
            sf.quit()
            searcher.close()

        return label, {
            "model_id": model_id,
            "boss_score": {"W": l, "D": d, "L": w},
            "llm_score": {"W": w, "D": d, "L": l},
            "llm_first_try_legality_pct": round(100.0 * llm_first_try_ok / max(1, llm_total_moves), 1),
            "llm_total_moves": llm_total_moves,
            "llm_illegal_forfeits": llm_illegal_forfeits,
            "llm_mean_win_prob_loss": round(float(np.mean(llm_wpl_list)), 4) if llm_wpl_list else None,
            "boss_mean_win_prob_loss": round(float(np.mean(boss_wpl_list)), 4) if boss_wpl_list else None,
            "llm_mean_latency_ms": round(float(np.mean(llm_latencies)), 1) if llm_latencies else None,
            "games": games_log,
        }

    all_reports = {}
    with ThreadPoolExecutor(max_workers=len(models)) as ex:
        for lbl, rep in ex.map(_play_one_model, enumerate(models)):
            all_reports[lbl] = rep

    out_p = HERE / "llm_vs_boss_report.json"
    out_p.write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
    print("\n=== LLM SHOWDOWN SUMMARY ===", flush=True)
    for lbl, r in all_reports.items():
        print(f"  Bot 2 v9 FINAL BOSS vs {lbl}: Boss W={r['boss_score']['W']} D={r['boss_score']['D']} L={r['boss_score']['L']} | "
              f"LLM 1st-try legality={r['llm_first_try_legality_pct']}% | LLM mean wpl={r['llm_mean_win_prob_loss']} vs Boss mean wpl={r['boss_mean_win_prob_loss']}", flush=True)
    return all_reports


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["bench", "elo", "llm", "all"], default="bench")
    ap.add_argument("--min-sims", type=int, default=6000)
    ap.add_argument("--max-sims", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--pairs", type=int, default=4, help="Color-swapped opening pairs per Stockfish Elo rung")
    ap.add_argument("--llm-games", type=int, default=2, help="Games per LLM opponent (even number for color swap)")
    args = ap.parse_args()

    ckpt = HERE / "bot2_v9_boss_195m_ema_best.pt"
    assert ckpt.exists(), f"Missing checkpoint: {ckpt}"
    print(f"Loading v9 FINAL BOSS ({ckpt.name}) on {'CUDA: ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}...", flush=True)
    bot = LocalBossBot(ckpt, min_sims=args.min_sims, max_sims=args.max_sims, batch_size=args.batch_size)

    try:
        if args.mode == "bench":
            b = chess.Board()
            for u in ("e2e4", "c7c5", "g1f3"):
                b.push_uci(u)
            for i in range(3):
                mv, ms, wdl = bot.search(b)
                print(f"  Bench move {i+1}: {mv.uci()} in {ms:.1f} ms | WDL={[round(x, 3) for x in wdl]} | cache={bot.cache_hit_pct()}%")
                bot.advance(b, mv)
                b.push(mv)
        if args.mode in ("elo", "all"):
            run_elo_gauntlet(bot, pairs_per_rung=args.pairs)
        if args.mode in ("llm", "all"):
            run_llm_showdown(
                bot,
                models=[
                    ("Claude Opus 5.5 (High)", "claude", "opus"),
                    ("Gemini 4 Neon (High)", "agy", "gemini-4-neon-high"),
                ],
                games_per_model=args.llm_games,
            )
    finally:
        bot.close()


if __name__ == "__main__":
    main()
