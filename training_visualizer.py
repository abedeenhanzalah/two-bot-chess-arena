"""
Training visualizer for the Two-Bot Chess Arena.

Produces a standalone, offline-ready interactive dashboard (training_dashboard.html)
with no external CDN dependencies (all CSS / JS / SVG charts are inlined).

Tabs
----
1. Overview & Scaling Leaderboard
     Every REAL GPU run side by side, read straight from the metric JSON files:
       Bot 2: v0 T4 ResNet -> v1 L4 SE-ResNet -> v2 L4 24-block SE-ResNet + MCTS
              -> v3 A100 LC0 Chess Transformer + Smolgen + MCTS
              -> v4 A100 LC0 Transformer + 4M data + DAgger + Pro MCTS 2400 sims
              -> v8 A100 207.8M LC0 BT4 + C++17 bitboard/MCTS 8000 sims + self-play RL
              -> v9 A100: 207.8M LC0 BT4 EMA + MultiPV DAgger + MCTS-Solver + Syzygy
       Bot 1: Qwen3-1.7B T4 runs -> Qwen3-14B A100 v1 -> Qwen3-14B A100 v2
     plus an interactive Stockfish ladder (score % or W/D/L): UCI_Elo rungs and,
     separately, non-Elo opponents (Skill 0 / Unlimited 50 ms / EqualNodes).
2. Bot 2 (Real GPU Models)   - version selector (default v9), epoch- or chunk-based
                               Brier (EMA vs raw overlay when logged) / ECE / policy
                               Top-1 & Top-5 curves, reliability diagrams when logged,
                               DAgger summary and self-play RL acceptance.
3. Bot 1 (LLM RL)            - run selector (default Qwen3-14B v2), Before / After SFT /
                               After GRPO tiles, RL curves.
4. Local MLP starter         - OPTIONAL, clearly separated: re-runs the small CPU
                               CalibratedMLP from train_decision_bot.py on synthetic
                               games (cross-checked against train_with_early_stopping).

Experimental integrity
----------------------
* Every number shown for a GPU run comes verbatim from its JSON file. Missing fields
  (e.g. v0 has no policy accuracy, v2 never played SF 2200/2500, v4/v8/v9 log no ECE)
  are rendered as "not logged" / "not played" -- never imputed. Runs that report
  final_* metrics (v4, v8, v9) are labeled "final", never "best".
* Consistency checks (best-epoch row vs. reported best, ladder score % vs. W/D/L,
  step-0 row vs. post-SFT eval) are computed here and displayed as badges.
* Input JSON files are only READ; this script writes nothing but the --out HTML.
* A simulated Bot 1 trajectory is generated ONLY if no real Bot 1 metrics file
  exists at all, and is then labeled SIMULATED everywhere.

Usage:
    .venv\\Scripts\\python.exe training_visualizer.py [--out training_dashboard.html]
        [--skip-local-mlp] [--games 60] [--epochs 25] [--seed 42] [--no-crosscheck]
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import io
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
METRICS_DIR = HERE / "metrics"


def _metrics_path(filename: str) -> Path:
    p = METRICS_DIR / filename
    return p if p.exists() else HERE / filename

# --------------------------------------------------------------------------- #
# Run registries. Only display order, colour slot and a short run tag live here;
# every metric is read from the JSON file. Hardware is taken from the run's
# file / notebook name (T4, L4, A100) as recorded by the training notebooks.
# Colour slot 0 = categorical slot 1 (newest / flagship gets slot 1).
# --------------------------------------------------------------------------- #
BOT2_REGISTRY = [
    {"key": "v0", "file": "bot2_metrics_t4_resnet.json", "gpu": "T4", "slot": 6,
     "arch": "ResNet · 12 blocks × 224 ch", "notebook": "bot2_resnet_colab.ipynb"},
    {"key": "v1", "file": "bot2_alphazero_metrics.json", "gpu": "L4", "slot": 5,
     "arch": "SE-ResNet · 16 blocks × 256 ch · policy + value", "notebook": "bot2_alphazero_l4_colab.ipynb"},
    {"key": "v2", "file": "bot2_alphazero_v2_metrics.json", "gpu": "L4", "slot": 4,
     "arch": "SE-ResNet · 24 blocks × 256 ch · spatial policy", "notebook": "bot2_alphazero_v2_l4_colab.ipynb"},
    {"key": "v3", "file": "bot2_lc0_bt4_a100_metrics.json", "gpu": "A100", "slot": 3,
     "arch": "LC0 Chess Transformer · 12L × 768d × 12H · Smolgen + SwiGLU", "notebook": "bot2_lc0_transformer_a100.ipynb"},
    {"key": "v4", "file": "bot2_lc0_v4_a100_metrics.json", "gpu": "A100", "slot": 2,
     "arch": "LC0 Chess Transformer (103.5M) · +4M data · DAgger · Pro MCTS 2400 sims",
     "notebook": "bot2_lc0_v4_a100.ipynb"},
    {"key": "v8", "file": "bot2_v8_cpp_195m_a100_metrics.json", "gpu": "A100", "slot": 1,
     "arch": "LC0 BT4 · 15L × 1024d × 16H · C++17 bitboard + 8000-sim C++ MCTS · 4 self-play RL gens",
     "notebook": "bot2_alphazero_v8_cpp_a100.ipynb"},
    {"key": "v9", "file": "bot2_v9_final_boss_195m_metrics.json", "gpu": "A100", "slot": 0, "title": "v9 (LC0 BT4)",
     "arch": "LC0 BT4 EMA · 20M depth-25+ positions · 5× Brier · MultiPV=3 DAgger · C++17 MCTS-Solver 14K–24K · Syzygy WDL/DTZ",
     "notebook": "bot2_alphazero_v9_final_boss_a100.ipynb"},
]
BOT2_DEFAULT = "v9"

BOT1_REGISTRY = [
    {"key": "q17_r2", "file": "bot1_metrics_run2.json", "tag": "run 2 (T4)", "slot": 3},
    {"key": "q17_r3", "file": "bot1_metrics_run3.json", "tag": "run 3 (T4, realistic games)", "slot": 2},
    {"key": "q14_v1", "file": "bot1_metrics_qwen3_14b_a100.json", "tag": "v1 (A100)", "slot": 1},
    {"key": "q14_v2", "file": "bot1_metrics.json", "tag": "v2 (A100)", "slot": 0},
]
BOT1_DEFAULT = "q14_v2"

BOT2_CORE_KEYS = {"model", "dataset", "checkpoint_drive_path", "best_epoch", "best_val_brier", "best_val_ece",
                  "best_policy_top1", "best_policy_top5", "history", "stockfish_elo_ladder",
                  "n_train_positions", "n_val_positions",
                  "final_val_brier", "final_policy_top1", "final_policy_top5", "syzygy_enabled",
                  "resume_history", "bootstrap_history", "train_history", "selfplay_rl_history", "dagger_summary"}
# Per-run training curve: first key present wins. (json key, x field, axis name)
HIST_SOURCES = (("history", "epoch", "Epoch"), ("resume_history", "epoch", "Resume epoch"),
                ("train_history", "chunk", "Chunk"), ("bootstrap_history", "chunk", "Chunk"))
EVAL_LABELS = {
    "mcts_boss_mean_latency_ms": ("MCTS-Solver (14K-24K adaptive) mean latency / move", "ms"),
    "zobrist_cache_hit_pct": ("Zobrist cache hit rate", "pctraw"),
    "dagger_harvested_blunders": ("DAgger harvested blunders", "int"),
    "bootstrap_unique_positions": ("Bootstrap unique positions", "int"),
    "first_try_legality_rate": ("First-try legality rate", "pct"),
    "eval_mean_win_prob_loss": ("Eval mean win-prob loss", "f4"),
    "eval_mean_latency_ms": ("Eval mean latency / move", "ms"),
    "eval_policy_1ply_wpl": ("Policy 1-ply win-prob loss", "f4"),
    "eval_policy_1ply_ms": ("Policy 1-ply latency / move", "ms"),
    "eval_value_1ply_wpl": ("Value 1-ply win-prob loss", "f4"),
    "eval_value_1ply_ms": ("Value 1-ply latency / move", "ms"),
    "eval_minimax_2ply_wpl": ("Minimax 2-ply win-prob loss", "f4"),
    "eval_minimax_2ply_ms": ("Minimax 2-ply latency / move", "ms"),
}
MCTS_RE = re.compile(r"^mcts_(\d+)_mean_latency_ms$")
PARAMS_RE = re.compile(r"([\d,]{5,})\s*params")
PARAMS_M_RE = re.compile(r"\((\d+(?:\.\d+)?)M\b")
ELO_RE = re.compile(r"^SF_Elo_(\d+)$")
# Non-Elo Stockfish opponents: (regex, order, label, sub-label template)
SPECIAL_OPPONENTS = (
    (re.compile(r"^SF_Skill_?(\d+)_d(\d+)$"), 0, "Skill {0}", "depth {1}"),
    (re.compile(r"^SF_Unlimited_(\d+)ms$"), 1, "Unlimited", "{0} ms / move"),
    (re.compile(r"^SF_EqualNodes_(\d+)$"), 2, "Equal nodes", "{0} nodes / move"),
)


def _special_label(name: str) -> tuple[int, str, str]:
    for rx, order, label, sub in SPECIAL_OPPONENTS:
        mm = rx.match(name)
        if mm:
            g = [f"{int(x):,}" if len(x) > 4 else x for x in mm.groups()]
            return order, label.format(*g), sub.format(*g)
    return 9, name, ""


def _same(a, b) -> bool:
    return _num(a) and _num(b) and abs(a - b) < 1e-12


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


# --------------------------------------------------------------------------- #
# Bot 2: real GPU runs
# --------------------------------------------------------------------------- #
def load_bot2_run(spec: dict) -> dict:
    path = _metrics_path(spec["file"])
    raw = json.loads(path.read_text(encoding="utf-8"))
    hist_key, x_field, x_name = next(((k, xf, xn) for k, xf, xn in HIST_SOURCES if raw.get(k)), ("history", "epoch", "Epoch"))
    hist = sorted((dict(h, x=h.get(x_field)) for h in raw.get(hist_key) or []), key=lambda h: h.get("x") or 0)
    model = raw.get("model", "")
    m = PARAMS_RE.search(model)
    params = int(m.group(1).replace(",", "")) if m else None
    params_approx = False
    if params is None:
        mm = PARAMS_M_RE.search(model)
        if mm:  # e.g. "(103.5M, ..." -- read from the logged model string, flagged as approximate
            params, params_approx = int(round(float(mm.group(1)) * 1e6)), True
    best_epoch = raw.get("best_epoch")
    best_row = next((h for h in hist if h.get("epoch") == best_epoch), None) if best_epoch is not None else None
    selfplay = sorted(raw.get("selfplay_rl_history") or [], key=lambda h: h.get("gen", 0))
    dagger = raw.get("dagger_summary")

    checks = []
    if best_epoch is None:
        # Runs that report final_* instead of best_*: find which logged row (if any) the final numbers are.
        fin = {k: raw.get("final_" + k) for k in ("val_brier", "policy_top1", "policy_top5")}
        cands = [(f"{hist_key} {x_field} {h['x']}", h) for h in reversed(hist)]
        if isinstance(dagger, dict) and isinstance(dagger.get("post"), dict):
            cands.insert(0, ("dagger_summary.post", dagger["post"]))
        src = next((name for name, row in cands if all(_same(fin[k], row.get(k)) for k in fin if fin[k] is not None)
                    and any(fin[k] is not None for k in fin)), None)
        if src:
            checks.append({"ok": True, "text": f"final_val_brier / final_policy_top1 / final_policy_top5 equal the {src} row"})
        elif any(v is not None for v in fin.values()):
            checks.append({"ok": True, "info": True,
                           "text": f"final_* metrics are not any logged {hist_key} row (a separate final evaluation) — shown verbatim"})
        if any(_num(h.get("raw_val_brier")) for h in hist):
            pairs = [(h["val_brier"], h["raw_val_brier"]) for h in hist if _num(h.get("val_brier")) and _num(h.get("raw_val_brier"))]
            n_le = sum(1 for e, r_ in pairs if e <= r_)
            checks.append({"ok": True, "info": True,
                           "text": f"EMA val_brier ≤ raw_val_brier in {n_le} of {len(pairs)} {x_field}s"})
        if selfplay:
            n_acc = sum(1 for g in selfplay if g.get("accepted") is True)
            checks.append({"ok": True, "info": True,
                           "text": f"{n_acc} of {len(selfplay)} self-play RL generations accepted (per 'accepted' flag)"})
    elif best_row is not None:
        for key, hkey in (("best_val_brier", "val_brier"), ("best_val_ece", "val_ece")):
            if _num(raw.get(key)) and _num(best_row.get(hkey)):
                ok = abs(raw[key] - best_row[hkey]) < 1e-9
                checks.append({"ok": ok, "text": f"{key} {'equals' if ok else 'DIFFERS from'} the epoch-{best_epoch} "
                                                 f"history row ({best_row[hkey]:.6f})"})
        min_val = min((h["val_brier"] for h in hist if _num(h.get("val_brier"))), default=None)
        if min_val is not None and _num(raw.get("best_val_brier")):
            ok = abs(min_val - raw["best_val_brier"]) < 1e-9
            checks.append({"ok": ok, "text": "best epoch is the minimum val_brier over all epochs" if ok
                           else f"minimum val_brier in history is {min_val:.6f}, not the reported best"})
    else:
        checks.append({"ok": False, "text": f"best_epoch {best_epoch} not found in history"})

    policy_peak = {}
    for k in ("policy_top1", "policy_top5"):
        vals = [(h[k], h["x"]) for h in hist if _num(h.get(k))]
        if vals:
            pv, pe = max(vals)
            policy_peak[k] = {"value": pv, "epoch": pe}
            rep = raw.get("best_" + k)
            if best_row is not None and _num(rep) and _num(best_row.get(k)):
                ok = abs(rep - best_row[k]) < 1e-9
                checks.append({"ok": ok, "text": f"best_{k} is the value at the best-Brier checkpoint (epoch {best_epoch})"
                               if ok else f"best_{k} does not match the epoch-{best_epoch} row"})

    evals, search = [], None
    for k, v in raw.items():
        if k in BOT2_CORE_KEYS or not _num(v):
            continue
        mm = MCTS_RE.match(k)
        if mm:
            sims = int(mm.group(1))
            search = {"sims": sims, "label": f"{sims}-sim MCTS", "latency_ms": float(v)}
            evals.append({"key": k, "label": f"MCTS {sims}-sim mean latency / move", "fmt": "ms", "value": float(v)})
        elif k == "mcts_boss_mean_latency_ms":
            search = {"sims": None, "label": "14K-24K adaptive MCTS-Solver", "latency_ms": float(v)}
            label, fmt = EVAL_LABELS[k]
            evals.append({"key": k, "label": label, "fmt": fmt, "value": float(v)})
        else:
            label, fmt = EVAL_LABELS.get(k, (k, "f4"))
            evals.append({"key": k, "label": label, "fmt": fmt, "value": float(v)})

    ladder, ladder_other = {}, []
    for name, r in (raw.get("stockfish_elo_ladder") or {}).items():
        w, d, l_ = (int(r.get(x, 0)) for x in ("W", "D", "L"))
        n = w + d + l_
        calc = round(100.0 * (w + 0.5 * d) / n, 1) if n else None
        rec = {"name": name, "W": w, "D": d, "L": l_, "n": n, "score_pct": r.get("score_pct"),
               "score_check": calc is not None and _num(r.get("score_pct")) and abs(calc - r["score_pct"]) < 0.11}
        em = ELO_RE.match(name)
        if em:
            ladder[int(em.group(1))] = rec
        else:
            rec["order"], rec["label"], rec["sub"] = _special_label(name)
            ladder_other.append(rec)
    ladder_other.sort(key=lambda x: (x["order"], x["name"]))
    if ladder or ladder_other:
        bad = [x["name"] for x in list(ladder.values()) + ladder_other if not x["score_check"]]
        checks.append({"ok": not bad, "text": "ladder score_pct = (W + ½D) / games for every opponent" if not bad
                       else f"ladder score_pct inconsistent with W/D/L for: {', '.join(bad)}"})

    # Headline numbers: best_* (early-stopping runs) or final_* (newer runs). Never mixed within a run.
    kind = "best" if best_epoch is not None else "final"
    return {
        "key": spec["key"], "file": spec["file"], "gpu": spec["gpu"], "slot": spec["slot"],
        "title": spec.get("title", spec["key"]),
        "arch": spec["arch"], "notebook": spec["notebook"],
        "model": model, "params": params, "params_approx": params_approx, "dataset": raw.get("dataset"),
        "checkpoint": raw.get("checkpoint_drive_path"),
        "n_train_positions": raw.get("n_train_positions"), "n_val_positions": raw.get("n_val_positions"),
        "bootstrap_unique_positions": raw.get("bootstrap_unique_positions"),
        "best_epoch": best_epoch, "epochs_run": len(hist),
        "hist_key": hist_key, "x_field": x_field, "x_name": x_name,
        "best_val_brier": raw.get("best_val_brier"), "best_val_ece": raw.get("best_val_ece"),
        "best_policy_top1": raw.get("best_policy_top1"), "best_policy_top5": raw.get("best_policy_top5"),
        "final_val_brier": raw.get("final_val_brier"),
        "final_policy_top1": raw.get("final_policy_top1"), "final_policy_top5": raw.get("final_policy_top5"),
        "head_kind": kind,
        "head_val_brier": raw.get(kind + "_val_brier"), "head_val_ece": raw.get("best_val_ece"),
        "head_policy_top1": raw.get(kind + "_policy_top1"), "head_policy_top5": raw.get(kind + "_policy_top5"),
        "policy_peak": policy_peak,
        "search": search, "evals": evals,
        "syzygy_enabled": raw.get("syzygy_enabled") if isinstance(raw.get("syzygy_enabled"), bool) else None,
        "dagger": dagger if isinstance(dagger, dict) else None,
        "dagger_harvested_blunders": raw.get("dagger_harvested_blunders"),
        "zobrist_cache_hit_pct": raw.get("zobrist_cache_hit_pct"),
        "selfplay": selfplay,
        "ladder": {str(k): v for k, v in sorted(ladder.items())}, "ladder_other": ladder_other,
        "history": hist, "checks": checks,
    }


# --------------------------------------------------------------------------- #
# Bot 1: real LLM RL runs
# --------------------------------------------------------------------------- #
_ALIASES = {
    "step": ("step", "rl_step", "iteration", "iter"),
    "first_try_legality_rate": ("first_try_legality_rate", "legality_rate", "first_try_legal_rate"),
    "mean_reward": ("mean_reward", "mean_rl_reward", "reward"),
    "mean_win_prob_loss": ("mean_win_prob_loss", "win_prob_loss", "mean_wpl"),
}
STAGES = (("before_eval", "Before SFT/RL"), ("after_sft_eval", "After SFT"), ("after_eval", "After GRPO"))
STAGE_METRICS = ("first_try_legality_rate", "mean_reward", "mean_win_prob_loss", "mean_latency_ms")


def _pick(row: dict, key: str):
    for alias in _ALIASES[key]:
        if alias in row and row[alias] is not None:
            return float(row[alias])
    return None


def load_bot1_run(spec: dict) -> dict:
    path = _metrics_path(spec["file"])
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = raw if isinstance(raw, list) else raw.get("steps", [])
    meta = raw if isinstance(raw, dict) else {}
    steps = []
    for i, row in enumerate(rows):
        step = _pick(row, "step")
        steps.append({"step": int(step) if step is not None else i,
                      "first_try_legality_rate": _pick(row, "first_try_legality_rate"),
                      "mean_reward": _pick(row, "mean_reward"),
                      "mean_win_prob_loss": _pick(row, "mean_win_prob_loss")})
    if not steps:
        raise ValueError(f"{path.name} contains no RL steps")
    source = meta.get("source", path.name)
    mm = re.search(r"Qwen/([\w.\-]+)", source)
    model = mm.group(1) if mm else "unknown model"
    gpu = next((g for g in ("A100 80GB", "A100", "L4", "T4") if g in source), "unknown GPU")

    stages = []
    for key, name in STAGES:
        ev = meta.get(key)
        stages.append({"key": key, "name": name, "label": ev.get("label") if ev else None,
                       "metrics": {k: (ev.get(k) if ev and _num(ev.get(k)) else None) for k in STAGE_METRICS}
                       if ev else None})

    checks = []
    sft = meta.get("after_sft_eval")
    if sft:
        s0 = steps[0]
        ok = all(_num(sft.get(k)) and s0[k] is not None and abs(sft[k] - s0[k]) < 1e-9
                 for k in ("first_try_legality_rate", "mean_reward"))
        checks.append({"ok": ok, "text": "RL step-0 row equals the post-SFT evaluation (RL starts from the SFT checkpoint)"
                       if ok else "RL step-0 row differs from the post-SFT evaluation"})
    n_null = sum(1 for s in steps if s["mean_win_prob_loss"] is None)
    checks.append({"ok": True, "text": f"{n_null} of {len(steps)} RL steps have no win_prob_loss (no legal move in that "
                                       "batch) — shown as gaps, not zeros"})
    return {
        "key": spec["key"], "file": spec["file"], "slot": spec["slot"], "tag": spec["tag"],
        "model": model, "gpu": gpu, "title": f"{model} · {spec['tag']}",
        "simulated": False, "source": source, "checkpoint": meta.get("checkpoint_drive_path"),
        "illegal_penalty": float(meta.get("illegal_penalty", -1.5)),
        "stages": stages, "steps": steps, "last_step": steps[-1]["step"], "checks": checks,
    }


def simulate_bot1(n_steps: int = 200, moves_per_step: int = 64, seed: int = 7) -> dict:
    """ONLY used when no real Bot 1 metrics file exists. Synthetic policy behaviour,
    rewards from the real llm_bot.compute_rl_reward. Labeled SIMULATED everywhere."""
    from llm_bot import compute_rl_reward
    rng = np.random.default_rng(seed)
    steps = []
    for t in range(n_steps):
        p_legal = 0.97 - 0.42 * math.exp(-t / 45.0)
        mean_loss = 0.06 + 0.20 * math.exp(-t / 70.0)
        legal = rng.random(moves_per_step) < p_legal
        losses = rng.beta(mean_loss * 4.0, (1 - mean_loss) * 4.0, size=moves_per_step)
        rewards = [compute_rl_reward(bool(lg), float(ls) if lg else None) for lg, ls in zip(legal, losses)]
        ll = losses[legal]
        steps.append({"step": t, "first_try_legality_rate": float(legal.mean()), "mean_reward": float(np.mean(rewards)),
                      "mean_win_prob_loss": float(ll.mean()) if ll.size else None})
    return {
        "key": "sim", "file": None, "slot": 0, "tag": "SIMULATED", "model": "synthetic policy", "gpu": "none",
        "title": "Demo / Simulated Bot 1 RL Trajectory", "simulated": True,
        "source": (f"SIMULATED: synthetic policy (seed={seed}, {n_steps} steps x {moves_per_step} moves). Rewards use the "
                   "real llm_bot.compute_rl_reward (illegal = -1.5). NOT real training results."),
        "checkpoint": None, "illegal_penalty": -1.5,
        "stages": [{"key": k, "name": n, "label": None, "metrics": None} for k, n in STAGES],
        "steps": steps, "last_step": steps[-1]["step"], "checks": [],
    }


# --------------------------------------------------------------------------- #
# Optional local MLP starter (CPU, synthetic) -- real run of train_decision_bot.py
# --------------------------------------------------------------------------- #
SAMPLE_POSITIONS = [
    ("Starting position", None,
     "Symmetric opening: material is level, so the baseline ties every move at 0.5."),
    ("Hanging queen (Black to move)", "4k3/8/4p3/3Q4/8/8/8/4K3 b - - 0 1",
     "Tactical check: e6xd5 captures an undefended White queen."),
    ("Scandinavian: free pawn on d5", "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2",
     "White can win a pawn with e4xd5."),
    ("Italian game (Black to move)", "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
     "Quiet development position with no immediate material swing."),
]


def reliability_bins(preds: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Bin rule identical to decision_bot.expected_calibration_error."""
    out = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (preds >= lo) & (preds < hi)
        if b == n_bins - 1:
            mask |= preds == 1.0
        n = int(mask.sum())
        out.append({"lo": lo, "hi": hi, "count": n,
                    "mean_pred": float(preds[mask].mean()) if n else None,
                    "mean_target": float(targets[mask].mean()) if n else None})
    return out


def run_local_mlp(num_games: int, epochs: int, seed: int, crosscheck: bool) -> dict:
    import chess
    from decision_bot import DecisionChessBot, expected_calibration_error, material_baseline_scorer
    from train_decision_bot import (CalibratedMLP, generate_synthetic_games, split_games_train_val,
                                    train_with_early_stopping)

    def instrumented_training(x_train, y_train, x_val, y_val, epochs=30, batch_size=64, lr=0.08, patience=5, seed=42):
        """Same algorithm, seeds and RNG call order as train_with_early_stopping, plus logging."""
        model = CalibratedMLP(input_dim=x_train.shape[1], hidden_dim=64, seed=seed)
        rng = np.random.default_rng(seed)
        best_val_loss, best_epoch, best_state, stale, history, stopped = float("inf"), 0, model.state_dict(), 0, [], None
        for epoch in range(1, epochs + 1):
            perm = rng.permutation(x_train.shape[0])
            for start in range(0, x_train.shape[0], batch_size):
                idx = perm[start: start + batch_size]
                model.train_step(x_train[idx], y_train[idx], lr=lr)
            tp, vp = model.predict(x_train), model.predict(x_val)
            tb, vb = float(np.mean((tp - y_train) ** 2)), float(np.mean((vp - y_val) ** 2))
            if vb < best_val_loss - 1e-5:
                best_val_loss, best_epoch, best_state, stale = vb, epoch, model.state_dict(), 0
            else:
                stale += 1
            history.append({"epoch": epoch, "train_brier": tb, "val_brier": vb,
                            "val_ece": float(expected_calibration_error(vp.tolist(), y_val.tolist())),
                            "train_ece": float(expected_calibration_error(tp.tolist(), y_train.tolist())),
                            "reliability": reliability_bins(vp, y_val), "is_best_so_far": best_epoch == epoch})
            if stale >= patience:
                stopped = epoch
                break
        model.load_state_dict(best_state)
        return model, best_epoch, best_val_loss, history, stopped

    def board_cells(board):
        return [[(p.symbol() if (p := board.piece_at(chess.square(f, r))) else "") for f in range(8)]
                for r in range(7, -1, -1)]

    def sample_move_comparisons(model, top_k=8):
        trained_bot = DecisionChessBot("trained-mlp", model.score_board)
        baseline_bot = DecisionChessBot("material-baseline", material_baseline_scorer)
        out = []
        for title, fen, note in SAMPLE_POSITIONS:
            board = chess.Board(fen or chess.STARTING_FEN)
            r_tr, r_bl = trained_bot.choose_move(board), baseline_bot.choose_move(board)
            shown = sorted(r_tr.move_probs, key=lambda u: -r_tr.move_probs[u])[:top_k]
            if r_bl.chosen_uci not in shown:
                shown.append(r_bl.chosen_uci)
            moves = []
            for uci in shown:
                mv = chess.Move.from_uci(uci)
                moves.append({"uci": uci, "san": board.san(mv), "from": chess.square_name(mv.from_square),
                              "to": chess.square_name(mv.to_square), "trained": r_tr.move_probs[uci],
                              "baseline": r_bl.move_probs[uci]})
            out.append({"title": title, "fen": board.fen(), "note": note,
                        "side_to_move": "White" if board.turn == chess.WHITE else "Black",
                        "cells": board_cells(board), "n_legal": len(r_tr.move_probs),
                        "trained_choice": r_tr.chosen_uci, "baseline_choice": r_bl.chosen_uci, "moves": moves})
        return out

    print(f"[Local MLP] Generating {num_games} noisy synthetic games (seed={seed})...")
    games = generate_synthetic_games(num_games=num_games, label_fn=material_baseline_scorer, seed=seed)
    x_tr, y_tr, x_va, y_va = split_games_train_val(games, val_fraction=0.2, seed=seed)
    model, best_epoch, best_loss, history, stopped = instrumented_training(x_tr, y_tr, x_va, y_va, epochs=epochs, seed=seed)
    print(f"[Local MLP] {len(history)} epochs, best epoch {best_epoch}, best val_brier={best_loss:.5f}")

    cc = {"performed": False}
    if crosscheck:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ref_model, ref_epoch, ref_loss = train_with_early_stopping(x_tr, y_tr, x_va, y_va, epochs=epochs, seed=seed)
        wm = all(np.allclose(model.state_dict()[k], ref_model.state_dict()[k], atol=1e-6) for k in ("w1", "b1", "w2", "b2"))
        ok = ref_epoch == best_epoch and abs(ref_loss - best_loss) < 1e-9 and wm
        cc = {"performed": True, "match": bool(ok), "reference_best_epoch": ref_epoch,
              "reference_best_val_brier": ref_loss, "weights_match": bool(wm),
              "reference_log": buf.getvalue().strip().splitlines()}
        print(f"[Local MLP] Cross-check vs train_with_early_stopping(): {'MATCH' if ok else 'MISMATCH'}")
        if not ok:
            raise RuntimeError("Instrumented training diverged from train_with_early_stopping(); refusing to publish.")

    best_row = history[best_epoch - 1]
    n_val_games = max(1, int(len(games) * 0.2))
    return {
        "config": {"num_games": num_games, "max_epochs": epochs, "seed": seed, "lr": 0.08, "patience": 5,
                   "hidden_dim": 64, "input_dim": int(x_tr.shape[1])},
        "n_train": int(len(x_tr)), "n_val": int(len(x_va)),
        "n_train_games": int(len(games) - n_val_games), "n_val_games": int(n_val_games),
        "history": history, "best_epoch": best_epoch, "best_val_brier": best_loss,
        "best_val_ece": best_row["val_ece"], "stopped_epoch": stopped, "crosscheck": cc,
        "samples": sample_move_comparisons(model),
    }


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
def _clean(obj):
    """Replace NaN/inf with None so the embedded JSON is valid."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    return obj


def render_html(payload: dict) -> str:
    data = json.dumps(_clean(payload), separators=(",", ":"), ensure_ascii=False)
    data = data.replace("</", "<\\/").replace("<!--", "<\\!--")
    return HTML_TEMPLATE.replace("__DATA__", data)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "docs" / "training_dashboard.html")
    ap.add_argument("--skip-local-mlp", action="store_true", help="omit the optional local CPU MLP starter tab")
    ap.add_argument("--games", type=int, default=60, help="local MLP: synthetic games (train_decision_bot default: 60)")
    ap.add_argument("--epochs", type=int, default=25, help="local MLP: max epochs (train_decision_bot default: 25)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-crosscheck", action="store_true", help="local MLP: skip re-running train_with_early_stopping")
    args = ap.parse_args(argv)

    missing = []
    bot2_runs = []
    n_pass = n_info = n_fail = 0
    for spec in BOT2_REGISTRY:
        if not _metrics_path(spec["file"]).exists():
            missing.append(spec["file"])
            print(f"[Bot 2] {spec['key']}: {spec['file']} not found -> skipped (not imputed)")
            continue
        run = load_bot2_run(spec)
        bot2_runs.append(run)
        bad = [c["text"] for c in run["checks"] if not c["ok"]]
        n_fail += len(bad)
        n_pass += sum(1 for c in run["checks"] if c["ok"] and not c.get("info"))
        n_info += sum(1 for c in run["checks"] if c.get("info"))
        where = (f"best epoch {run['best_epoch']}/{run['epochs_run']}" if run["head_kind"] == "best"
                 else f"final after {run['epochs_run']} {run['x_field']}s ({run['hist_key']})")
        hb = run["head_val_brier"]
        print(f"[Bot 2] {run['key']} {run['gpu']:>4} | {run['params'] or 0:>11,} params{'~' if run['params_approx'] else ' '}| "
              f"{where} | {run['head_kind']} val_brier {hb if hb is None else f'{hb:.5f}'} | "
              f"ladder levels {list(run['ladder'])} + {[x['name'] for x in run['ladder_other']]} | "
              f"checks {'OK' if not bad else 'FAIL: ' + '; '.join(bad)}")

    bot1_runs = []
    for spec in BOT1_REGISTRY:
        if not _metrics_path(spec["file"]).exists():
            missing.append(spec["file"])
            print(f"[Bot 1] {spec['key']}: {spec['file']} not found -> skipped")
            continue
        run = load_bot1_run(spec)
        bot1_runs.append(run)
        n_fail += sum(1 for c in run["checks"] if not c["ok"])
        n_pass += sum(1 for c in run["checks"] if c["ok"])
        print(f"[Bot 1] {run['key']}: {run['title']} | {run['gpu']} | {len(run['steps'])} RL step rows "
              f"(0..{run['last_step']}) from {run['file']}")
    if not bot1_runs:
        bot1_runs.append(simulate_bot1())
        print("[Bot 1] no real metrics files found -> DEMO / SIMULATED trajectory (clearly labeled)")

    local = None
    if not args.skip_local_mlp:
        local = run_local_mlp(args.games, args.epochs, args.seed, crosscheck=not args.no_crosscheck)

    payload = {
        "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "bot2_runs": bot2_runs, "bot2_default": BOT2_DEFAULT,
        "bot1_runs": bot1_runs, "bot1_default": BOT1_DEFAULT,
        "local_mlp": local, "missing_files": missing,
    }
    args.out.write_text(render_html(payload), encoding="utf-8")
    print(f"Wrote {args.out.name} ({args.out.stat().st_size / 1024:.1f} KB)")
    print(f"Consistency checks: {n_pass} passed, {n_info} informational, {n_fail} failed")
    return 0 if n_fail == 0 else 2


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Chess Arena - Training Dashboard</title>
<style>
:root {
  color-scheme: light;
  --page: #f9f9f9; --surface: #ffffff; --ink: #191919; --ink-2: #666666;
  --grid: #e7e7e7; --axis: #c2c2c2; --border: rgba(11,11,11,0.10);
  --s1: #257de0; --s2: #f47230; --s3: #00b894; --s4: #f2a600;
  --s5: #ee7fac; --s6: #008a17; --s7: #6a4ce2;
  --o1: #84b9f3; --o2: #257de0; --o3: #0f4a96;
  --win: #2370cd; --draw: #c2c2c2; --loss: #ec4647;
  --good: #0aac23; --critical: #dc3c3d; --up: #006c10; --down: #c42b2c;
  --sq-light: #eef1f5; --sq-dark: #b7c3d3; --hi: rgba(37,125,224,0.35);
  --sim-bg: #fff4e0; --sim-ink: #7a4a00; --sim-line: #f2a600;
  --accent-bg: #eef5fd;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --page: #0b0b0b; --surface: #191919; --ink: #efefef; --ink-2: #9c9c9c;
    --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
    --s1: #338ced; --s2: #e76624; --s3: #00a888; --s4: #d28e05;
    --s5: #e24d8b; --s6: #0aac23; --s7: #9887ef;
    --o1: #1757ac; --o2: #338ced; --o3: #9dc8f7;
    --win: #338ced; --draw: #5a5a5a; --loss: #eb6263;
    --up: #53c556; --down: #eb6263;
    --sq-light: #3a3f47; --sq-dark: #262a30; --hi: rgba(51,140,237,0.45);
    --sim-bg: #2e2208; --sim-ink: #f6c56a; --sim-line: #d28e05;
    --accent-bg: #14202e;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0b0b0b; --surface: #191919; --ink: #efefef; --ink-2: #9c9c9c;
  --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
  --s1: #338ced; --s2: #e76624; --s3: #00a888; --s4: #d28e05;
  --s5: #e24d8b; --s6: #0aac23; --s7: #9887ef;
  --o1: #1757ac; --o2: #338ced; --o3: #9dc8f7;
  --win: #338ced; --draw: #5a5a5a; --loss: #eb6263;
  --up: #53c556; --down: #eb6263;
  --sq-light: #3a3f47; --sq-dark: #262a30; --hi: rgba(51,140,237,0.45);
  --sim-bg: #2e2208; --sim-ink: #f6c56a; --sim-line: #d28e05;
  --accent-bg: #14202e;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink);
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
code { font-size: 12px; }
header { padding: 20px 28px 8px; display: flex; flex-wrap: wrap; gap: 12px; align-items: baseline; }
header h1 { font-size: 20px; margin: 0; font-weight: 650; }
header .meta { color: var(--ink-2); font-size: 12px; }
header .spacer { flex: 1; }
nav { padding: 0 28px; display: flex; gap: 4px; border-bottom: 1px solid var(--border); flex-wrap: wrap; }
button { font: inherit; color: var(--ink); background: var(--surface); border: 1px solid var(--border);
  border-radius: 6px; padding: 5px 10px; cursor: pointer; }
button:hover { background: var(--grid); }
nav button { border: none; border-bottom: 2px solid transparent; border-radius: 0; background: none; padding: 10px 14px; color: var(--ink-2); }
nav button[aria-selected="true"] { color: var(--ink); border-bottom-color: var(--ink); font-weight: 600; }
main { padding: 20px 28px 40px; max-width: 1360px; }
.tab { display: none; } .tab.active { display: block; }
h3.section { font-size: 13px; text-transform: uppercase; letter-spacing: .06em; color: var(--ink-2); margin: 26px 0 10px; font-weight: 650; }
h3.section:first-child { margin-top: 0; }
.grid { display: grid; gap: 16px; grid-template-columns: repeat(auto-fit, minmax(440px, 1fr)); }
.grid.g4 { grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 16px; position: relative; min-width: 0; }
.card + .card, .card + .grid, .grid + .card, .grid + .grid { margin-top: 16px; }
.card h2 { font-size: 15px; margin: 0 0 2px; font-weight: 600; padding-right: 70px; }
.card .sub { color: var(--ink-2); font-size: 12px; margin-bottom: 8px; }
.tiles { display: grid; gap: 12px; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); margin-bottom: 16px; }
.tile { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
.tile.hero { background: linear-gradient(180deg, var(--accent-bg), var(--surface)); }
.tile .k { color: var(--ink-2); font-size: 12px; }
.tile .v { font-size: 24px; font-weight: 600; margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.tile .v.na { color: var(--ink-2); font-size: 15px; font-weight: 500; padding: 6px 0; }
.tile .d { color: var(--ink-2); font-size: 11px; }
.legend { display: flex; gap: 14px; flex-wrap: wrap; font-size: 12px; color: var(--ink-2); margin: 2px 0 4px; }
.legend i { display: inline-block; width: 14px; height: 3px; border-radius: 2px; vertical-align: middle; margin-right: 6px; }
.legend i.sq { width: 10px; height: 10px; border-radius: 3px; }
.legend i.dot { width: 9px; height: 9px; border-radius: 50%; }
.legend i.dash { background: none !important; border-top: 2px dashed var(--ink-2); height: 0; }
.legend i.hatch { width: 10px; height: 10px; border-radius: 2px; border: 1px solid var(--axis);
  background: repeating-linear-gradient(45deg, var(--axis) 0 1.5px, transparent 1.5px 4px); }
svg { display: block; width: 100%; height: auto; overflow: visible; }
svg text { fill: var(--ink-2); font-size: 11px; font-variant-numeric: tabular-nums; }
svg .ink { fill: var(--ink); }
svg .lbl-strong { fill: var(--ink); font-weight: 600; }
.tooltip { position: fixed; pointer-events: none; z-index: 10; background: var(--surface); color: var(--ink);
  border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 12px;
  box-shadow: 0 4px 16px rgba(0,0,0,0.15); display: none; min-width: 150px; max-width: 340px; }
.tooltip .t { font-weight: 600; margin-bottom: 4px; }
.tooltip .r { display: flex; justify-content: space-between; gap: 14px; }
.tooltip .r span:first-child::before { content: ""; display: inline-block; width: 8px; height: 8px; border-radius: 50%;
  background: var(--c, transparent); margin-right: 6px; }
.tooltip .note { margin-top: 4px; }
.tbl-toggle { position: absolute; top: 12px; right: 12px; font-size: 11px; padding: 3px 8px; }
table { border-collapse: collapse; width: 100%; font-size: 12px; font-variant-numeric: tabular-nums; margin-top: 8px; }
th, td { text-align: right; padding: 4px 8px; border-bottom: 1px solid var(--grid); }
th:first-child, td:first-child { text-align: left; }
th { color: var(--ink-2); font-weight: 600; position: sticky; top: 0; background: var(--surface); }
.tblwrap { max-height: 280px; overflow: auto; display: none; }
.tblwrap.show { display: block; }
.lbwrap { overflow-x: auto; }
table.lb { font-size: 12.5px; margin-top: 4px; }
table.lb th { position: static; white-space: nowrap; vertical-align: bottom; }
table.lb td { vertical-align: top; }
table.lb td.l, table.lb th.l { text-align: left; }
table.lb tr.flag td { background: var(--accent-bg); }
table.lb .small { color: var(--ink-2); font-size: 11px; }
table.lb td.nw .small { white-space: nowrap; }
#chLadder { overflow-x: auto; padding-bottom: 4px; }
#chLadder svg { min-width: 900px; }
.badge.info { color: var(--ink-2); }
.badgerow { display: flex; gap: 8px; flex-wrap: wrap; margin: 4px 0 10px; }
.badgerow .badge { font-size: 12px; padding: 3px 10px; }
.ladderstrip { display: grid; gap: 10px; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); }
.lrung { border: 1px solid var(--border); border-radius: 10px; padding: 9px 12px; background: var(--surface); }
.lrung.special { border-style: dashed; }
.lrung .k { font-size: 12px; color: var(--ink-2); }
.lrung .v { font-size: 20px; font-weight: 650; font-variant-numeric: tabular-nums; }
.lrung .wdl { font-size: 12px; font-variant-numeric: tabular-nums; }
.lrung .bar { display: flex; height: 6px; border-radius: 3px; overflow: hidden; margin-top: 6px; gap: 2px; background: var(--surface); }
.lrung .bar span { display: block; }
.stripgroup { font-size: 11px; color: var(--ink-2); text-transform: uppercase; letter-spacing: .05em; margin: 10px 0 6px; font-weight: 600; }
.stripgroup:first-child { margin-top: 0; }
.hidden { display: none !important; }
table.lb .best { font-weight: 700; }
.chip { display: inline-flex; align-items: center; gap: 6px; font-weight: 600; white-space: nowrap; }
.chip i { width: 10px; height: 10px; border-radius: 50%; background: var(--c); display: inline-block; flex: none; }
.note { color: var(--ink-2); font-size: 12px; }
.caveat { color: var(--ink-2); font-size: 12px; border-left: 3px solid var(--axis); padding: 2px 0 2px 10px; margin-top: 10px; }
.badge { display: inline-block; font-size: 11px; font-weight: 600; padding: 1px 8px; border-radius: 999px; border: 1px solid currentColor; white-space: nowrap; }
.badge.ok { color: var(--good); } .badge.bad { color: var(--critical); } .badge.sim { color: var(--sim-ink); background: var(--sim-bg); }
.badge.muted { color: var(--ink-2); }
.sim-banner { border: 2px solid var(--sim-line); color: var(--sim-ink); border-radius: 10px; padding: 12px 16px; margin-bottom: 16px;
  background: repeating-linear-gradient(135deg, var(--sim-bg) 0 14px, transparent 14px 22px), var(--surface); }
.sep-banner { border: 1px dashed var(--axis); border-radius: 10px; padding: 10px 14px; margin-bottom: 16px; color: var(--ink-2); font-size: 13px; }
.row { display: flex; gap: 16px; flex-wrap: wrap; align-items: flex-start; }
.board { width: 300px; flex: none; }
.board text.pc { font-size: 30px; fill: var(--ink); font-family: "Segoe UI Symbol", "DejaVu Sans", "Noto Sans Symbols2", serif; dominant-baseline: central; text-anchor: middle; }
.board text.pc.w { fill: #ffffff; stroke: #191919; stroke-width: 0.9px; paint-order: stroke; }
.board text.pc.b { fill: #191919; stroke: #ffffff; stroke-width: 0.6px; paint-order: stroke; }
.bars { flex: 1; min-width: 340px; }
select, input[type=range] { font: inherit; color: var(--ink); background: var(--surface); border: 1px solid var(--border); border-radius: 6px; padding: 4px 6px; }
.controls { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; margin: 4px 0 8px; font-size: 12px; color: var(--ink-2); }
.seg { display: inline-flex; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; flex-wrap: wrap; }
.seg button { border: none; border-radius: 0; border-right: 1px solid var(--border); background: var(--surface); padding: 7px 12px; color: var(--ink-2); display: inline-flex; gap: 7px; align-items: center; }
.seg button:last-child { border-right: none; }
.seg button[aria-pressed="true"] { background: var(--accent-bg); color: var(--ink); font-weight: 600; box-shadow: inset 0 -2px 0 var(--c, var(--ink)); }
.seg button i { width: 9px; height: 9px; border-radius: 50%; background: var(--c); display: inline-block; }
.selector-bar { display: flex; gap: 14px; align-items: center; flex-wrap: wrap; margin-bottom: 14px; }
.selector-bar .lab { font-size: 12px; color: var(--ink-2); }
.runinfo { display: grid; grid-template-columns: max-content 1fr; gap: 3px 14px; font-size: 12.5px; }
.runinfo dt { color: var(--ink-2); } .runinfo dd { margin: 0; word-break: break-word; }
ul.checks { list-style: none; padding: 0; margin: 6px 0 0; font-size: 12px; }
ul.checks li { margin: 3px 0; display: flex; gap: 8px; align-items: baseline; }
.stagegrid { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 12px; }
.stagecard { border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; background: var(--surface); }
.stagecard .k { font-size: 12px; color: var(--ink-2); margin-bottom: 6px; font-weight: 600; }
.stagerow { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 6px; }
.stage { border-radius: 8px; padding: 6px 8px; background: var(--page); }
.stage .n { font-size: 11px; color: var(--ink-2); }
.stage .v { font-size: 17px; font-weight: 600; white-space: nowrap; }
.stage .v.na { font-size: 13px; color: var(--ink-2); font-weight: 500; padding: 4px 0; }
.delta { font-size: 11px; font-weight: 600; white-space: nowrap; }
.delta.up { color: var(--up); } .delta.down { color: var(--down); } .delta.flat { color: var(--ink-2); }
.empty { color: var(--ink-2); font-size: 13px; border: 1px dashed var(--axis); border-radius: 8px; padding: 30px 16px; text-align: center; }
pre.log { background: var(--page); border: 1px solid var(--border); border-radius: 6px; padding: 8px; font-size: 11px; overflow-x: auto; color: var(--ink-2); }
details summary { cursor: pointer; color: var(--ink-2); font-size: 12px; }
@media (forced-colors: active) { .seg button[aria-pressed="true"] { outline: 2px solid; } }
</style>
</head>
<body>
<header>
  <h1>Two-Bot Chess Arena &middot; Training Dashboard</h1>
  <span class="meta" id="meta"></span>
  <span class="spacer"></span>
  <button id="themeBtn" type="button" aria-label="Toggle light/dark theme">Toggle theme</button>
</header>
<nav role="tablist">
  <button role="tab" aria-selected="true" data-tab="overview">Overview &amp; Scaling Leaderboard</button>
  <button role="tab" aria-selected="false" data-tab="bot2">Bot 2 &middot; Real GPU Models</button>
  <button role="tab" aria-selected="false" data-tab="bot1">Bot 1 &middot; LLM RL</button>
  <button role="tab" aria-selected="false" data-tab="local" id="localTabBtn">Local MLP starter (CPU, synthetic)</button>
</nav>
<main>
  <!-- ================= OVERVIEW ================= -->
  <section class="tab active" id="tab-overview">
    <div id="missingBanner"></div>
    <div class="tiles" id="heroTiles"></div>
    <div class="card hidden" id="flagLadderCard"><h2 id="flagLadderTitle">Flagship Stockfish ladder</h2>
      <div class="sub" id="flagLadderSub"></div>
      <div id="flagLadder"></div>
    </div>

    <h3 class="section">Bot 2 &middot; calibrated policy/value network evolution</h3>
    <div class="card" id="lb2Card"><h2>Bot 2 scaling leaderboard</h2>
      <div class="sub">All real GPU runs, read verbatim from their metrics files. For v0–v3, Brier / ECE / Top-1 / Top-5 are at the early-stopping <b>best</b> epoch; runs that log <code>final_*</code> fields instead (v4, v8, v9) show those, tagged <b>final</b>. Brier / ECE: lower is better; Top-1 / Top-5: higher is better. ★ = best among versions that logged the metric.</div>
      <div class="lbwrap" id="lb2"></div>
      <div class="caveat" id="lb2Caveat"></div>
    </div>
    <div class="grid">
      <div class="card" id="scaleCard"><h2>Parameters vs validation Brier (best or final)</h2>
        <div class="sub" id="scaleSub">Each point is one real run (log-scale x). Dashed path follows release order. Lower is better.</div>
        <div id="chScale"></div></div>
      <div class="card" id="ovBrierCard"><h2>Validation Brier per epoch / chunk, Bot 2 versions</h2>
        <div class="sub">Held-out Brier for every logged epoch (v0–v4) or training chunk (v8, v9). Epochs and chunks are different units, so they are never drawn on one axis. Ringed dot = best checkpoint (epoch runs) or final row (chunk runs).</div>
        <div class="controls"><span>Show</span><div class="seg" id="ovBrierMode" role="group" aria-label="Versions shown"></div></div>
        <div class="legend" id="lgOvBrier"></div>
        <div id="chOvBrier"></div></div>
    </div>
    <div class="grid g4" id="smallMultiples"></div>

    <div class="card" id="ladderCard" style="margin-top:16px"><h2>Stockfish Elo ladder</h2>
      <div class="sub" id="ladderSub"></div>
      <div class="controls"><span>Versions</span><div class="seg" id="ladderRuns" role="group" aria-label="Ladder versions"></div></div>
      <div class="controls"><span>View</span>
        <div class="seg" id="ladderMode" role="group" aria-label="Ladder view">
          <button type="button" data-mode="score" aria-pressed="true">Score %</button>
          <button type="button" data-mode="wdl" aria-pressed="false">Win / Draw / Loss</button>
        </div></div>
      <div class="legend" id="lgLadder"></div>
      <div id="chLadder"></div>
      <div class="caveat" id="ladderCaveat"></div>
    </div>

    <h3 class="section">Bot 1 &middot; LLM + RL move generator evolution</h3>
    <div class="card" id="lb1Card"><h2>Bot 1 run leaderboard</h2>
      <div class="sub">Held-out evaluation at three stages: base model → after SFT warm-start → after GRPO. Legality and reward: higher is better. Win-prob loss: lower is better (measured over legal moves only).</div>
      <div class="lbwrap" id="lb1"></div>
    </div>
    <div class="grid">
      <div class="card" id="ovStageCard"><h2>First-try legality by training stage</h2>
        <div class="sub">Share of moves legal on the first attempt in each run's held-out evaluation.</div>
        <div class="legend" id="lgOvStage"></div>
        <div id="chOvStage"></div></div>
      <div class="card" id="ovRlCard"><h2>GRPO first-try legality, all runs (EMA 0.9)</h2>
        <div class="sub">Per-step batch legality smoothed with an exponential moving average; step 0 = post-SFT checkpoint.</div>
        <div class="legend" id="lgOvRl"></div>
        <div id="chOvRl"></div></div>
    </div>
  </section>

  <!-- ================= BOT 2 ================= -->
  <section class="tab" id="tab-bot2">
    <div class="selector-bar"><span class="lab">Model version</span><div class="seg" id="b2Sel" role="group" aria-label="Bot 2 version"></div></div>
    <div class="tiles" id="b2Tiles"></div>
    <div class="card hidden" id="b2LadderCard"><h2 id="b2LadderTitle">Stockfish ladder</h2>
      <div class="sub">Every opponent in this run's <code>stockfish_elo_ladder</code>, verbatim (W / D / L, score = (W + ½D) / games). Dashed boxes = non-Elo opponents.</div>
      <div id="b2Ladder"></div></div>
    <div class="card hidden" id="b2PipeCard"><h2>Pipeline stages: DAgger &middot; Self-Play RL &middot; search</h2>
      <div class="sub">Shown only for fields present in this run's metrics file.</div>
      <div class="badgerow" id="b2PipeBadges"></div>
      <div class="grid" id="b2PipeBody"></div></div>
    <div class="grid">
      <div class="card" id="b2InfoCard"><h2 id="b2InfoTitle">Run details</h2><div id="b2Info"></div></div>
      <div class="card" id="b2EvalCard"><h2>Evaluation &amp; search</h2><div class="sub">Scalar evaluation fields exactly as logged in this run's metrics file.</div><div id="b2Eval"></div></div>
    </div>
    <div class="grid">
      <div class="card" id="b2LossCard"><h2 id="b2LossTitle">Brier loss per epoch</h2>
        <div class="sub" id="b2LossSub">Train vs held-out validation. Lower is better. Click the chart to load that epoch's reliability diagram.</div>
        <div class="controls hidden" id="b2EmaCtl"><label><input type="checkbox" id="b2EmaToggle" checked> Overlay raw (non-EMA) val_brier</label></div>
        <div class="legend" id="b2LossLg"></div>
        <div id="b2Loss"></div></div>
      <div class="card" id="b2EceCard"><h2 id="b2EceTitle">Calibration error (ECE) per epoch</h2>
        <div class="sub">10-bin expected calibration error. Lower is better.</div>
        <div class="legend" id="b2EceLg"></div>
        <div id="b2Ece"></div></div>
      <div class="card" id="b2PolCard"><h2 id="b2PolTitle">Policy accuracy per epoch</h2>
        <div class="sub">Share of validation positions where the target move is the policy's #1 / in its top 5. Higher is better.</div>
        <div class="legend" id="b2PolLg"></div>
        <div id="b2Pol"></div></div>
      <div class="card" id="b2RelCard"><h2>Reliability diagram (validation)</h2>
        <div class="sub">Mean predicted value vs mean target per 10-bin bucket. Dashed diagonal = perfect calibration.</div>
        <div id="b2Rel"></div></div>
    </div>
  </section>

  <!-- ================= BOT 1 ================= -->
  <section class="tab" id="tab-bot1">
    <div class="selector-bar"><span class="lab">Run</span><div class="seg" id="b1Sel" role="group" aria-label="Bot 1 run"></div></div>
    <div id="b1Banner"></div>
    <div class="card" id="b1StageCard"><h2>Before / After SFT / After GRPO</h2>
      <div class="sub" id="b1StageSub"></div>
      <div class="stagegrid" id="b1Stages"></div>
      <div class="caveat">Win-prob loss is averaged over <b>legal moves only</b>, so when legality changes between stages it is measured on a different subset of moves; read it together with legality.</div>
    </div>
    <div class="grid">
      <div class="card" id="b1LegalCard"><h2>First-try legality rate</h2>
        <div class="sub">Fraction of the step's sampled moves that were legal on the first attempt. Higher is better.</div>
        <div class="legend" id="b1LegalLg"></div><div id="b1Legal"></div></div>
      <div class="card" id="b1RewardCard"><h2>Mean RL reward</h2>
        <div class="sub">compute_rl_reward: legal move = &minus;win_prob_loss in [&minus;1, 0]; illegal = penalty line. Higher is better.</div>
        <div class="legend" id="b1RewardLg"></div><div id="b1Reward"></div></div>
      <div class="card" id="b1WplCard"><h2>Mean win_prob_loss (legal moves)</h2>
        <div class="sub">Stockfish-graded win-probability drop of legal moves. Lower is better. Gaps = steps with no legal move.</div>
        <div class="legend" id="b1WplLg"></div><div id="b1Wpl"></div></div>
      <div class="card" id="b1SrcCard"><h2>Data source &amp; integrity</h2><div id="b1Src"></div></div>
    </div>
  </section>

  <!-- ================= LOCAL MLP ================= -->
  <section class="tab" id="tab-local">
    <div class="sep-banner"><b>Separate from the GPU runs.</b> This tab is the small CPU starter model from <code>train_decision_bot.py</code> (input → 64 → 1 MLP) trained on <i>synthetic</i> games labeled by the material baseline. It is re-run by this script at generation time and is not one of the Bot 2 GPU versions.</div>
    <div id="localBody"></div>
  </section>
</main>
<div class="tooltip" id="tip"></div>

<script id="payload" type="application/json">__DATA__</script>
<script>
(function () {
"use strict";
const D = JSON.parse(document.getElementById("payload").textContent);
const NS = "http://www.w3.org/2000/svg";
const tip = document.getElementById("tip");
const f2 = v => v == null ? "—" : v.toFixed(2);
const f3 = v => v == null ? "—" : v.toFixed(3);
const f4 = v => v == null ? "—" : v.toFixed(4);
const pct = v => v == null ? "—" : (v * 100).toFixed(1) + "%";
const ms = v => v == null ? "—" : (v >= 100 ? v.toFixed(0) : v.toFixed(1)) + " ms";
const pctraw = v => v == null ? "—" : v.toFixed(1) + "%";
const int = v => v == null ? "—" : Math.round(v).toLocaleString("en-US");
const FMT = {pct, f4, ms, f3, pctraw, int};
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const SLOT = ["var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)", "var(--s5)", "var(--s6)", "var(--s7)"];
const fmtParams = p => p == null ? "—" : (p / 1e6).toPrecision(4).replace(/\.?0+$/, "") + "M";
const paramsOf = r => r.params == null ? "—" : (r.params_approx ? "≈" : "") + fmtParams(r.params);
const paramsLong = r => r.params == null ? "" : r.params_approx ? "≈ from model string" : r.params.toLocaleString("en-US");
const wdlText = x => `${x.W}W ${x.D}D ${x.L}L`;
let uid = 0;

function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) if (attrs[k] != null) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function txt(parent, attrs, s) { const t = el("text", attrs, parent); t.textContent = s; return t; }
function niceTicks(lo, hi, n) {
  const span = hi - lo || 1, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const err = step0 / mag, step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag;
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(+v.toFixed(10));
  return out;
}
function showTip(evt, html) {
  tip.innerHTML = html; tip.style.display = "block";
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let x = evt.clientX + 14, y = evt.clientY + 14;
  if (x + w > innerWidth - 8) x = evt.clientX - w - 14;
  if (y + h > innerHeight - 8) y = evt.clientY - h - 14;
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
function hideTip() { tip.style.display = "none"; }
function tipRow(label, val, color) { return `<div class="r" style="--c:${color || "transparent"}"><span>${esc(label)}</span><b>${val}</b></div>`; }
function hover(node, htmlFn) { node.addEventListener("mousemove", e => showTip(e, htmlFn())); node.addEventListener("mouseleave", hideTip); }
function hatchDef(svg) {
  const id = "hatch" + (++uid), defs = el("defs", {}, svg);
  const p = el("pattern", {id, width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)"}, defs);
  el("line", {x1: 0, y1: 0, x2: 0, y2: 6, stroke: "var(--axis)", "stroke-width": 2}, p);
  return `url(#${id})`;
}
// rounded-top bar (4px data end, anchored to baseline)
function vbar(svg, x, w, yTop, yBase, fill, attrs) {
  const h = yBase - yTop; if (h <= 0) return null;
  const r = Math.min(4, w / 2, h);
  return el("path", Object.assign({d: `M${x},${yBase}V${yTop + r}q0,-${r} ${r},-${r}H${x + w - r}q${r},0 ${r},${r}V${yBase}Z`, fill}, attrs || {}), svg);
}
function hbarPath(svg, x, y, w, h, fill) {
  if (w <= 0) return null; const r = Math.min(4, w, h / 2);
  return el("path", {d: `M${x},${y}H${x + w - r}q${r},0 ${r},${r}V${y + h - r}q0,${r} -${r},${r}H${x}Z`, fill}, svg);
}

// Table-view toggle (accessibility: every chart has a data table)
function addTable(card, headers, rows, key) {
  key = key || "t";
  card.querySelectorAll(`[data-tbl="${key}"]`).forEach(n => n.remove());
  const btn = document.createElement("button"); btn.className = "tbl-toggle"; btn.type = "button"; btn.textContent = "Table"; btn.dataset.tbl = key;
  const wrap = document.createElement("div"); wrap.className = "tblwrap"; wrap.dataset.tbl = key;
  wrap.innerHTML = "<table><thead><tr>" + headers.map(h => `<th>${esc(h)}</th>`).join("") + "</tr></thead><tbody>" +
    rows.map(r => "<tr>" + r.map(c => `<td>${esc(c)}</td>`).join("") + "</tr>").join("") + "</tbody></table>";
  btn.onclick = () => { wrap.classList.toggle("show"); btn.textContent = wrap.classList.contains("show") ? "Hide table" : "Table"; };
  card.appendChild(btn); card.appendChild(wrap);
}

/* Line chart with crosshair tooltip.
   opts: {series:[{name,color,values:[{x,y}],width,opacity,label,markers}], yDomain, yFmt, xLabel, yLabel,
          refY:[{y,label,color}], refX:[{x,label}], watermark, endLabels, onClickX, xName, extraTip, height} */
function lineChart(host, opts) {
  host.innerHTML = "";
  const ys = opts.series.flatMap(s => s.values.filter(v => v.y != null).map(v => v.y));
  if (!ys.length) { host.innerHTML = `<div class="empty">${esc(opts.emptyText || "No data logged.")}</div>`; return; }
  const W = 560, H = opts.height || 250, m = {l: 54, r: opts.endLabels ? 84 : 16, t: 12, b: 36};
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const svg = el("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.aria || ""}, host);
  const xs = opts.series.flatMap(s => s.values.map(v => v.x));
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  let [y0, y1] = opts.yDomain || [Math.min(...ys), Math.max(...ys)];
  if (!opts.yDomain) { const pad = (y1 - y0) * 0.08 || 0.01; y0 -= pad; y1 += pad; }
  const X = x => m.l + (x1 === x0 ? iw / 2 : (x - x0) / (x1 - x0) * iw);
  const Y = y => m.t + (1 - (y - y0) / (y1 - y0)) * ih;
  const g = el("g", {}, svg);
  if (opts.watermark) txt(g, {x: m.l + iw / 2, y: m.t + ih / 2, "text-anchor": "middle", "dominant-baseline": "central",
      style: "font-size:44px;font-weight:800;letter-spacing:6px;fill:var(--sim-line);opacity:0.16"}, opts.watermark);
  niceTicks(y0, y1, 5).forEach(v => {
    el("line", {x1: m.l, x2: m.l + iw, y1: Y(v), y2: Y(v), stroke: "var(--grid)", "stroke-width": 1}, g);
    txt(g, {x: m.l - 6, y: Y(v) + 4, "text-anchor": "end"}, (opts.yFmt || f3)(v));
  });
  niceTicks(x0, x1, opts.xFmt ? 5 : 6).filter(v => opts.xFmt ? Number.isInteger(v) : (Number.isInteger(v) || x1 - x0 < 6))
    .forEach(v => txt(g, {x: X(v), y: m.t + ih + 16, "text-anchor": "middle"}, opts.xFmt ? opts.xFmt(v) : v));
  el("line", {x1: m.l, x2: m.l + iw, y1: m.t + ih, y2: m.t + ih, stroke: "var(--axis)"}, g);
  if (opts.xLabel) txt(g, {x: m.l + iw / 2, y: H - 2, "text-anchor": "middle"}, opts.xLabel);
  if (opts.yLabel) txt(g, {x: 12, y: m.t + ih / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${m.t + ih / 2})`}, opts.yLabel);
  (opts.refY || []).forEach(r => {
    if (r.y < y0 || r.y > y1) return;
    el("line", {x1: m.l, x2: m.l + iw, y1: Y(r.y), y2: Y(r.y), stroke: r.color || "var(--ink-2)", "stroke-dasharray": "4 3", "stroke-width": 1.5}, g);
    txt(g, {x: m.l + 4, y: Y(r.y) - 5}, r.label);
  });
  (opts.refX || []).forEach(r => {
    el("line", {x1: X(r.x), x2: X(r.x), y1: m.t, y2: m.t + ih, stroke: "var(--ink-2)", "stroke-dasharray": "4 3", "stroke-width": 1.5}, g);
    txt(g, {x: X(r.x) + 4, y: m.t + 10, class: "ink"}, r.label);
  });
  opts.series.forEach(s => {
    let d = "", pen = false;
    s.values.forEach(v => { if (v.y == null) { pen = false; return; } d += (pen ? "L" : "M") + X(v.x).toFixed(1) + "," + Y(v.y).toFixed(1); pen = true; });
    el("path", {d, fill: "none", stroke: s.color, "stroke-width": s.width || 2, "stroke-linejoin": "round", "stroke-linecap": "round", "stroke-dasharray": s.dash || null, opacity: s.opacity == null ? 1 : s.opacity}, g);
    (s.markers || []).forEach(mk => {
      el("circle", {cx: X(mk.x), cy: Y(mk.y), r: 5, fill: mk.hollow ? "var(--surface)" : s.color, stroke: mk.hollow ? s.color : "var(--surface)", "stroke-width": 2}, g);
      if (mk.text) txt(g, {x: X(mk.x), y: Y(mk.y) - 10, "text-anchor": "middle", style: "font-size:10px"}, mk.text);
    });
  });
  if (opts.endLabels) {
    const labs = opts.series.filter(s => s.label !== false).map(s => {
      const last = [...s.values].reverse().find(v => v.y != null); return last ? {s, y: Y(last.y), x: X(last.x)} : null;
    }).filter(Boolean).sort((a, b) => a.y - b.y);
    for (let i = 1; i < labs.length; i++) if (labs[i].y - labs[i - 1].y < 13) labs[i].y = labs[i - 1].y + 13;
    labs.forEach(L => txt(g, {x: m.l + iw + 6, y: L.y + 4, class: "ink"}, L.s.label || L.s.name));
  }
  const cross = el("line", {y1: m.t, y2: m.t + ih, stroke: "var(--axis)", "stroke-width": 1, visibility: "hidden"}, svg);
  const dots = opts.series.map(s => el("circle", {r: 4.5, fill: s.color, stroke: "var(--surface)", "stroke-width": 2, visibility: "hidden"}, svg));
  const xsU = [...new Set(xs)].sort((a, b) => a - b);
  const hit = el("rect", {x: m.l, y: m.t, width: iw, height: ih, fill: "transparent", style: opts.onClickX ? "cursor:pointer" : null}, svg);
  const nearest = evt => {
    const r = svg.getBoundingClientRect(), sx = (evt.clientX - r.left) * W / r.width;
    const xv = x0 + (sx - m.l) / iw * (x1 - x0);
    let best = xsU[0]; xsU.forEach(v => { if (Math.abs(v - xv) < Math.abs(best - xv)) best = v; }); return best;
  };
  hit.addEventListener("mousemove", evt => {
    const best = nearest(evt);
    cross.setAttribute("x1", X(best)); cross.setAttribute("x2", X(best)); cross.setAttribute("visibility", "visible");
    let html = `<div class="t">${esc(opts.xFmt ? opts.xFmt(best) : (opts.xName || "x") + " " + best)}</div>`;
    opts.series.forEach((s, i) => {
      const p = s.values.find(v => v.x === best);
      if (p && p.y != null) { dots[i].setAttribute("cx", X(best)); dots[i].setAttribute("cy", Y(p.y)); dots[i].setAttribute("visibility", "visible"); html += tipRow(s.name, (opts.yFmt || f4)(p.y), s.color); }
      else dots[i].setAttribute("visibility", "hidden");
    });
    if (opts.extraTip) html += opts.extraTip(best);
    showTip(evt, html);
  });
  hit.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); dots.forEach(d => d.setAttribute("visibility", "hidden")); hideTip(); });
  if (opts.onClickX) hit.addEventListener("click", evt => opts.onClickX(nearest(evt)));
}

/* Grouped vertical bars. cats:[{key,label,sub}], series:[{name,color,get(catKey)->{v,label,tip}|null}] */
/* Category groups (e.g. "Stockfish UCI_Elo rungs" | "Special non-Elo opponents"): header + dashed divider. */
function drawCatGroups(svg, cats, m, band, ih, bottom) {
  if (!cats.some(c => c.group)) return;
  let start = 0;
  for (let i = 1; i <= cats.length; i++) {
    if (i < cats.length && cats[i].group === cats[start].group) continue;
    const x0 = m.l + start * band, x1 = m.l + i * band;
    txt(svg, {x: (x0 + x1) / 2, y: m.t - 14, "text-anchor": "middle", class: "lbl-strong", style: "font-size:11.5px"}, cats[start].group);
    el("line", {x1: x0 + 6, x2: x1 - 6, y1: m.t - 8, y2: m.t - 8, stroke: "var(--axis)"}, svg);
    if (start > 0) el("line", {x1: x0, x2: x0, y1: m.t - 24, y2: m.t + ih + bottom, stroke: "var(--ink-2)", "stroke-dasharray": "5 4", "stroke-width": 1.2}, svg);
    start = i;
  }
}

function groupedBars(host, o) {
  host.innerHTML = "";
  const nC = o.cats.length, nS = o.series.length, hasGroups = o.cats.some(c => c.group);
  const m = {l: 50, r: 12, t: hasGroups ? 40 : 20, b: o.catSub ? 46 : 32};
  const W = Math.max(o.width || 560, o.minBar ? Math.ceil(m.l + m.r + nC * (nS * (o.minBar + 3) + 16)) : 0), H = o.height || 270;
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const svg = el("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.aria || ""}, host);
  if (o.minBar) svg.style.minWidth = Math.round(W * 0.8) + "px";
  const hatch = hatchDef(svg);
  const [y0, y1] = o.yDomain; const Y = v => m.t + (1 - (v - y0) / (y1 - y0)) * ih;
  niceTicks(y0, y1, 5).forEach(v => {
    el("line", {x1: m.l, x2: m.l + iw, y1: Y(v), y2: Y(v), stroke: "var(--grid)"}, svg);
    txt(svg, {x: m.l - 6, y: Y(v) + 4, "text-anchor": "end"}, o.yFmt(v));
  });
  if (o.yLabel) txt(svg, {x: 12, y: m.t + ih / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${m.t + ih / 2})`}, o.yLabel);
  const band = iw / nC, gap = 3;
  const bw = Math.min(34, (band * 0.8 - (nS - 1) * gap) / nS), gw = nS * bw + (nS - 1) * gap;
  const narrow = bw < 26, vfont = bw < 22 ? "font-size:9px" : "font-size:10.5px";
  drawCatGroups(svg, o.cats, m, band, ih, o.catSub ? 34 : 20);
  o.cats.forEach((c, ci) => {
    const gx = m.l + ci * band + (band - gw) / 2;
    txt(svg, {x: m.l + ci * band + band / 2, y: m.t + ih + 16, "text-anchor": "middle", class: "ink"}, c.label);
    if (c.sub) txt(svg, {x: m.l + ci * band + band / 2, y: m.t + ih + 30, "text-anchor": "middle"}, c.sub);
    o.series.forEach((s, si) => {
      const x = gx + si * (bw + gap), d = s.get(c.key);
      if (!d || d.v == null) {
        const ph = narrow ? 8 : 22;
        el("rect", {x, y: m.t + ih - ph, width: bw, height: ph, fill: hatch, stroke: "var(--axis)", rx: 2}, svg);
        if (!narrow) (o.missingLabel || "n/a").split(" ").reverse().forEach((w, wi) => txt(svg, {x: x + bw / 2, y: m.t + ih - 27 - wi * 11, "text-anchor": "middle", style: "font-size:10px"}, w));
      } else {
        vbar(svg, x, bw, Y(Math.max(y0, d.v)), Y(y0), s.color);
        txt(svg, {x: x + bw / 2, y: Y(Math.max(y0, d.v)) - 5, "text-anchor": "middle", class: "ink", style: vfont}, d.label != null ? d.label : o.yFmt(d.v));
      }
      const hr = el("rect", {x: x - 1, y: m.t, width: bw + 2, height: ih, fill: "transparent"}, svg);
      hover(hr, () => `<div class="t">${esc(c.full || c.label)} · ${esc(s.name)}</div>` + (d && d.v != null ? (d.tip || tipRow(s.name, o.yFmt(d.v), s.color)) : `<div class="note">${esc(o.missingTip || "Not logged in metrics file")}</div>`));
    });
  });
  (o.refY || []).forEach(r => {
    el("line", {x1: m.l, x2: m.l + iw, y1: Y(r.y), y2: Y(r.y), stroke: "var(--ink-2)", "stroke-dasharray": "4 3", "stroke-width": 1.2}, svg);
    txt(svg, {x: m.l + iw, y: Y(r.y) - 5, "text-anchor": "end"}, r.label);
  });
  el("line", {x1: m.l, x2: m.l + iw, y1: m.t + ih, y2: m.t + ih, stroke: "var(--axis)"}, svg);
}

/* Stacked W/D/L bars per (category, run). */
function wdlBars(host, o) {
  host.innerHTML = "";
  const nC = o.cats.length, nR = o.runs.length, hasGroups = o.cats.some(c => c.group), hasSub = o.cats.some(c => c.sub);
  const m = {l: 44, r: 12, t: hasGroups ? 40 : 14, b: hasSub ? 62 : 50};
  const W = Math.max(o.width || 560, Math.ceil(m.l + m.r + nC * (nR * 24 + 16))), H = o.height || 290;
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const svg = el("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.aria || ""}, host);
  svg.style.minWidth = Math.round(W * 0.8) + "px";
  const hatch = hatchDef(svg);
  const recOf = (r, k) => (r.ladderAll || r.ladder)[k];
  const maxN = Math.max(1, ...o.cats.flatMap(c => o.runs.map(r => (recOf(r, c.key) || {}).n || 0)));
  const Y = v => m.t + (1 - v / maxN) * ih;
  niceTicks(0, maxN, Math.min(maxN, 6)).filter(Number.isInteger).forEach(v => {
    el("line", {x1: m.l, x2: m.l + iw, y1: Y(v), y2: Y(v), stroke: "var(--grid)"}, svg);
    txt(svg, {x: m.l - 6, y: Y(v) + 4, "text-anchor": "end"}, v);
  });
  txt(svg, {x: 12, y: m.t + ih / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${m.t + ih / 2})`}, "Games");
  const band = iw / nC, gap = nR > 3 ? 3 : 6, bw = Math.min(30, (band * 0.82 - (nR - 1) * gap) / nR), gw = nR * bw + (nR - 1) * gap;
  drawCatGroups(svg, o.cats, m, band, ih, hasSub ? 50 : 36);
  o.cats.forEach((c, ci) => {
    const gx = m.l + ci * band + (band - gw) / 2;
    txt(svg, {x: m.l + ci * band + band / 2, y: m.t + ih + 32, "text-anchor": "middle", class: "ink"}, c.label);
    if (c.sub) txt(svg, {x: m.l + ci * band + band / 2, y: m.t + ih + 46, "text-anchor": "middle"}, c.sub);
    o.runs.forEach((r, ri) => {
      const x = gx + ri * (bw + gap), rec = recOf(r, c.key);
      txt(svg, {x: x + bw / 2, y: m.t + ih + 15, "text-anchor": "middle", style: bw < 20 ? "font-size:9px" : "font-size:10px"}, r.key);
      if (!rec) {
        const ph = bw < 26 ? 8 : 22;
        el("rect", {x, y: m.t + ih - ph, width: bw, height: ph, fill: hatch, stroke: "var(--axis)", rx: 2}, svg);
        if (bw >= 26) ["played", "not"].forEach((w, wi) => txt(svg, {x: x + bw / 2, y: m.t + ih - 27 - wi * 11, "text-anchor": "middle", style: "font-size:10px"}, w));
      } else {
        let acc = 0;
        [["W", "var(--win)"], ["D", "var(--draw)"], ["L", "var(--loss)"]].forEach(([k, col], si, arr) => {
          const n = rec[k]; if (!n) return;
          const yb = Y(acc), yt = Y(acc + n); acc += n;
          const top = arr.slice(si + 1).every(([kk]) => !rec[kk]);
          if (top) vbar(svg, x, bw, yt, yb - (acc - n ? 1 : 0), col);
          else el("rect", {x, y: yt + 1, width: bw, height: Math.max(0, yb - yt - (acc - n ? 2 : 1)), fill: col}, svg);
          if (yb - yt >= 13) txt(svg, {x: x + bw / 2, y: (yt + yb) / 2 + 4, "text-anchor": "middle", style: `font-size:10px;font-weight:600;fill:${k === "D" ? "var(--ink)" : "#ffffff"}`}, n);
        });
      }
      const hr = el("rect", {x: x - 3, y: m.t, width: bw + 6, height: ih, fill: "transparent"}, svg);
      hover(hr, () => `<div class="t">${esc(r.label)} vs ${esc(c.full || c.label)}</div>` + (rec ?
        tipRow("Wins", rec.W, "var(--win)") + tipRow("Draws", rec.D, "var(--draw)") + tipRow("Losses", rec.L, "var(--loss)") + tipRow("Score", rec.score_pct.toFixed(1) + "%") + tipRow("Games", rec.n)
        : `<div class="note">Not played — no games at this level in ${esc(r.file)}</div>`));
    });
  });
  el("line", {x1: m.l, x2: m.l + iw, y1: m.t + ih, y2: m.t + ih, stroke: "var(--axis)"}, svg);
}

/* Horizontal bar list for small multiples. */
function hbars(host, o) {
  host.innerHTML = "";
  const rowH = 30, W = 340, m = {l: 40, r: 64, t: 4, b: 6}, H = m.t + m.b + rowH * o.rows.length, iw = W - m.l - m.r;
  const svg = el("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.aria || ""}, host);
  const hatch = hatchDef(svg);
  const max = o.max || Math.max(...o.rows.map(r => r.value || 0)) * 1.05 || 1;
  o.rows.forEach((r, i) => {
    const y = m.t + i * rowH + 7, h = 14;
    txt(svg, {x: m.l - 8, y: y + 11, "text-anchor": "end", class: "ink"}, r.label);
    if (r.value == null) {
      el("rect", {x: m.l, y, width: 46, height: h, fill: hatch, stroke: "var(--axis)", rx: 3}, svg);
      txt(svg, {x: m.l + 52, y: y + 11}, "not logged");
    } else {
      hbarPath(svg, m.l, y, Math.max(1.5, r.value / max * iw), h, r.color);
      txt(svg, {x: m.l + r.value / max * iw + 6, y: y + 11, class: r.best ? "lbl-strong" : "ink"}, o.fmt(r.value) + (r.best ? " ★" : ""));
    }
    const hr = el("rect", {x: 0, y: y - 6, width: W, height: rowH, fill: "transparent"}, svg);
    hover(hr, () => `<div class="t">${esc(r.title || r.label)}</div>` + (r.value == null ? `<div class="note">Not logged in this run's metrics file</div>` : tipRow(o.name, o.fmt(r.value), r.color) + (r.extra || "")));
  });
  el("line", {x1: m.l, x2: m.l, y1: m.t, y2: H - m.b, stroke: "var(--axis)"}, svg);
}

/* Log-x scatter with labels and an evolution path. */
function scatter(host, o) {
  host.innerHTML = "";
  const pts = o.points.filter(p => p.x != null && p.y != null);
  if (!pts.length) { host.innerHTML = `<div class="empty">No runs with parameter count and val Brier.</div>`; return; }
  const W = 560, H = 270, m = {l: 58, r: 30, t: 14, b: 40}, iw = W - m.l - m.r, ih = H - m.t - m.b;
  const svg = el("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.aria || ""}, host);
  const lx = pts.map(p => Math.log10(p.x)), lx0 = Math.min(...lx) - 0.15, lx1 = Math.max(...lx) + 0.15;
  const yMax = Math.max(...pts.map(p => p.y)) * 1.15, y0 = 0;
  const X = v => m.l + (Math.log10(v) - lx0) / (lx1 - lx0) * iw, Y = v => m.t + (1 - (v - y0) / (yMax - y0)) * ih;
  niceTicks(y0, yMax, 5).forEach(v => { el("line", {x1: m.l, x2: m.l + iw, y1: Y(v), y2: Y(v), stroke: "var(--grid)"}, svg); txt(svg, {x: m.l - 6, y: Y(v) + 4, "text-anchor": "end"}, f3(v)); });
  [3e6, 1e7, 3e7, 1e8, 3e8, 1e9].filter(v => Math.log10(v) >= lx0 && Math.log10(v) <= lx1).forEach(v => {
    el("line", {x1: X(v), x2: X(v), y1: m.t, y2: m.t + ih, stroke: "var(--grid)"}, svg);
    txt(svg, {x: X(v), y: m.t + ih + 16, "text-anchor": "middle"}, fmtParams(v));
  });
  el("line", {x1: m.l, x2: m.l + iw, y1: m.t + ih, y2: m.t + ih, stroke: "var(--axis)"}, svg);
  txt(svg, {x: m.l + iw / 2, y: H - 2, "text-anchor": "middle"}, "Parameters (log scale)");
  txt(svg, {x: 12, y: m.t + ih / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${m.t + ih / 2})`}, "Best val Brier");
  el("path", {d: pts.map((p, i) => (i ? "L" : "M") + X(p.x) + "," + Y(p.y)).join(""), fill: "none", stroke: "var(--axis)", "stroke-width": 1.5, "stroke-dasharray": "5 4"}, svg);
  const placed = [];  // label boxes {x0, x1, y} to avoid collisions between runs with equal param counts
  pts.forEach(p => {
    el("circle", {cx: X(p.x), cy: Y(p.y), r: 7, fill: p.color, stroke: "var(--surface)", "stroke-width": 2}, svg);
  });
  pts.forEach(p => {
    const cx = X(p.x), cy = Y(p.y), LW = 112;
    const box = right => right ? [cx + 12, cx + 12 + LW] : [cx - 12 - LW, cx - 12];
    const clash = (right, y) => placed.some(b => { const [a0, a1] = box(right); return a0 < b.x1 && b.x0 < a1 && Math.abs(b.y - y) < 28; });
    const fits = rr => rr ? cx + 12 + LW <= W + 4 : cx - 12 - LW >= 4;
    let right = cx < m.l + iw - LW - 14, ly = cy;
    if (clash(right, ly)) { if (!clash(!right, ly) && fits(!right)) right = !right; else { while (clash(right, ly)) ly += 28; } }
    const [b0, b1] = box(right); placed.push({x0: b0, x1: b1, y: ly});
    if (Math.abs(ly - cy) > 1) el("line", {x1: cx, y1: cy, x2: cx + (right ? 10 : -10), y2: ly - 4, stroke: "var(--axis)"}, svg);
    txt(svg, {x: cx + (right ? 12 : -12), y: ly - 2, "text-anchor": right ? "start" : "end", class: "lbl-strong"}, p.label);
    txt(svg, {x: cx + (right ? 12 : -12), y: ly + 12, "text-anchor": right ? "start" : "end"}, p.sub || `${fmtParams(p.x)} · ${f4(p.y)}`);
    const hc = el("circle", {cx: X(p.x), cy: Y(p.y), r: 16, fill: "transparent"}, svg);
    hover(hc, () => p.tip);
  });
}

/* Reliability diagram + per-bin counts, with an epoch slider. Returns {set(epoch)}. */
function reliabilityPanel(host, card, H, best, opts) {
  opts = opts || {};
  host.innerHTML = `<div class="controls"><label>Epoch <input type="range" min="1" max="${H.length}" step="1"></label><span class="rl"></span><button type="button">Jump to best</button></div><div class="rc"></div><div class="sub" style="margin-top:6px">Validation positions per bin</div><div class="rh"></div>`;
  const sl = host.querySelector("input"), lab = host.querySelector(".rl"), C = "var(--s1)";
  const bestIdx = Math.max(0, H.findIndex(h => h.epoch === best));
  sl.value = bestIdx + 1;
  host.querySelector("button").onclick = () => { sl.value = bestIdx + 1; draw(); };
  sl.addEventListener("input", draw);
  function draw() {
    const row = H[+sl.value - 1], bins = row.reliability || [], ep = row.epoch;
    lab.textContent = `${ep}${ep === best ? " (best)" : ""} · val ECE ${f4(row.val_ece)}`;
    const rc = host.querySelector(".rc"); rc.innerHTML = "";
    const W = 560, HH = 260, m = {l: 54, r: 16, t: 10, b: 36}, iw = W - m.l - m.r, ih = HH - m.t - m.b;
    const X = v => m.l + v * iw, Y = v => m.t + (1 - v) * ih;
    const svg = el("svg", {viewBox: `0 0 ${W} ${HH}`, role: "img", "aria-label": "Reliability diagram"}, rc);
    [0, .2, .4, .6, .8, 1].forEach(v => {
      el("line", {x1: m.l, x2: m.l + iw, y1: Y(v), y2: Y(v), stroke: "var(--grid)"}, svg);
      txt(svg, {x: m.l - 6, y: Y(v) + 4, "text-anchor": "end"}, v.toFixed(1));
      txt(svg, {x: X(v), y: m.t + ih + 16, "text-anchor": "middle"}, v.toFixed(1));
    });
    el("line", {x1: m.l, x2: m.l + iw, y1: m.t + ih, y2: m.t + ih, stroke: "var(--axis)"}, svg);
    el("line", {x1: X(0), y1: Y(0), x2: X(1), y2: Y(1), stroke: "var(--ink-2)", "stroke-dasharray": "4 3", "stroke-width": 1.5}, svg);
    txt(svg, {x: m.l + iw / 2, y: HH - 2, "text-anchor": "middle"}, opts.xLabel || "Mean predicted value");
    txt(svg, {x: 12, y: m.t + ih / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${m.t + ih / 2})`}, "Mean target");
    const pts = bins.filter(b => b.count > 0 && b.mean_pred != null && b.mean_target != null);
    el("path", {d: pts.map((b, i) => (i ? "L" : "M") + X(b.mean_pred) + "," + Y(b.mean_target)).join(""), fill: "none", stroke: C, "stroke-width": 2}, svg);
    const total = bins.reduce((a, b) => a + b.count, 0);
    pts.forEach(b => {
      // gap whisker to the diagonal
      el("line", {x1: X(b.mean_pred), x2: X(b.mean_pred), y1: Y(b.mean_pred), y2: Y(b.mean_target), stroke: "var(--s2)", "stroke-width": 1.5, opacity: 0.7}, svg);
      el("circle", {cx: X(b.mean_pred), cy: Y(b.mean_target), r: 5, fill: C, stroke: "var(--surface)", "stroke-width": 2}, svg);
      const hc = el("circle", {cx: X(b.mean_pred), cy: Y(b.mean_target), r: 12, fill: "transparent"}, svg);
      hover(hc, () => `<div class="t">Bin [${b.lo.toFixed(1)}, ${b.hi.toFixed(1)})</div>` + tipRow("mean pred", f4(b.mean_pred), C) +
        tipRow("mean target", f4(b.mean_target)) + tipRow("|gap|", f4(Math.abs(b.mean_pred - b.mean_target)), "var(--s2)") + tipRow("positions", `${b.count} (${pct(b.count / total)})`));
    });
    const rh = host.querySelector(".rh"); rh.innerHTML = "";
    const H2 = 92, mm = {t: 14, b: 18}, ihh = H2 - mm.t - mm.b;
    const s2 = el("svg", {viewBox: `0 0 ${W} ${H2}`, role: "img", "aria-label": "Positions per calibration bin"}, rh);
    const maxC = Math.max(1, ...bins.map(b => b.count)), bw = iw / Math.max(1, bins.length);
    bins.forEach(b => {
      const h = b.count / maxC * ihh, x = m.l + b.lo * iw + 1, y = mm.t + ihh - h;
      if (b.count) vbar(s2, x, bw - 2, y, mm.t + ihh, C, {opacity: 0.55});
      const hr = el("rect", {x: x - 1, y: 0, width: bw, height: H2, fill: "transparent"}, s2);
      hover(hr, () => `<div class="t">Bin [${b.lo.toFixed(1)}, ${b.hi.toFixed(1)})</div>` + tipRow("positions", b.count, C));
      if (b.count) txt(s2, {x: x + bw / 2 - 1, y: y - 3, "text-anchor": "middle", style: "font-size:10px"}, b.count >= 10000 ? (b.count / 1000).toFixed(0) + "k" : b.count);
      txt(s2, {x: x + bw / 2 - 1, y: H2 - 3, "text-anchor": "middle", style: "font-size:9.5px"}, b.lo.toFixed(1));
    });
    el("line", {x1: m.l, x2: m.l + iw, y1: mm.t + ihh, y2: mm.t + ihh, stroke: "var(--axis)"}, s2);
    addTable(card, ["Bin", "count", "mean_pred", "mean_target", "|gap|"], bins.map(b =>
      [`[${b.lo.toFixed(1)}, ${b.hi.toFixed(1)})`, b.count, f4(b.mean_pred), f4(b.mean_target), b.count && b.mean_pred != null ? f4(Math.abs(b.mean_pred - b.mean_target)) : "—"]), "rel");
  }
  draw();
  return {set(ep) { const i = H.findIndex(h => h.epoch === ep); if (i >= 0) { sl.value = i + 1; draw(); } }};
}

function tile(host, k, v, d, cls) {
  const na = v == null || v === "—";
  host.insertAdjacentHTML("beforeend", `<div class="tile ${cls || ""}"><div class="k">${esc(k)}</div><div class="v ${na ? "na" : ""}">${na ? "not logged" : v}</div><div class="d">${d || ""}</div></div>`);
}
function chip(color, label) { return `<span class="chip" style="--c:${color}"><i></i>${esc(label)}</span>`; }
function checksHtml(checks) {
  if (!checks || !checks.length) return "";
  return `<ul class="checks">` + checks.map(c => `<li>${c.info ? '<span class="badge info">ⓘ INFO</span>' : c.ok ? '<span class="badge ok">✓ OK</span>' : '<span class="badge bad">✗ CHECK</span>'}<span>${esc(c.text)}</span></li>`).join("") + `</ul>`;
}
/* Stockfish ladder strip: one box per opponent, Elo rungs then special opponents. */
function ladderStrip(r) {
  const box = (x, title, sub, special) => `<div class="lrung ${special ? "special" : ""}" title="${esc(x.name)}"><div class="k">vs ${esc(title)}${sub ? ` <span class="note">· ${esc(sub)}</span>` : ""}</div>
    <div class="v">${x.score_pct.toFixed(1)}%</div><div class="wdl"><b>${x.W}</b>W <b>${x.D}</b>D <b>${x.L}</b>L <span class="note">· ${x.n} games</span></div>
    <div class="bar" aria-hidden="true">${[["W", "var(--win)"], ["D", "var(--draw)"], ["L", "var(--loss)"]].filter(([k]) => x[k]).map(([k, c]) => `<span style="flex:${x[k]};background:${c}"></span>`).join("")}</div></div>`;
  const elo = Object.keys(r.ladder).map(Number).sort((a, b) => a - b).map(l => box(r.ladder[l], `SF ${l}`, "UCI_Elo", false)).join("");
  const sp = r.ladder_other.map(x => box(x, `SF ${x.label}`, x.sub, true)).join("");
  return (elo ? `<div class="stripgroup">Stockfish UCI_Elo rungs</div><div class="ladderstrip">${elo}</div>` : "") +
    (sp ? `<div class="stripgroup">Special (non-Elo) opponents</div><div class="ladderstrip">${sp}</div>` : "");
}
function segmented(host, items, cur, onPick) {
  host.innerHTML = "";
  items.forEach(it => {
    const b = document.createElement("button"); b.type = "button"; b.dataset.key = it.key;
    b.style.setProperty("--c", it.color || "var(--ink)");
    b.innerHTML = (it.color ? "<i></i>" : "") + esc(it.label);
    b.setAttribute("aria-pressed", it.key === cur);
    b.onclick = () => { host.querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", x === b)); onPick(it.key); };
    host.appendChild(b);
  });
}
function ema(vals, a) { let s = null; return vals.map(v => { if (v.y == null) return {x: v.x, y: s}; s = s == null ? v.y : a * s + (1 - a) * v.y; return {x: v.x, y: s}; }); }

/* ---------- Header / tabs / theme ---------- */
document.getElementById("meta").textContent = `Generated ${D.generated_at} · Python ${D.python} · offline, no external assets`;
document.querySelectorAll("nav button").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll("nav button").forEach(x => x.setAttribute("aria-selected", x === b));
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t.id === "tab-" + b.dataset.tab));
  if (location.hash !== "#" + b.dataset.tab) history.replaceState(null, "", "#" + b.dataset.tab);
  hideTip();
}));
document.getElementById("themeBtn").addEventListener("click", () => {
  const root = document.documentElement;
  const cur = root.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  root.dataset.theme = cur === "dark" ? "light" : "dark";
});

const R2 = D.bot2_runs, R1 = D.bot1_runs;
R2.forEach(r => {
  r.color = SLOT[r.slot]; r.label = `Bot 2 ${r.title}`;
  r.xFmt = r.x_field === "chunk" ? (v => "Chunk " + v) : null;
  r.ladderAll = Object.assign({}, r.ladder);
  r.ladder_other.forEach(x => { r.ladderAll["sp:" + x.name] = x; });
  r.headTag = r.head_kind === "final" ? "final" : "best";
  r.searchLabel = r.search ? r.search.label : null;
});
const SPECIAL_GROUP = "Special (non-Elo) opponents", ELO_GROUP = "Stockfish UCI_Elo rungs";
const headWhere = r => r.head_kind === "best" ? `best-Brier checkpoint (epoch ${r.best_epoch})` :
  (r.checks.find(c => c.ok && !c.info && c.text.startsWith("final_val_brier")) || {text: ""}).text.replace(/^.* equal the /, "final eval = ").replace(/ row$/, "") || "final evaluation";
R1.forEach(r => { r.color = SLOT[r.slot]; });
const byKey2 = k => R2.find(r => r.key === k), byKey1 = k => R1.find(r => r.key === k);
const stageVal = (run, si, k) => { const s = run.stages[si]; return s && s.metrics ? s.metrics[k] : null; };

if (D.missing_files.length) document.getElementById("missingBanner").innerHTML =
  `<div class="sep-banner"><span class="badge bad">missing</span> Not found and therefore omitted (nothing imputed): ${D.missing_files.map(f => `<code>${esc(f)}</code>`).join(", ")}</div>`;

/* =================== OVERVIEW =================== */
(function overview() {
  const hero = document.getElementById("heroTiles");
  const F = byKey2(D.bot2_default) || R2[R2.length - 1], v0 = R2[0];
  if (F) {
    const d = v0 && v0 !== F && v0.head_val_brier && F.head_val_brier != null ? `${v0.key} → ${F.key}: ${f4(v0.head_val_brier)} → ${f4(F.head_val_brier)} (${((F.head_val_brier / v0.head_val_brier - 1) * 100).toFixed(0)}%) · different val sets` : "";
    tile(hero, `Bot 2 ${F.title} ${F.headTag} val Brier`, f4(F.head_val_brier), esc(d), "hero");
    tile(hero, `Bot 2 ${F.key} policy Top-1 / Top-5 (${F.headTag})`, F.head_policy_top1 == null ? null : `${pct(F.head_policy_top1)} <span style="font-size:15px;color:var(--ink-2)">/ ${pct(F.head_policy_top5)}</span>`, `${esc(headWhere(F))} · ${paramsOf(F)} params on ${esc(F.gpu)}`, "hero");
    const lv = Object.keys(F.ladder).map(Number).sort((a, b) => a - b);
    const top = lv.filter(l => F.ladder[l].score_pct >= 50).pop();
    if (lv.length) tile(hero, `Bot 2 ${F.key}: highest SF Elo scored ≥ 50%`, top != null ? `SF ${top}` : "none",
      top != null ? `${wdlText(F.ladder[top])} (${F.ladder[top].n} games, ${F.ladder[top].score_pct.toFixed(1)}%)` : "", "hero");
    if (F.search) tile(hero, `Bot 2 ${F.key} search`, esc(F.search.label), `${ms(F.search.latency_ms)} mean / move` +
      (F.zobrist_cache_hit_pct != null ? ` · Zobrist hits ${pctraw(F.zobrist_cache_hit_pct)}` : "") + (F.syzygy_enabled != null ? ` · Syzygy ${F.syzygy_enabled ? "on" : "off"}` : ""), "hero");
    /* flagship ladder showcase */
    if (lv.length || F.ladder_other.length) {
      const card = document.getElementById("flagLadderCard"); card.classList.remove("hidden");
      document.getElementById("flagLadderTitle").textContent = `Bot 2 ${F.title} · Stockfish ladder results`;
      document.getElementById("flagLadderSub").innerHTML = `Flagship run, read verbatim from <code>${esc(F.file)}</code> (${esc(F.searchLabel || "search not logged")}). Score = (W + ½D) / games. ` +
        (F.checks.some(c => c.text.includes("ladder") && c.ok) ? '<span class="badge ok">✓ score % consistent with W/D/L</span>' : '<span class="badge bad">✗ score % / W/D/L mismatch</span>');
      document.getElementById("flagLadder").innerHTML = ladderStrip(F);
    }
  }
  const q = byKey1(D.bot1_default) || R1[R1.length - 1];
  if (q && !q.simulated) tile(hero, `Bot 1 ${q.model} ${q.tag}: first-try legality`, pct(stageVal(q, 2, "first_try_legality_rate")),
    `before ${pct(stageVal(q, 0, "first_try_legality_rate"))} → after SFT ${pct(stageVal(q, 1, "first_try_legality_rate"))} → after GRPO (${q.last_step} RL steps)`, "hero");

  /* --- Bot 2 leaderboard --- */
  const bestOf = (k, dir) => { const v = R2.map(r => r[k]).filter(x => x != null); return v.length ? (dir < 0 ? Math.min(...v) : Math.max(...v)) : null; };
  const bb = bestOf("head_val_brier", -1), be = bestOf("head_val_ece", -1), bt1 = bestOf("head_policy_top1", 1), bt5 = bestOf("head_policy_top5", 1);
  const cell = (v, b, fmt, r) => v == null ? `<span class="small">not logged</span>` : `<span class="${v === b ? "best" : ""}">${fmt(v)}${v === b ? " ★" : ""}</span>` +
    (r && r.head_kind === "final" ? `<br><span class="small">final</span>` : "");
  const evalSummary = r => {
    const lat = r.evals.filter(e => e.fmt === "ms");
    return (r.search ? `<b>${esc(r.search.label)}</b><br>` : `<span class="small">no MCTS logged</span><br>`) +
      lat.map(e => `<span class="small">${esc(e.label.replace(" / move", ""))}: ${ms(e.value)}</span>`).join("<br>");
  };
  const pipeSummary = r => {
    const out = [];
    if (r.dagger) out.push(`DAgger: ${int(r.dagger.harvested)} harvested`);
    else if (r.dagger_harvested_blunders != null) out.push(`DAgger: ${int(r.dagger_harvested_blunders)} blunders harvested`);
    if (r.selfplay.length) out.push(`Self-play RL: ${r.selfplay.filter(g => g.accepted === true).length}/${r.selfplay.length} gens accepted`);
    if (r.syzygy_enabled != null) out.push(`Syzygy: ${r.syzygy_enabled ? "enabled" : "disabled"}`);
    if (r.zobrist_cache_hit_pct != null) out.push(`Zobrist hits: ${pctraw(r.zobrist_cache_hit_pct)}`);
    return out.length ? out.map(s => `<span class="small">${esc(s)}</span>`).join("<br>") : `<span class="small">—</span>`;
  };
  const ladderSummary = r => {
    const ks = Object.keys(r.ladder);
    const rows = ks.map(k => `<span class="small">SF ${k}: ${r.ladder[k].score_pct.toFixed(1)}%</span>`)
      .concat(r.ladder_other.map(x => `<span class="small"><i>SF ${esc(x.label)}${x.sub ? " (" + esc(x.sub) + ")" : ""}</i>: ${x.score_pct.toFixed(1)}%</span>`));
    return rows.length ? rows.join("<br>") : `<span class="small">not run</span>`;
  };
  const dataCell = r => (r.dataset ? esc(r.dataset) : r.bootstrap_unique_positions != null ? `${int(r.bootstrap_unique_positions)} unique bootstrap positions` : `<span class="small">dataset not named in file</span>`) +
    (r.n_train_positions != null ? `<br><span class="small">${r.n_train_positions.toLocaleString("en-US")} train / ${r.n_val_positions.toLocaleString("en-US")} val positions</span>` : "");
  const epochCell = r => r.head_kind === "best" ? `${r.best_epoch} <span class="small">/ ${r.epochs_run}</span>` :
    `<span class="small">no best epoch<br>${r.epochs_run} ${esc(r.x_field)}s logged</span>`;
  document.getElementById("lb2").innerHTML = `<table class="lb"><thead><tr><th class="l">Version</th><th class="l">GPU</th><th class="l">Architecture</th><th>Params</th><th class="l">Training data</th><th>Best epoch</th><th>Val Brier ↓</th><th>Val ECE ↓</th><th>Top-1 ↑</th><th>Top-5 ↑</th><th class="l">Search · latency / move</th><th class="l">Pipeline extras</th><th class="l">SF ladder</th></tr></thead><tbody>` +
    R2.map(r => `<tr class="${r.key === D.bot2_default ? "flag" : ""}"><td class="l">${chip(r.color, r.title)}</td><td class="l">${esc(r.gpu)}</td>
      <td class="l">${esc(r.arch)}<br><span class="small">${esc(r.model)}</span></td><td>${paramsOf(r)}<br><span class="small">${paramsLong(r)}</span></td>
      <td class="l">${dataCell(r)}</td>
      <td>${epochCell(r)}</td>
      <td>${cell(r.head_val_brier, bb, f4, r)}</td><td>${cell(r.head_val_ece, be, f4)}</td><td>${cell(r.head_policy_top1, bt1, pct, r)}</td><td>${cell(r.head_policy_top5, bt5, pct, r)}</td>
      <td class="l nw">${evalSummary(r)}</td><td class="l nw">${pipeSummary(r)}</td><td class="l nw">${ladderSummary(r)}</td></tr>`).join("") + `</tbody></table>`;

  document.getElementById("lb2Caveat").innerHTML = `Each version was trained and validated on a <b>different dataset</b> (` +
    R2.map(r => `${esc(r.key)}: ${r.dataset ? esc(r.dataset) : r.n_train_positions != null ? `${(r.n_train_positions + r.n_val_positions).toLocaleString("en-US")} positions, source not named` : r.bootstrap_unique_positions != null ? `${int(r.bootstrap_unique_positions)} bootstrap positions, val set not described` : "not recorded"}`).join("; ") +
    `), and v4/v8/v9 report a <b>final</b> rather than early-stopping best checkpoint, so cross-version Brier / accuracy shows the trend, not a controlled same-test-set comparison.`;

  /* --- scaling scatter --- */
  document.getElementById("scaleSub").textContent = `Each point is one real run (log-scale x). Dashed path follows release order ${R2[0].key} → ${R2[R2.length - 1].key}. y = best-epoch Brier (v0–v3) or final Brier (runs logging final_*). ≈ = parameter count read from the "103.5M"-style model string. Lower is better.`;
  scatter(document.getElementById("chScale"), {aria: "Parameters versus validation Brier", points: R2.map(r => ({
    x: r.params, y: r.head_val_brier, color: r.color, label: `${r.key} · ${r.gpu}`, sub: `${paramsOf(r)} · ${f4(r.head_val_brier)} (${r.headTag})`,
    tip: `<div class="t">Bot 2 ${esc(r.title)} · ${esc(r.gpu)}</div><div class="note">${esc(r.arch)}</div>` + tipRow("params", r.params ? (r.params_approx ? "≈" : "") + r.params.toLocaleString("en-US") : "—", r.color) +
      tipRow(`${r.headTag} val Brier`, f4(r.head_val_brier)) + tipRow("best val ECE", r.head_val_ece == null ? "not logged" : f4(r.head_val_ece)) +
      tipRow(r.head_kind === "best" ? "best epoch" : "source", r.head_kind === "best" ? r.best_epoch : esc(headWhere(r)))}))});
  addTable(document.getElementById("scaleCard"), ["Version", "GPU", "Params", "Val Brier", "Kind", "Best val ECE"], R2.map(r => [r.key, r.gpu, r.params == null ? "—" : (r.params_approx ? "≈" : "") + r.params, f4(r.head_val_brier), r.headTag, r.head_val_ece == null ? "not logged" : f4(r.head_val_ece)]));

  /* --- per-version val Brier curves: epoch runs and chunk runs on separate axes --- */
  const epochRuns = R2.filter(r => r.x_field === "epoch" && r.history.length), chunkRuns = R2.filter(r => r.x_field === "chunk" && r.history.length);
  function drawOvBrier(set) {
    const isChunk = set.length && set[0].x_field === "chunk";
    document.getElementById("lgOvBrier").innerHTML = set.map(r => `<span><i style="background:${r.color}"></i>${esc(r.key)} · ${esc(r.gpu)}${r.hist_key === "resume_history" ? " (resume epochs)" : ""}</span>`).join("") +
      (set.some(r => r.history.some(h => h.raw_val_brier != null)) ? `<span class="note">EMA-weight val_brier; raw overlay on the Bot 2 tab</span>` : "");
    lineChart(document.getElementById("chOvBrier"), {aria: "Validation Brier by " + (isChunk ? "chunk" : "epoch") + " for Bot 2 versions",
      xName: isChunk ? "Chunk" : "Epoch", xLabel: isChunk ? "Training chunk" : "Epoch", xFmt: isChunk ? (v => "Chunk " + v) : null, yLabel: "Val Brier", endLabels: true, yFmt: f3,
      series: set.map(r => ({name: `${r.key} val_brier`, label: r.key, color: r.color, values: r.history.map(h => ({x: h.x, y: h.val_brier})),
        markers: r.history.filter(h => r.head_kind === "best" ? h.epoch === r.best_epoch : h === r.history[r.history.length - 1]).map(h => ({x: h.x, y: h.val_brier}))}))});
    const maxX = Math.max(0, ...set.map(r => r.history.length ? r.history[r.history.length - 1].x : 0));
    addTable(document.getElementById("ovBrierCard"), [isChunk ? "Chunk" : "Epoch"].concat(set.map(r => r.key + " val_brier")),
      Array.from({length: maxX}, (_, i) => [i + 1].concat(set.map(r => { const h = r.history.find(x => x.x === i + 1); return h ? f4(h.val_brier) : "—"; }))));
  }
  const zoomSet = epochRuns.length > 2 ? epochRuns.slice(1) : null;
  const modes = [];
  if (epochRuns.length) modes.push({key: "epoch", label: `Epoch runs (${epochRuns.map(r => r.key).join(", ")})`});
  if (zoomSet) modes.push({key: "zoom", label: `${zoomSet[0].key}–${zoomSet[zoomSet.length - 1].key} (zoom)`});
  if (chunkRuns.length) modes.push({key: "chunk", label: `Chunk runs (${chunkRuns.map(r => r.key).join(", ")})`});
  const defMode = byKey2(D.bot2_default) && byKey2(D.bot2_default).x_field === "chunk" && chunkRuns.length ? "chunk" : modes.length ? modes[0].key : null;
  const pickSet = k => k === "chunk" ? chunkRuns : k === "zoom" ? zoomSet : epochRuns;
  segmented(document.getElementById("ovBrierMode"), modes, defMode, k => drawOvBrier(pickSet(k)));
  if (defMode) drawOvBrier(pickSet(defMode));

  /* --- small multiples --- */
  const sm = document.getElementById("smallMultiples");
  [["head_val_brier", "Val Brier (best / final)", "lower is better", f4, -1], ["head_val_ece", "Best val ECE", "lower is better · not logged by v4/v8/v9", f4, -1],
   ["head_policy_top1", "Policy Top-1", "higher is better · best-Brier checkpoint or final", pct, 1], ["head_policy_top5", "Policy Top-5", "higher is better · best-Brier checkpoint or final", pct, 1]]
  .forEach(([k, title, sub, fmt, dir], i) => {
    const card = document.createElement("div"); card.className = "card"; card.style.marginTop = "16px";
    card.innerHTML = `<h2>${title}</h2><div class="sub">${sub}</div><div></div>`; sm.appendChild(card);
    const b = bestOf(k, dir), peakK = k.replace("head_", "");
    hbars(card.lastElementChild, {name: title, fmt, max: k.includes("policy") ? 1 : null, aria: title + " by version", rows: R2.map(r => ({
      label: r.key, title: `Bot 2 ${r.title} · ${r.gpu}`, value: r[k], color: r.color, best: r[k] != null && r[k] === b,
      extra: tipRow("kind", k === "head_val_ece" ? "best" : r.headTag) +
        (r.policy_peak[peakK] ? tipRow(`peak (${r.x_field} ${r.policy_peak[peakK].epoch})`, fmt(r.policy_peak[peakK].value)) : "")}))});
    addTable(card, ["Version", title, "Kind"], R2.map(r => [r.key, r[k] == null ? "not logged" : fmt(r[k]), r[k] == null ? "" : k === "head_val_ece" ? "best" : r.headTag]));
  });

  /* --- Stockfish ladder --- */
  const LR = R2.filter(r => Object.keys(r.ladderAll).length);
  const ladderCard = document.getElementById("ladderCard");
  if (!LR.length) { ladderCard.querySelector("#chLadder").innerHTML = `<div class="empty">No metrics file contains a stockfish_elo_ladder.</div>`; return; }
  ladderCard.querySelector("h2").textContent = "Stockfish ladder · " + LR.map(r => "Bot 2 " + r.key).join(" vs ");
  const levels = [...new Set(LR.flatMap(r => Object.keys(r.ladder).map(Number)))].sort((a, b) => a - b);
  const specials = [...new Map(LR.flatMap(r => r.ladder_other).map(x => [x.name, x])).values()].sort((a, b) => a.order - b.order || (a.name < b.name ? -1 : 1));
  const cats = levels.map(l => ({key: String(l), label: `SF ${l}`, sub: "", full: `SF UCI_Elo ${l}`, group: specials.length ? ELO_GROUP : null}))
    .concat(specials.map(x => ({key: "sp:" + x.name, label: x.label, sub: x.sub, full: `SF ${x.label}${x.sub ? " (" + x.sub + ")" : ""}`, group: SPECIAL_GROUP})));
  const games = [...new Set(LR.flatMap(r => Object.values(r.ladderAll).map(x => x.n)))].sort((a, b) => a - b);
  document.getElementById("ladderSub").textContent = `Match score vs Stockfish (score = (wins + ½ draws) / games). Left: UCI_Elo-limited rungs ${levels.length ? levels[0] + "–" + levels[levels.length - 1] : ""}` +
    (specials.length ? `; right of the dashed divider: special non-Elo opponents (${specials.map(x => x.name).join(", ")}), which are not on the Elo scale` : "") +
    `. ${games.length === 1 ? games[0] + " games per opponent." : "Games per opponent vary: " + games.join(", ") + "."} Hatched = not played by that version (never a 0% score).`;
  const lg = document.getElementById("lgLadder");
  let mode = "score", runSel = "all";
  const curRuns = () => runSel === "all" ? LR : LR.filter(r => r.key === runSel);
  segmented(document.getElementById("ladderRuns"), [{key: "all", label: "All versions"}].concat(LR.map(r => ({key: r.key, color: r.color, label: r.title}))), "all", k => { runSel = k; drawLadder(); });
  function drawLadder() {
    const runs = curRuns();
    const visCats = runSel === "all" ? cats : cats.filter(c => runs[0].ladderAll[c.key]);
    if (mode === "score") {
      lg.innerHTML = runs.map(r => `<span><i class="sq" style="background:${r.color}"></i>Bot 2 ${esc(r.title)} · ${esc(r.searchLabel || "no search logged")}</span>`).join("") + (runSel === "all" ? `<span><i class="hatch"></i>not played</span>` : "") + `<span><i class="dash"></i>50% = even score</span>`;
      groupedBars(document.getElementById("chLadder"), {aria: "Score percentage versus Stockfish opponents", cats: visCats, catSub: true, width: 1100, minBar: 18, height: 340, yDomain: [0, 100], yFmt: v => v.toFixed(0) + "%", yLabel: "Score %",
        refY: [{y: 50, label: "50%"}], missingLabel: "not played", missingTip: "Not played — this opponent is absent from the run's stockfish_elo_ladder (not a 0% score).",
        series: runs.map(r => ({name: `Bot 2 ${r.key}`, color: r.color, get: k => { const x = r.ladderAll[k]; return x ? {v: x.score_pct, label: x.score_pct.toFixed(0) + "%",
          tip: `<div class="note"><code>${esc(x.name)}</code></div>` + tipRow("Score", x.score_pct.toFixed(1) + "%", r.color) + tipRow("Wins", x.W, "var(--win)") + tipRow("Draws", x.D, "var(--draw)") + tipRow("Losses", x.L, "var(--loss)") + tipRow("Games", x.n)} : null; }}))});
    } else {
      lg.innerHTML = `<span><i class="sq" style="background:var(--win)"></i>Win</span><span><i class="sq" style="background:var(--draw)"></i>Draw</span><span><i class="sq" style="background:var(--loss)"></i>Loss</span>` + (runSel === "all" ? `<span><i class="hatch"></i>not played</span>` : "") + `<span>bars labeled by version</span>`;
      wdlBars(document.getElementById("chLadder"), {aria: "Win draw loss counts versus Stockfish opponents", cats: visCats, runs, width: 1100, height: 340});
    }
  }
  ladderCard.querySelectorAll("#ladderMode button").forEach(b => b.onclick = () => {
    ladderCard.querySelectorAll("#ladderMode button").forEach(x => x.setAttribute("aria-pressed", x === b)); mode = b.dataset.mode; drawLadder(); });
  drawLadder();
  const rows = [];
  LR.forEach(r => cats.forEach(c => { const x = r.ladderAll[c.key];
    rows.push([`Bot 2 ${r.key}`, c.full, c.group === SPECIAL_GROUP ? "special" : "Elo", x ? x.W : "not played", x ? x.D : "", x ? x.L : "", x ? x.score_pct.toFixed(1) + "%" : ""]); }));
  addTable(ladderCard, ["Bot", "Opponent", "Type", "W", "D", "L", "Score"], rows);
  const allOk = LR.every(r => r.checks.filter(c => c.text.includes("ladder")).every(c => c.ok));
  document.getElementById("ladderCaveat").innerHTML = `<b>Small samples:</b> ${games.join("/")} games per opponent, so one game moves the score by ≈${(100 / Math.max(...games)).toFixed(0)} points; differences of one or two games are within noise. ` +
    `Each version used its own search budget (legend), so the ladder compares full engines, not networks alone. ` +
    `${allOk ? '<span class="badge ok">✓ score % consistent with W/D/L</span>' : '<span class="badge bad">✗ score % / W/D/L mismatch</span>'}`;
})();

/* --- Bot 1 overview --- */
(function bot1Overview() {
  const real = R1.filter(r => !r.simulated);
  const fmtCell = (run, k, fmt) => run.stages.map((s, i) => s.metrics && s.metrics[k] != null ? (i === 2 ? `<b>${fmt(s.metrics[k])}</b>` : fmt(s.metrics[k])) : `<span class="small">—</span>`).join(' <span class="small">→</span> ');
  const finalLeg = real.map(r => stageVal(r, 2, "first_try_legality_rate")).filter(v => v != null), bestLeg = finalLeg.length ? Math.max(...finalLeg) : null;
  document.getElementById("lb1").innerHTML = real.length ? `<table class="lb"><thead><tr><th class="l">Run</th><th class="l">GPU</th><th class="l">Training recipe (from source string)</th><th>RL step rows</th><th>First-try legality ↑<br><span class="small">before → SFT → GRPO</span></th><th>Mean reward ↑<br><span class="small">before → SFT → GRPO</span></th><th>Win-prob loss ↓<br><span class="small">before → SFT → GRPO</span></th><th>Latency after GRPO</th></tr></thead><tbody>` +
    real.map(r => { const fl = stageVal(r, 2, "first_try_legality_rate"); return `<tr class="${r.key === D.bot1_default ? "flag" : ""}"><td class="l">${chip(r.color, r.title)}</td><td class="l">${esc(r.gpu)}</td>
      <td class="l"><span class="small">${esc(r.source)}</span></td><td>${r.steps.length} <span class="small">(0–${r.last_step})</span></td>
      <td>${fmtCell(r, "first_try_legality_rate", pct)}${fl != null && fl === bestLeg ? " ★" : ""}</td><td>${fmtCell(r, "mean_reward", f3)}</td><td>${fmtCell(r, "mean_win_prob_loss", f3)}</td><td>${ms(stageVal(r, 2, "mean_latency_ms"))}</td></tr>`; }).join("") +
    `</tbody></table><div class="caveat">“—” for win-prob loss before SFT means the base model produced no legal first-try move in that evaluation, so the metric is undefined (not zero). ★ = highest final legality.</div>`
    : `<div class="empty">No real Bot 1 metrics files found.</div>`;
  if (!real.length) return;

  const ST = [["Before SFT/RL", "var(--o1)"], ["After SFT", "var(--o2)"], ["After GRPO", "var(--o3)"]];
  document.getElementById("lgOvStage").innerHTML = ST.map(([n, c]) => `<span><i class="sq" style="background:${c}"></i>${n}</span>`).join("");
  groupedBars(document.getElementById("chOvStage"), {aria: "First-try legality by training stage per run", height: 290, catSub: true,
    cats: real.map(r => ({key: r.key, label: r.model, sub: r.tag})), yDomain: [0, 1], yFmt: v => (v * 100).toFixed(0) + "%", yLabel: "First-try legality",
    series: ST.map(([n, c], si) => ({name: n, color: c, get: k => { const r = byKey1(k), v = stageVal(r, si, "first_try_legality_rate"), s = r.stages[si];
      return v == null ? null : {v, label: (v * 100).toFixed(0) + "%", tip: tipRow(n, pct(v), c) + (s.label ? `<div class="note">${esc(s.label)}</div>` : "")}; }}))});
  addTable(document.getElementById("ovStageCard"), ["Run", "Before", "After SFT", "After GRPO"], real.map(r => [r.title].concat([0, 1, 2].map(i => pct(stageVal(r, i, "first_try_legality_rate"))))));

  document.getElementById("lgOvRl").innerHTML = real.map(r => `<span><i style="background:${r.color}"></i>${esc(r.title)}</span>`).join("");
  lineChart(document.getElementById("chOvRl"), {aria: "EMA of first-try legality across GRPO steps for all runs", xName: "RL step", xLabel: "RL step", yLabel: "Legality (EMA 0.9)", yDomain: [0, 1], yFmt: pct,
    series: real.map(r => ({name: r.title, color: r.color, values: ema(r.steps.map(s => ({x: s.step, y: s.first_try_legality_rate})), 0.9)}))});
  addTable(document.getElementById("ovRlCard"), ["Run", "Rows", "Step-0 legality", "Final-step legality", "Final EMA"], real.map(r => {
    const e = ema(r.steps.map(s => ({x: s.step, y: s.first_try_legality_rate})), 0.9); return [r.title, r.steps.length, pct(r.steps[0].first_try_legality_rate), pct(r.steps[r.steps.length - 1].first_try_legality_rate), pct(e[e.length - 1].y)]; }));
})();

/* =================== BOT 2 TAB =================== */
(function bot2Tab() {
  if (!R2.length) { document.getElementById("tab-bot2").innerHTML = `<div class="empty">No Bot 2 GPU metrics files found.</div>`; return; }
  const sel = document.getElementById("b2Sel");
  const def = byKey2(D.bot2_default) ? D.bot2_default : R2[R2.length - 1].key;
  segmented(sel, R2.map(r => ({key: r.key, color: r.color, label: `${r.title} · ${paramsOf(r)} ${r.gpu}`})), def, k => render(byKey2(k)));
  document.getElementById("b2EmaToggle").addEventListener("change", () => render(byKey2(sel.querySelector('[aria-pressed="true"]').dataset.key)));
  const deltaHtml = (pre, post, fmt, dir, mult, unit) => {
    if (pre == null || post == null) return "";
    const d = (post - pre) * mult, flat = Math.abs(d) < 1e-12, better = d * dir > 0;
    return `<span class="delta ${flat ? "flat" : better ? "up" : "down"}">${flat ? "= no change" : (d > 0 ? "▲ +" : "▼ −") + fmt(Math.abs(d)) + unit + (better ? " better" : " worse")}</span>`;
  };
  function renderPipeline(r) {
    const card = document.getElementById("b2PipeCard"), badges = document.getElementById("b2PipeBadges"), body = document.getElementById("b2PipeBody");
    const B = [];
    if (r.dagger) B.push(`<span class="badge ok">DAgger · ${int(r.dagger.harvested)} harvested</span>`);
    else if (r.dagger_harvested_blunders != null) B.push(`<span class="badge ok">DAgger · ${int(r.dagger_harvested_blunders)} blunders harvested</span>`);
    if (r.selfplay.length) { const a = r.selfplay.filter(g => g.accepted === true).length;
      B.push(`<span class="badge ${a ? "ok" : "muted"}">Self-play RL · ${a} / ${r.selfplay.length} generations accepted</span>`); }
    if (r.syzygy_enabled != null) B.push(`<span class="badge ${r.syzygy_enabled ? "ok" : "muted"}">Syzygy tablebases · ${r.syzygy_enabled ? "enabled" : "disabled"}</span>`);
    if (r.zobrist_cache_hit_pct != null) B.push(`<span class="badge muted">Zobrist cache hits · ${pctraw(r.zobrist_cache_hit_pct)}</span>`);
    if (r.search) B.push(`<span class="badge muted">${esc(r.search.label)} · ${ms(r.search.latency_ms)} / move</span>`);
    if (r.bootstrap_unique_positions != null) B.push(`<span class="badge muted">Bootstrap · ${int(r.bootstrap_unique_positions)} unique positions</span>`);
    const show = r.dagger || r.dagger_harvested_blunders != null || r.selfplay.length || r.syzygy_enabled != null || r.zobrist_cache_hit_pct != null || r.bootstrap_unique_positions != null;
    card.classList.toggle("hidden", !show);
    card.querySelectorAll("[data-tbl]").forEach(n => n.remove());
    badges.innerHTML = B.join(""); body.innerHTML = "";
    if (!show) return;
    if (r.dagger && r.dagger.pre && r.dagger.post) {
      const P = r.dagger.pre, Q = r.dagger.post;
      const M = [["val_brier", "Val Brier ↓", f4, -1, 1, ""], ["val_pol_ce", "Policy CE ↓", f4, -1, 1, ""], ["policy_top1", "Top-1 ↑", pct, 1, 1, ""], ["policy_top5", "Top-5 ↑", pct, 1, 1, ""]];
      body.insertAdjacentHTML("beforeend", `<div class="card"><h2>DAgger summary</h2><div class="sub"><code>dagger_summary</code>: validation metrics before (<code>pre</code>) and after (<code>post</code>) DAgger · <code>harvested</code> = ${int(r.dagger.harvested)}.</div>
        <table><thead><tr><th>Metric</th><th>pre</th><th>post</th><th>change</th></tr></thead><tbody>` +
        M.map(([k, n, fmt, dir, mult, unit]) => `<tr><td>${n}</td><td>${P[k] == null ? "—" : fmt(P[k])}</td><td>${Q[k] == null ? "—" : fmt(Q[k])}</td><td>${deltaHtml(P[k], Q[k], k.startsWith("policy") ? (v => (v * 100).toFixed(2) + " pts") : (v => v.toFixed(6)), dir, mult, unit)}</td></tr>`).join("") +
        `</tbody></table></div>`);
    }
    if (r.selfplay.length) {
      const id = "b2SpChart" + (++uid);
      body.insertAdjacentHTML("beforeend", `<div class="card" id="b2SpCard"><h2>Self-play RL generations</h2><div class="sub"><code>selfplay_rl_history</code>: val Brier after each generation; filled ✓ dot = accepted, hollow ✗ dot = rejected (per the logged <code>accepted</code> flag). Dashed line = this run's final_val_brier.</div>
        <div class="legend"><span><i style="background:var(--s2)"></i>val_brier per gen</span><span><i class="dash"></i>final_val_brier</span></div><div id="${id}"></div></div>`);
      const host = document.getElementById(id);
      lineChart(host, {aria: "Self-play RL val Brier by generation", xName: "Gen", xLabel: "Self-play generation", xFmt: v => "Gen " + v, yLabel: "Val Brier", yFmt: f4,
        series: [{name: "val_brier", color: "var(--s2)", values: r.selfplay.map(g => ({x: g.gen, y: g.val_brier})), markers: r.selfplay.filter(g => g.accepted != null && g.val_brier != null).map(g => ({x: g.gen, y: g.val_brier, hollow: g.accepted === false, text: g.accepted === false ? "✗" : "✓"}))}],
        refY: r.final_val_brier != null ? [{y: r.final_val_brier, label: `final_val_brier ${f4(r.final_val_brier)}`}] : [],
        yDomain: (() => { const v = r.selfplay.map(g => g.val_brier).concat(r.final_val_brier != null ? [r.final_val_brier] : []).filter(x => x != null); const lo = Math.min(...v), hi = Math.max(...v), p = (hi - lo) * 0.15 || 0.0005; return [lo - p, hi + p]; })(),
        extraTip: x => { const g = r.selfplay.find(s => s.gen === x); return g ? tipRow("Top-1", pct(g.policy_top1)) + tipRow("self-play positions", int(g.selfplay_positions)) +
          `<div class="note">${g.accepted === true ? "✓ accepted" : g.accepted === false ? "✗ rejected" : "acceptance not logged"}</div>` : ""; }});
      addTable(document.getElementById("b2SpCard"), ["Gen", "val_brier", "val_pol_ce", "Top-1", "Top-5", "self-play positions", "accepted"],
        r.selfplay.map(g => [g.gen, f4(g.val_brier), f4(g.val_pol_ce), pct(g.policy_top1), pct(g.policy_top5), int(g.selfplay_positions), g.accepted == null ? "—" : g.accepted ? "yes" : "no"]), "sp");
    }
  }
  function render(r) {
    hideTip();
    const H = r.history, best = r.best_epoch, isBest = r.head_kind === "best";
    const br = isBest ? (H.find(h => h.epoch === best) || {}) : (H[H.length - 1] || {});
    const bx = isBest ? best : br.x;
    const unit = r.x_field, xF = r.xFmt || (v => `${r.x_name} ${v}`), xName = r.x_name;
    const t = document.getElementById("b2Tiles"); t.innerHTML = "";
    tile(t, "Parameters", paramsOf(r), r.params ? paramsLong(r) + " · " + esc(r.gpu) : "");
    if (isBest) tile(t, "Best epoch (early stopping)", `${best} <span style="font-size:14px;color:var(--ink-2)">/ ${r.epochs_run}</span>`, `train Brier at best: ${f4(br.train_brier)}`);
    else tile(t, "Training curve", `${r.epochs_run} ${unit}s`, `<code>${esc(r.hist_key)}</code> · no best_epoch logged`);
    tile(t, `${isBest ? "Best" : "Final"} val Brier`, f4(r.head_val_brier), isBest ? "lower is better" : esc(headWhere(r)));
    tile(t, "Val ECE at best epoch", r.best_val_ece == null ? null : f4(r.best_val_ece), r.best_val_ece == null ? "ECE not logged in this file" : "10-bin expected calibration error");
    const p1 = r.policy_peak.policy_top1, p5 = r.policy_peak.policy_top5, ck = isBest ? "best ckpt" : "final";
    tile(t, `Policy Top-1 (${ck})`, r.head_policy_top1 == null ? null : pct(r.head_policy_top1), p1 ? `peak ${pct(p1.value)} at ${unit} ${p1.epoch}` : "no policy accuracy in this file");
    tile(t, `Policy Top-5 (${ck})`, r.head_policy_top5 == null ? null : pct(r.head_policy_top5), p5 ? `peak ${pct(p5.value)} at ${unit} ${p5.epoch}` : "no policy accuracy in this file");
    if (r.search) tile(t, "Search", esc(r.search.label), `${ms(r.search.latency_ms)} mean / move`);

    const lc = document.getElementById("b2LadderCard"), hasLad = Object.keys(r.ladderAll).length > 0;
    lc.classList.toggle("hidden", !hasLad);
    if (hasLad) { document.getElementById("b2LadderTitle").textContent = `Bot 2 ${r.title} · Stockfish ladder`; document.getElementById("b2Ladder").innerHTML = ladderStrip(r); }
    renderPipeline(r);

    document.getElementById("b2InfoTitle").textContent = `Bot 2 ${r.title} · run details`;
    document.getElementById("b2Info").innerHTML = `<dl class="runinfo"><dt>Architecture</dt><dd>${esc(r.arch)}</dd><dt>Model (logged)</dt><dd>${esc(r.model)}</dd>
      <dt>GPU</dt><dd>${esc(r.gpu)} <span class="note">(from run file / notebook name: <code>${esc(r.notebook)}</code>)</span></dd>
      <dt>Training data</dt><dd>${r.dataset ? esc(r.dataset) : r.bootstrap_unique_positions != null ? `${int(r.bootstrap_unique_positions)} unique bootstrap positions <span class="note">(dataset not named)</span>` : '<span class="note">not named in metrics file</span>'}</dd>
      <dt>Training curve</dt><dd><code>${esc(r.hist_key)}</code> · ${r.epochs_run} rows, x = ${esc(unit)}</dd>
      ${r.n_train_positions != null ? `<dt>Positions</dt><dd>${r.n_train_positions.toLocaleString("en-US")} train / ${r.n_val_positions.toLocaleString("en-US")} val</dd>` : ""}
      ${r.checkpoint ? `<dt>Checkpoint</dt><dd><code>${esc(r.checkpoint)}</code></dd>` : ""}<dt>Metrics file</dt><dd><code>${esc(r.file)}</code></dd></dl>
      <div class="sub" style="margin-top:10px;margin-bottom:0">Consistency checks</div>${checksHtml(r.checks)}`;

    const ev = document.getElementById("b2Eval");
    const lad = Object.values(r.ladder).concat(r.ladder_other);
    ev.innerHTML = (r.evals.length ? `<table><thead><tr><th>Field</th><th>Value</th></tr></thead><tbody>` + r.evals.map(e => `<tr><td>${esc(e.label)} <span class="note">${esc(e.key)}</span></td><td>${(FMT[e.fmt] || f4)(e.value)}</td></tr>`).join("") + `</tbody></table>` : `<div class="note">No scalar evaluation fields logged.</div>`) +
      (lad.length ? `<div class="sub" style="margin-top:12px;margin-bottom:0">Stockfish ladder</div><table><thead><tr><th>Opponent</th><th>W</th><th>D</th><th>L</th><th>Score</th></tr></thead><tbody>` +
        lad.map(x => `<tr><td>${esc(x.name)}</td><td>${x.W}</td><td>${x.D}</td><td>${x.L}</td><td>${x.score_pct.toFixed(1)}%</td></tr>`).join("") + `</tbody></table>` : `<div class="note" style="margin-top:10px">No Stockfish ladder in this run's metrics file.</div>`);

    const hasRel = isBest && H.some(h => h.reliability && h.reliability.length);
    const relCard = document.getElementById("b2RelCard");
    relCard.querySelectorAll("[data-tbl]").forEach(n => n.remove());
    let rel = {set() {}};
    if (hasRel) rel = reliabilityPanel(document.getElementById("b2Rel"), relCard, H, best, {xLabel: "Mean predicted value (win probability)"});
    else document.getElementById("b2Rel").innerHTML = `<div class="empty">No per-bin reliability data in <code>${esc(r.file)}</code> — not drawn.</div>`;
    const ser = k => H.map(h => ({x: h.x, y: h[k] == null ? null : h[k]}));
    const refX = bx != null ? [{x: bx, label: isBest ? `best: ${best}` : "final"}] : [];
    const clickRel = hasRel ? (e => rel.set(e)) : null;
    const per = isBest || unit === "epoch" ? "epoch" : unit;
    document.getElementById("b2LossTitle").textContent = `Brier loss per ${per}`;
    document.getElementById("b2EceTitle").textContent = `Calibration error (ECE) per ${per}`;
    document.getElementById("b2PolTitle").textContent = `Policy accuracy per ${per}`;

    /* Brier: train vs val; EMA vs raw overlay when raw_val_brier is logged */
    const hasTrain = H.some(h => h.train_brier != null), hasRaw = H.some(h => h.raw_val_brier != null);
    const emaCtl = document.getElementById("b2EmaCtl"), showRaw = hasRaw && document.getElementById("b2EmaToggle").checked;
    emaCtl.classList.toggle("hidden", !hasRaw);
    const valName = hasRaw ? "val_brier (EMA weights)" : "val_brier";
    document.getElementById("b2LossSub").innerHTML = hasRaw
      ? `Held-out validation Brier per training chunk from <code>${esc(r.hist_key)}</code>: EMA-weight model (solid) vs raw weights (<code>raw_val_brier</code>, dashed). Lower is better.`
      : hasTrain ? `Train vs held-out validation. Lower is better.${hasRel ? " Click the chart to load that epoch's reliability diagram." : ""}`
      : `Held-out validation Brier per ${unit} from <code>${esc(r.hist_key)}</code> (train Brier not logged). Lower is better.`;
    document.getElementById("b2LossLg").innerHTML = (hasTrain ? `<span><i style="background:var(--s1)"></i>train_brier</span>` : "") +
      `<span><i style="background:var(--s2)"></i>${valName}</span>` + (showRaw ? `<span><i class="dash" style="border-top-color:var(--s7)"></i>raw_val_brier (raw weights)</span>` : "") +
      (refX.length ? `<span><i class="dash"></i>${isBest ? "best epoch" : "final row"}</span>` : "");
    const lossSeries = (hasTrain ? [{name: "train_brier", color: "var(--s1)", values: ser("train_brier"), markers: [{x: bx, y: br.train_brier}]}] : [])
      .concat([{name: valName, label: hasRaw ? "EMA" : "val_brier", color: "var(--s2)", values: ser("val_brier"), markers: br.val_brier != null ? [{x: bx, y: br.val_brier}] : []}])
      .concat(showRaw ? [{name: "raw_val_brier", label: "raw", color: "var(--s7)", dash: "6 4", values: ser("raw_val_brier")}] : []);
    lineChart(document.getElementById("b2Loss"), {aria: `Brier by ${unit}`, xName, xLabel: r.xFmt ? "Training chunk" : xName, xFmt: r.xFmt, yLabel: "Brier", endLabels: true, yFmt: unit === "chunk" ? f4 : f3,
      series: lossSeries, refX, onClickX: clickRel,
      extraTip: e => (e === bx ? `<div class="note">★ ${isBest ? "best checkpoint" : "final row"}</div>` : "") +
        (hasRaw ? (() => { const h = H.find(q => q.x === e); return h && h.raw_val_brier != null && h.val_brier != null ? tipRow("EMA − raw", (h.val_brier - h.raw_val_brier).toFixed(5)) : ""; })() : "")});
    addTable(document.getElementById("b2LossCard"), [xName].concat(hasTrain ? ["train_brier"] : [], [valName], hasRaw ? ["raw_val_brier", "EMA − raw"] : [], ["marker"]),
      H.map(h => [h.x].concat(hasTrain ? [f4(h.train_brier)] : [], [f4(h.val_brier)], hasRaw ? [f4(h.raw_val_brier), h.raw_val_brier != null && h.val_brier != null ? (h.val_brier - h.raw_val_brier).toFixed(5) : "—"] : [], [h.x === bx ? "★" : ""])));

    const hasTrainEce = H.some(h => h.train_ece != null), hasEce = H.some(h => h.val_ece != null);
    const eceCard = document.getElementById("b2EceCard");
    document.getElementById("b2EceLg").innerHTML = hasEce ? `<span><i style="background:var(--s2)"></i>val_ece</span>` + (hasTrainEce ? `<span><i style="background:var(--s1)"></i>train_ece</span>` : `<span class="note">train_ece not logged for this run</span>`) : "";
    lineChart(document.getElementById("b2Ece"), {aria: `ECE by ${unit}`, xName, xLabel: xName, xFmt: r.xFmt, yLabel: "ECE", endLabels: hasTrainEce,
      emptyText: `ECE was not logged in ${r.file} (its ${r.hist_key} has no val_ece field) — not imputed.`,
      series: hasEce ? (hasTrainEce ? [{name: "train_ece", color: "var(--s1)", values: ser("train_ece")}] : []).concat([{name: "val_ece", color: "var(--s2)", values: ser("val_ece"), markers: br.val_ece != null ? [{x: bx, y: br.val_ece}] : []}]) : [],
      refX, onClickX: clickRel});
    eceCard.querySelectorAll("[data-tbl]").forEach(n => n.remove());
    if (hasEce) addTable(eceCard, [xName, "val_ece"].concat(hasTrainEce ? ["train_ece"] : []), H.map(h => [h.x, f4(h.val_ece)].concat(hasTrainEce ? [f4(h.train_ece)] : [])));

    const hasPol = H.some(h => h.policy_top1 != null);
    const polCard = document.getElementById("b2PolCard");
    document.getElementById("b2PolLg").innerHTML = hasPol ? `<span><i style="background:var(--s1)"></i>Top-1</span><span><i style="background:var(--s3)"></i>Top-5</span>` + (refX.length ? `<span><i class="dash"></i>${isBest ? "best-Brier epoch" : "final row"}</span>` : "") : "";
    lineChart(document.getElementById("b2Pol"), {aria: `Policy accuracy by ${unit}`, xName, xLabel: r.xFmt ? "Training chunk" : xName, xFmt: r.xFmt, yLabel: "Accuracy", yDomain: [0, 1], yFmt: pct, endLabels: true,
      emptyText: `Policy Top-1 / Top-5 were not logged in ${r.file} — this run's history records only Brier and ECE.`,
      series: hasPol ? [{name: "Top-1", color: "var(--s1)", values: ser("policy_top1"), markers: br.policy_top1 != null ? [{x: bx, y: br.policy_top1}] : []},
                        {name: "Top-5", color: "var(--s3)", values: ser("policy_top5"), markers: br.policy_top5 != null ? [{x: bx, y: br.policy_top5}] : []}] : [],
      refX, onClickX: clickRel});
    polCard.querySelectorAll("[data-tbl]").forEach(n => n.remove());
    if (hasPol) addTable(polCard, [xName, "Top-1", "Top-5"], H.map(h => [h.x, pct(h.policy_top1), pct(h.policy_top5)]));
  }
  render(byKey2(def));
})();

/* =================== BOT 1 TAB =================== */
(function bot1Tab() {
  const sel = document.getElementById("b1Sel");
  const def = byKey1(D.bot1_default) ? D.bot1_default : R1[R1.length - 1].key;
  segmented(sel, R1.map(r => ({key: r.key, color: r.color, label: r.title})), def, k => render(byKey1(k)));
  const METRICS = [["first_try_legality_rate", "First-try legality", pct, 1, v => v.toFixed(1) + " pts", 100],
                   ["mean_reward", "Mean RL reward", f3, 1, v => v.toFixed(3), 1],
                   ["mean_win_prob_loss", "Mean win-prob loss (legal moves)", f3, -1, v => v.toFixed(3), 1],
                   ["mean_latency_ms", "Mean latency / move", ms, -1, v => v.toFixed(0) + " ms", 1]];
  function render(r) {
    hideTip();
    const SIM = r.simulated;
    document.getElementById("b1Banner").innerHTML = SIM ? `<div class="sim-banner" role="alert"><b>⚠ DEMO / SIMULATED Bot 1 RL Trajectory — not real training results.</b><br>No real Bot 1 metrics file was found. Policy behaviour is synthetic; only the reward arithmetic is real. Do not cite these numbers.</div>` : "";
    document.getElementById("b1StageSub").innerHTML = SIM ? "No stage evaluations for a simulated run." :
      `${esc(r.title)} · ${esc(r.gpu)} · held-out evaluation logged at each stage. Arrows compare with the previous stage.`;
    const host = document.getElementById("b1Stages"); host.innerHTML = "";
    METRICS.forEach(([k, name, fmt, dir, dfmt, mult]) => {
      const vals = r.stages.map(s => s.metrics ? s.metrics[k] : null);
      if (vals.every(v => v == null)) return;
      const cells = r.stages.map((s, i) => {
        const v = vals[i], p = i ? vals[i - 1] : null;
        let delta = "";
        if (i && v != null && p != null) {
          const d = (v - p) * mult, better = d * dir > 0, flat = Math.abs(d) < 1e-9;
          delta = `<div class="delta ${flat ? "flat" : better ? "up" : "down"}">${flat ? "= no change" : (d > 0 ? "▲ +" : "▼ −") + dfmt(Math.abs(d)) + (better ? " better" : " worse")}</div>`;
        } else if (i && v != null && p == null) delta = `<div class="delta flat">no prior value</div>`;
        const na = v == null ? (k === "mean_win_prob_loss" && i === 0 ? "undefined: no legal moves" : "not logged") : null;
        return `<div class="stage" title="${esc(s.label || s.name)}"><div class="n">${esc(s.name)}</div><div class="v ${na ? "na" : ""}">${na || fmt(v)}</div>${delta}</div>`;
      }).join("");
      host.insertAdjacentHTML("beforeend", `<div class="stagecard"><div class="k">${esc(name)} ${dir > 0 ? "↑" : "↓"}</div><div class="stagerow">${cells}</div></div>`);
    });
    if (!SIM) addTable(document.getElementById("b1StageCard"), ["Stage", "Label", "Legality", "Reward", "WPL", "Latency"],
      r.stages.map(s => [s.name, s.label || "—"].concat(METRICS.map(([k, , fmt]) => s.metrics && s.metrics[k] != null ? fmt(s.metrics[k]) : "—"))));
    else document.getElementById("b1StageCard").querySelectorAll("[data-tbl]").forEach(n => n.remove());

    const S = r.steps;
    function chart(id, key, color, opts) {
      const raw = S.map(s => ({x: s.step, y: s[key]}));
      const series = S.length > 30 ? [{name: "per step", color, values: raw, width: 1, opacity: 0.35, label: false}, {name: "EMA (0.9)", color, values: ema(raw, 0.9), width: 2.5}] : [{name: key, color, values: raw}];
      document.getElementById(id + "Lg").innerHTML = series.length > 1 ? `<span><i style="background:${color};opacity:.35"></i>per step</span><span><i style="background:${color}"></i>EMA (0.9)</span>` : "";
      lineChart(document.getElementById(id), Object.assign({xName: "RL step", xLabel: "RL step", series, watermark: SIM ? "SIMULATED" : null}, opts));
      addTable(document.getElementById(id + "Card"), ["RL step", key], S.map(s => [s.step, s[key] == null ? "—" : s[key].toFixed(4)]));
    }
    chart("b1Legal", "first_try_legality_rate", "var(--s1)", {yDomain: [0, 1], yFmt: pct, yLabel: "Legal on first try", aria: "First-try legality by RL step"});
    const rmin = Math.min(r.illegal_penalty, ...S.map(s => s.mean_reward ?? 0));
    chart("b1Reward", "mean_reward", "var(--s2)", {yDomain: [rmin - 0.05, 0.05], yFmt: f2, yLabel: "Mean reward", aria: "Mean RL reward by step",
      refY: [{y: r.illegal_penalty, label: `illegal penalty ${r.illegal_penalty}`, color: "var(--critical)"}, {y: -1, label: "worst legal move −1.0"}]});
    chart("b1Wpl", "mean_win_prob_loss", "var(--s3)", {yLabel: "win_prob_loss", aria: "Mean win probability loss by step"});
    document.getElementById("b1Src").innerHTML = `<dl class="runinfo"><dt>Run</dt><dd>${esc(r.title)} ${SIM ? '<span class="badge sim">SIMULATED</span>' : '<span class="badge ok">REAL</span>'}</dd>
      <dt>Source</dt><dd>${esc(r.source)}</dd>${r.file ? `<dt>Metrics file</dt><dd><code>${esc(r.file)}</code></dd>` : ""}
      ${r.checkpoint ? `<dt>Checkpoint</dt><dd><code>${esc(r.checkpoint)}</code></dd>` : ""}
      <dt>RL step rows</dt><dd>${S.length} (steps ${S[0].step}–${r.last_step})</dd><dt>Illegal penalty</dt><dd>${r.illegal_penalty}</dd></dl>
      <div class="sub" style="margin-top:10px;margin-bottom:0">Consistency checks</div>${checksHtml(r.checks)}
      ${r.stages[2] && r.stages[2].label ? `<p class="note">Final-eval label as logged: “${esc(r.stages[2].label)}”.</p>` : ""}`;
  }
  render(byKey1(def));
})();

/* =================== LOCAL MLP TAB (optional) =================== */
(function localTab() {
  const L = D.local_mlp, body = document.getElementById("localBody");
  if (!L) { body.innerHTML = `<div class="empty">Local MLP starter was skipped (<code>--skip-local-mlp</code>).</div>`; return; }
  const H = L.history, best = L.best_epoch, br = H[best - 1];
  body.innerHTML = `<div class="tiles" id="lTiles"></div><div class="grid">
    <div class="card" id="lLossCard"><h2>Brier loss per epoch (local MLP)</h2><div class="sub">Train vs held-out validation (whole-game split). Lower is better.</div>
      <div class="legend"><span><i style="background:var(--s1)"></i>train_brier</span><span><i style="background:var(--s2)"></i>val_brier</span><span><i class="dash"></i>best epoch</span></div><div id="lLoss"></div></div>
    <div class="card" id="lRelCard"><h2>Reliability diagram (local MLP, validation)</h2><div class="sub">Mean predicted P(White wins) vs mean target per bin.</div><div id="lRel"></div></div>
    <div class="card"><h2>Run integrity</h2><div id="lInt"></div></div></div>
    <div class="card" id="lMoveCard"><h2>Sample boards: move win-probability comparison</h2>
      <div class="sub">Each legal move's resulting position scored for the side to move. Trained local MLP vs the material baseline (its teacher). Click a row to draw its arrow.</div>
      <div class="controls"><label>Position <select id="posSel"></select></label><span id="posNote"></span></div>
      <div class="row"><div class="board" id="board"></div><div class="bars"><div class="legend"><span><i style="background:var(--s1)"></i>Trained MLP</span><span><i style="background:var(--s2)"></i>Material baseline</span></div><div id="chMoves"></div></div></div></div>`;
  const t = document.getElementById("lTiles");
  tile(t, "Best epoch", best, L.stopped_epoch ? `stopped at ${L.stopped_epoch} (patience ${L.config.patience})` : `ran all ${H.length} epochs`);
  tile(t, "Best val Brier", f4(L.best_val_brier), `train at best: ${f4(br.train_brier)}`);
  tile(t, "Val ECE at best", f4(L.best_val_ece), "10-bin ECE");
  tile(t, "Positions train / val", `${L.n_train} / ${L.n_val}`, `${L.n_train_games} / ${L.n_val_games} synthetic games`);
  tile(t, "Model", `${L.config.input_dim}→${L.config.hidden_dim}→1`, `CPU MLP, lr ${L.config.lr}`);
  const rel = reliabilityPanel(document.getElementById("lRel"), document.getElementById("lRelCard"), H, best, {xLabel: "Mean predicted P(White wins)"});
  lineChart(document.getElementById("lLoss"), {aria: "Local MLP Brier by epoch", xName: "Epoch", xLabel: "Epoch", yLabel: "Brier", endLabels: true,
    series: [{name: "train_brier", color: "var(--s1)", values: H.map(h => ({x: h.epoch, y: h.train_brier})), markers: [{x: best, y: br.train_brier}]},
             {name: "val_brier", color: "var(--s2)", values: H.map(h => ({x: h.epoch, y: h.val_brier})), markers: [{x: best, y: br.val_brier}]}],
    refX: [{x: best, label: `best: ${best}`}], onClickX: e => rel.set(e)});
  addTable(document.getElementById("lLossCard"), ["Epoch", "train_brier", "val_brier", "val_ece"], H.map(h => [h.epoch, f4(h.train_brier), f4(h.val_brier), f4(h.val_ece)]));
  const cc = L.crosscheck;
  document.getElementById("lInt").innerHTML = `<p class="note">Recorded from a fresh run of <code>train_decision_bot.py</code>'s generator, split and <code>CalibratedMLP</code> (seed ${L.config.seed}, ${L.config.num_games} games). Nothing was written to <code>decision_bot_weights.npz</code>.</p>` +
    (cc.performed ? `<p>${cc.match ? '<span class="badge ok">✓ MATCH</span>' : '<span class="badge bad">✗ MISMATCH</span>'} vs original <code>train_with_early_stopping()</code>: best epoch ${cc.reference_best_epoch}, val_brier ${f4(cc.reference_best_val_brier)}, identical weights: ${cc.weights_match ? "yes" : "no"}.</p><details><summary>Original training log</summary><pre class="log">${esc(cc.reference_log.join("\n"))}</pre></details>` : `<p><span class="badge muted">cross-check skipped</span></p>`) +
    `<p class="note"><b>Caveat:</b> targets are soft labels from <code>material_baseline_scorer</code> on synthetic games — Brier/ECE here measure fidelity to that teacher and are <b>not comparable</b> with the GPU runs.</p>`;

  const posSel = document.getElementById("posSel");
  L.samples.forEach((s, i) => posSel.insertAdjacentHTML("beforeend", `<option value="${i}">${esc(s.title)}</option>`));
  const GLYPH = {k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟"};
  let selMove = null;
  const sqXY = n => [(n.charCodeAt(0) - 97) * 36 + 30, (8 - +n[1]) * 36 + 18];
  function drawBoard(s) {
    const host = document.getElementById("board"); host.innerHTML = "";
    const svg = el("svg", {viewBox: "0 0 300 306", role: "img", "aria-label": "Board " + s.fen}, host);
    const mk = el("marker", {id: "ah", viewBox: "0 0 10 10", refX: 6, refY: 5, markerWidth: 4, markerHeight: 4, orient: "auto"}, el("defs", {}, svg));
    el("path", {d: "M0,0L10,5L0,10z", fill: "var(--s1)"}, mk);
    for (let r = 0; r < 8; r++) for (let f = 0; f < 8; f++) {
      el("rect", {x: 12 + f * 36, y: r * 36, width: 36, height: 36, fill: (r + f) % 2 ? "var(--sq-dark)" : "var(--sq-light)"}, svg);
      const p = s.cells[r][f];
      if (p) txt(svg, {x: 12 + f * 36 + 18, y: r * 36 + 19, class: "pc " + (p === p.toUpperCase() ? "w" : "b")}, GLYPH[p.toLowerCase()]);
    }
    for (let i = 0; i < 8; i++) { txt(svg, {x: 4, y: i * 36 + 22, "text-anchor": "middle"}, 8 - i); txt(svg, {x: 30 + i * 36, y: 302, "text-anchor": "middle"}, "abcdefgh"[i]); }
    const mv = s.moves.find(m => m.uci === selMove) || s.moves.find(m => m.uci === s.trained_choice);
    if (mv) {
      const [ax, ay] = sqXY(mv.from), [bx, by] = sqXY(mv.to);
      el("rect", {x: ax - 18, y: ay - 18, width: 36, height: 36, fill: "var(--hi)"}, svg);
      el("rect", {x: bx - 18, y: by - 18, width: 36, height: 36, fill: "var(--hi)"}, svg);
      const dx = bx - ax, dy = by - ay, Ln = Math.hypot(dx, dy) || 1;
      el("line", {x1: ax, y1: ay, x2: bx - dx / Ln * 10, y2: by - dy / Ln * 10, stroke: "var(--s1)", "stroke-width": 6, "stroke-linecap": "round", "marker-end": "url(#ah)", opacity: 0.9}, svg);
    }
  }
  function drawMoves(s) {
    const host = document.getElementById("chMoves"); host.innerHTML = "";
    const rowH = 30, bh = 11, W = Math.max(480, Math.round(host.clientWidth) || 820), m = {l: 74, r: 54, t: 4, b: 26}, iw = W - m.l - m.r;
    const H2 = m.t + m.b + rowH * s.moves.length;
    const svg = el("svg", {viewBox: `0 0 ${W} ${H2}`, role: "img", "aria-label": "Move win probabilities"}, host);
    const X = v => m.l + v * iw;
    [0, .25, .5, .75, 1].forEach(v => { el("line", {x1: X(v), x2: X(v), y1: m.t, y2: H2 - m.b, stroke: v === .5 ? "var(--axis)" : "var(--grid)", "stroke-dasharray": v === .5 ? "3 3" : null}, svg); txt(svg, {x: X(v), y: H2 - m.b + 14, "text-anchor": "middle"}, v.toFixed(2)); });
    txt(svg, {x: m.l + iw / 2, y: H2 - 2, "text-anchor": "middle"}, `P(${s.side_to_move} wins) after move`);
    s.moves.forEach((mv, i) => {
      const y = m.t + i * rowH + 3;
      if (mv.uci === selMove) el("rect", {x: 0, y: y - 3, width: W, height: rowH, fill: "var(--grid)", rx: 4}, svg);
      txt(svg, {x: m.l - 8, y: y + bh + 2, "text-anchor": "end", class: "ink", style: "font-size:12px"}, mv.san + (mv.uci === s.trained_choice ? " ★" : "") + (mv.uci === s.baseline_choice && mv.uci !== s.trained_choice ? " ◆" : ""));
      hbarPath(svg, m.l, y, Math.max(1, X(mv.trained) - m.l), bh, "var(--s1)");
      hbarPath(svg, m.l, y + bh + 2, Math.max(1, X(mv.baseline) - m.l), bh, "var(--s2)");
      txt(svg, {x: X(mv.trained) + 4, y: y + bh - 1}, mv.trained.toFixed(3));
      txt(svg, {x: X(mv.baseline) + 4, y: y + 2 * bh + 1}, mv.baseline.toFixed(3));
      const hr = el("rect", {x: 0, y: y - 3, width: W, height: rowH, fill: "transparent", style: "cursor:pointer"}, svg);
      hover(hr, () => `<div class="t">${esc(mv.san)} (${mv.uci})</div>` + tipRow("Trained MLP", f4(mv.trained), "var(--s1)") + tipRow("Material baseline", f4(mv.baseline), "var(--s2)"));
      hr.addEventListener("click", () => { selMove = mv.uci; drawBoard(s); drawMoves(s); });
    });
  }
  const moveCard = document.getElementById("lMoveCard");
  function drawPos() {
    const s = L.samples[+posSel.value]; selMove = s.trained_choice;
    const san = u => (s.moves.find(m => m.uci === u) || {san: u}).san;
    document.getElementById("posNote").innerHTML = `${esc(s.note)} · ${s.side_to_move} to move · ${s.n_legal} legal moves · ★ trained pick <b>${esc(san(s.trained_choice))}</b>, ◆ baseline pick <b>${esc(san(s.baseline_choice))}</b> ` +
      (s.trained_choice === s.baseline_choice ? '<span class="badge ok">agree</span>' : '<span class="badge muted">differ</span>');
    drawBoard(s); drawMoves(s);
    addTable(moveCard, ["Move", "UCI", "Trained MLP", "Material baseline"], s.moves.map(m => [m.san, m.uci, f4(m.trained), f4(m.baseline)]));
  }
  posSel.addEventListener("change", drawPos);
  let drawn = false;
  document.querySelector('nav button[data-tab="local"]').addEventListener("click", () => { if (!drawn) { drawn = true; drawPos(); } else drawMoves(L.samples[+posSel.value]); });
  let rsz = null; addEventListener("resize", () => { if (!drawn) return; clearTimeout(rsz); rsz = setTimeout(() => drawMoves(L.samples[+posSel.value]), 120); });
})();
// deep link: #overview / #bot2 / #bot1 / #local
const hashBtn = document.querySelector(`nav button[data-tab="${location.hash.slice(1)}"]`);
if (hashBtn) hashBtn.click();
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
