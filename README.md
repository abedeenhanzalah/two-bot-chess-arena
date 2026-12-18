# Two-Bot Chess Arena

A set of chess AI experiments comparing two approaches to move selection:

1. **Bot 1 (LLM + RL):** Fine-tuning Qwen3 (1.7B and 14B) with SFT and GRPO against Stockfish verifier rewards.
2. **Bot 2 (Neural Policy/Value + Search):** Scaling a board-native model from a 50K CPU MLP to a 207.8M-parameter LC0 BT4-style transformer paired with a C++17 bitboard engine and MCTS-Solver.

## Evaluation Summary

### Bot 2 (v9: 207.8M LC0 BT4 + C++17 MCTS-Solver + Syzygy 3-4-5)

Evaluated on an A100 80 GB with an adaptive 14K-24K simulation budget per move (mean latency 844.6 ms/move; 22.99 ms CPU time per 16K simulations; 31.4% Zobrist cache hit rate). Match counts are small (6 games per Stockfish rung, color-swapped), so treat the Elo numbers as directional rather than tight estimates.

| Opponent | Result (W-D-L) | Score | Notes |
| :--- | :---: | :---: | :--- |
| Stockfish 16 (`UCI_Elo 2500`) | 6-0-0 | 100.0% | A100, 14K-24K sims |
| Stockfish 16 (`UCI_Elo 2800`) | 0-5-1 | 41.7% | A100, 14K-24K sims |
| Stockfish 16 (`UCI_Elo 3000`) | 4-0-2 | 66.7% | A100, 14K-24K sims |
| Stockfish 16 (`UCI_Elo 3190`) | 4-0-2 | 66.7% | A100, max `UCI_Elo` setting |
| Stockfish 16 (Unlimited, 50 ms/move) | 0-4-2 | 33.3% | Unrestricted SF 16 |
| Stockfish 16 (Equal nodes, 16K) | 0-3-3 | 25.0% | Unrestricted SF 16 at 16K nodes |
| Stockfish 19 (`UCI_Elo 2600`, local) | 5-1-0 | 91.7% | RTX 5050, 3K-5K sims |

Held-out validation metrics on depth >= 25 Stockfish positions: `val_brier = 0.01149`, Policy Top-1 = `51.1%`, Policy Top-5 = `91.4%`, `pol_ce = 1.415`.

### Bot 2 Scaling History

| Version | Architecture | Params | Hardware | Val Brier | Policy Top-1 / Top-5 | Main Changes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Starter | `CalibratedMLP` | 49.6K | CPU | 0.0583 | - | 773-dim FEN features, Brier loss |
| v0 | 12-block 2D ResNet | 11.95M | T4 | 0.0276 | - | `(18, 8, 8)` spatial planes, 1-ply search |
| v1 | 16-block SE-ResNet | 36.93M | L4 | 0.0171 | 31.4% / 65.2% | Dual policy/value heads, canonical board mirroring |
| v2 | 24-block SE-ResNet | 30.08M | L4 | 0.0125 | 43.8% / 82.5% | Factorized spatial policy, 1M positions, 320-sim MCTS |
| v3 | 12L x 768d Transformer | 103.5M | A100 | 0.0092 | 49.2% / 88.5% | Smolgen attention bias, SwiGLU, 800-sim MCTS |
| v4 | 12L x 768d Transformer | 103.5M | A100 | 0.0094 | 27.0% / 79.7% | +4M positions, SF 2500 DAgger, 2,400-sim MCTS + Zobrist |
| v8 | 15L x 1024d LC0 BT4 | 207.8M | A100 | 0.0140 | 51.1% / 89.9% | C++17 bitboard + MCTS rewrite, WDL + MLH heads, 8M positions |
| v9 | 15L x 1024d LC0 BT4 (EMA) | 207.8M | A100 | 0.0115 | 51.1% / 91.4% | +10M depth-25+ positions, MCTS-Solver, Syzygy WDL/DTZ, MultiPV=3 DAgger |

### Bot 1 (Qwen3 SFT + GRPO)

| Model & Run | Hardware | Base Legal % | Post-SFT | Post-GRPO | Observation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Qwen3-1.7B (LoRA r=64, 80 steps) | T4 | 0.0% | 34.4% (wpl 0.358) | 50.0% (wpl 0.256) | SFT warm-start + shaped legality penalty avoided GRPO collapse |
| Qwen3-1.7B v3 (160 steps) | T4 | 0.0% | 35.4% (wpl 0.321) | 35.4% (wpl 0.175) | Lower move blunder loss (-45%) on game positions |
| Qwen3-14B v1 (LoRA r=128, 128 steps) | A100 | 12.5% | 52.1% (wpl 0.112) | 70.8% (wpl 0.088) | Best first-try legality and win-prob loss (737 ms/move) |
| Qwen3-14B v2 (300 GRPO steps) | A100 | 14.1% | 57.8% (wpl 0.142) | 67.2% (wpl 0.155) | Legality plateaued near ~70% without spatial board priors |
| Qwen3-14B Thinking (512 tokens) | A100 | 0.0% | - | - | Exhausted token budget parsing FEN strings |

## Implementation Notes

- **C++17 Bitboard & MCTS-Solver (`cpp/chess_fast_v9.cpp`):** Bitboard move generator checked against all 5 Chess Programming Wiki perft suites (12,151,656 nodes at 38.3M nodes/sec). Moving tree traversal and encoding out of Python cut MCTS CPU overhead from ~1,515 ms (2,400 sims) to 22.99 ms (16,000 sims). Includes proven mate backpropagation, root mate-in-1/mate-in-2 checks, policy temperature scaling (`1.15`), root FPU (`0.15`), and Syzygy 3-4-5 WDL/DTZ probing at root and leaves.
- **Data Ingestion:** Passes raw PyArrow UTF-8 buffers and offsets directly into an OpenMP C++ parser with in-memory hash deduplication, reducing parsing time for 1.65M depth-25+ positions from 731.6 s in Python to 6.4 s.
- **PyTorch A100 Training:** Casting `rel_pos_bias` to `q.dtype` avoids a silent `fp32` fallback in `scaled_dot_product_attention`, enabling fused `bf16` kernels alongside `torch._foreach_lerp_` EMA updates.
- **DAgger vs. Small-Scale Self-Play:** Four generations of 64-game self-play (24,363 positions) drifted `val_brier` from 0.0140 to 0.0161 under limited compute. Replacing that with 36 targeted games against Stockfish 2800-3190 labeled by Depth-16 MultiPV=3 (1,996 positions) improved held-out policy cross-entropy without regression.

## Repository Layout

```text
cpp/                    C++17 bitboard, MCTS-Solver, and Arrow parser (v8, v9)
metrics/                Raw JSON logs for all Bot 1 and Bot 2 GPU runs
notebooks/              Colab training notebooks (v0 through v9 and Qwen3 RL)
docs/                   Offline interactive dashboard (training_dashboard.html)
local_boss_arena.py     Local GPU benchmark and Stockfish gauntlet runner
training_visualizer.py  Rebuilds docs/training_dashboard.html from metrics/*.json
arena.py, board_env.py, decision_bot.py, train_decision_bot.py, eval_harness.py, llm_bot.py
```

The v9 EMA checkpoint (`bot2_v9_boss_195m_ema_best.pt`, 793 MB) is hosted in the [`v1.0-final-boss` GitHub Release](https://github.com/abedeenhanzalah/two-bot-chess-arena/releases/tag/v1.0-final-boss).

## Build and Run

1. Download `bot2_v9_boss_195m_ema_best.pt` from the release page into the repo root.
2. Compile the C++17 shared library:
   ```bash
   # Linux / macOS
   g++ -O3 -march=native -fopenmp -shared -fPIC -std=c++17 cpp/chess_fast_v9.cpp -o libchess_fast_v9.so

   # Windows (MinGW64)
   g++ -O3 -march=native -fopenmp -shared -std=c++17 cpp/chess_fast_v9.cpp -o chess_fast_v9.dll -static-libgcc -static-libstdc++
   ```
3. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run a local benchmark or Stockfish gauntlet:
   ```bash
   python local_boss_arena.py --mode bench --min-sims 6000 --max-sims 10000
   python local_boss_arena.py --mode elo --min-sims 6000 --max-sims 10000 --pairs 4
   ```
5. To regenerate the offline dashboard:
   ```bash
   python training_visualizer.py
   ```
