# Two-Bot Chess Arena — From a 50K CPU MLP to a 3,200+ Elo C++17 LC0 Chess Transformer

An end-to-end experimental chess AI project comparing two fundamentally different paradigms — **LLM Reinforcement Learning (Bot 1)** vs. **Calibrated Neural Decision Models + C++17 MCTS-Solver (Bot 2)** — scaled from a 50K-parameter CPU starter MLP all the way to **`Bot 2 v9 FINAL BOSS`**, a **207.8M-parameter LC0 BT4 Chess Transformer** that **swept Stockfish 2500 (`6–0`)**, **defeated Stockfish 3000 (`4–2`) and max-`UCI_Elo` Stockfish 3190 (`4–2`)**, and **held full unrestricted Stockfish 16 (`50ms/move`) to 4 draws (`0W–4D–2L`)**.

---

## Headline Results

### Bot 2 — `v9 FINAL BOSS` Stockfish Showdown (Colab A100 80 GB, `14K–24K` Adaptive C++17 MCTS-Solver + Syzygy 3-4-5 WDL/DTZ)

| Opponent | Score (W–D–L) | Win % | Notes |
| :--- | :---: | :---: | :--- |
| **Stockfish 16 (`UCI_Elo 2500`)** | **`6 – 0 – 0`** | **100.0%** | Clean sweep |
| **Stockfish 16 (`UCI_Elo 2800`)** | `0 – 5 – 1` | 41.7% | 5 endgame draws |
| **Stockfish 16 (`UCI_Elo 3000`)** | **`4 – 0 – 2`** | **66.7%** | Defeated SF 3000 (~3,120 Elo perf) |
| **Stockfish 16 (`UCI_Elo 3190`, max)** | **`4 – 0 – 2`** | **66.7%** | Defeated max-Elo SF 3190 (~3,310 Elo perf) |
| **Stockfish 16 (Unlimited, `50ms/move`)** | **`0 – 4 – 2`** | **33.3%** | Held unrestricted SF 16 to 4 draws |
| **Stockfish 16 (Equal Nodes `16,000`)** | `0 – 3 – 3` | 25.0% | Zero-noise unrestricted SF 16 at 16K nodes |
| **Local Stockfish 19 (`UCI_Elo 2600`, RTX 5050)** | **`5 – 1 – 0`** | **91.7%** | Offline laptop GPU (`3K–5K` sims) |

* **Neural network (`v9` EMA on held-out `depth >= 25` Stockfish positions):** `val_brier = 0.01149`, **`Policy Top-1 = 51.1%`**, **`Policy Top-5 = 91.4%`**, `pol_ce = 1.415`.
* **Search speed (`v9` C++17 + A100):** **`844.6 ms/move`** for `14,000–24,000` adaptive simulations (`31.4%` Zobrist cache hit rate; only **`22.99 ms`** CPU time for 16,000 sims).

---

## Full Scaling Progression

### Bot 2 — Calibrated Decision Model → LC0 BT4 Chess Transformer

| Version | Architecture & Params | Hardware | Key Upgrades | Val Brier | Policy Top-1 / Top-5 | Best Stockfish Highlight |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| **Starter** | `CalibratedMLP` (49.6K) | CPU | 773-dim FEN features, whole-game split, Brier loss | `0.0583` | — | Local baseline |
| **v0** | 12-block 2D ResNet (11.95M) | T4 | `(18, 8, 8)` spatial planes, 240 Stockfish games | `0.0276` | — | `9.2 ms/move` (1-ply) |
| **v1** | 16-block SE-ResNet (36.93M) | L4 | Dual policy/value heads, canonical `board.mirror()`, 250K Lichess depth-20+ | `0.0171` | `31.4% / 65.2%` | `0–6` vs SF 1320 (no search) |
| **v2** | 24-block SE-ResNet (30.08M) | L4 | LC0 spatial factorized policy, 1M evals+puzzles, 320-sim MCTS | `0.0125` | `43.8% / 82.5%` | `1–1–4` vs SF 1600 |
| **v3** | 12L×768d LC0 Transformer (103.5M) | A100 | Smolgen 64×64 attention bias, SwiGLU, 2M pos, 800-sim MCTS | `0.0092` | `49.2% / 88.5%` | `5–1–0` vs SF 1600, `1–3–2` vs SF 2500 |
| **v4** | 12L×768d LC0 Transformer (103.5M) | A100 | +4M unseen pos, SF 2500 DAgger, 2,400-sim Pro MCTS + Zobrist | `0.0094` | `27.0% / 79.7%` | **`4–2–0` vs SF 2500**, `0–5–1` vs SF 2700 |
| **v8 C++** | 15L×1024d LC0 BT4 (207.8M) | A100 | **C++17 bitboard + MCTS rewrite**, 18ch (+50-move clock), WDL+MLH+4,168 moves, 8M unique pos | `0.0140` | `51.1% / 89.9%` | `5–1–0` vs SF 2500, `1–0–5` vs SF 2800, `0–2–4` vs SF 3000 |
| **v9 FINAL BOSS** | **15L×1024d LC0 BT4 EMA (207.8M)** | **A100** | **+10M Depth-25+ pos, `5×` Brier + WDL loss, EMA, Zero-Copy Arrow, C++ MCTS-Solver (Mate-in-2 + Proven Mate), Live Syzygy WDL/DTZ (Root+Leaf), MultiPV=3 DAgger** | **`0.0115`** *(depth≥25)* | **`51.1% / 91.4%`** | **`6–0–0` vs SF 2500, `4–0–2` vs SF 3000, `4–0–2` vs SF 3190, `0–4–2` vs Unlimited SF 16** |

### Bot 1 — LLM SFT + GRPO Reinforcement Learning (Stockfish Verifier Rewards)

| Model & Run | Hardware | Before SFT/RL | After SFT Warm-Start | After GRPO RL | Key Takeaway |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Qwen3-1.7B` (fp16, LoRA `r=64`, 80 steps)** | T4 | `0.0%` legal | `34.4%` (`wpl 0.358`) | `50.0%` (`wpl 0.256`) | SFT warm-start + `-1.2` stepping-stone reward broke GRPO cold-start collapse |
| **`Qwen3-1.7B` v3 (realistic games, 160 steps)** | T4 | `0.0%` legal | `35.4%` (`wpl 0.321`) | `35.4%` (`wpl 0.175`) | `-45%` move blunder loss on realistic boards |
| **`Qwen3-14B` v1 (bf16, LoRA `r=128`, 128 steps)** | A100 | `12.5%` legal | `52.1%` (`wpl 0.112`) | **`70.8%`** (`wpl 0.088`) | Peak first-try legality & accuracy (`737 ms/move`) |
| **`Qwen3-14B` v2 (300 GRPO steps)** | A100 | `14.1%` legal | `57.8%` (`wpl 0.142`) | `67.2%` (`wpl 0.155`) | Saved LoRA checkpoint; saturates around ~70% legality without board-native inductive bias |
| **`Qwen3-14B` Thinking Mode (`512` tok)** | A100 | `0.0%` legal (`38.6s/move`) | — | — | Burned all 512 tokens parsing FEN strings character-by-character |

---

## Key Engineering Breakthroughs

1. **Native C++17 Bitboard + MCTS-Solver (`chess_fast_v9.cpp`):**
   * Bit-exact legal move generator verified on all 5 Chess Programming Wiki Perft benchmarks (`12,151,656` nodes at **`38.3M nodes/sec`**).
   * Cut MCTS CPU overhead by **~200×** (**`22.99 ms` CPU for `16,000` sims** vs. `1,515 ms` in Python for `2,400` sims).
   * Includes **MCTS-Solver** (exact proven forced-mate propagation + instant Mate-in-1 & quiet Mate-in-2 root solver), **root-color-aware WDL contempt**, **LC0 PolicyTemperature (`1.15`)**, **gentler Root FPU (`0.15`)**, **MLH urgency**, **Adaptive `14K–24K` search budget**, and **live Syzygy 3-4-5 WDL/DTZ probing inside both the root and MCTS leaves**.
2. **Zero-Copy PyArrow + OpenMP C++ Data Pipeline:**
   * Passes raw Arrow UTF-8 byte buffers and offsets straight to OpenMP C++ with built-in C++ hash deduplication — parsing **`1,650,000` Depth-25+ positions in `6.4 seconds`** (down from `731.6 seconds` in Python — **114× faster**).
3. **A100 `bf16` Fused SDPA & Single-Kernel EMA:**
   * Casting `rel_pos_bias.to(q.dtype)` unlocked fused `mem_efficient_sdp` CUDA kernels (fixing a silent `fp32` fallback), paired with `torch._foreach_lerp_` single-kernel EMA and deterministic live VRAM sizing (`BATCH_SIZE = 1664`).
4. **Surgical Stockfish-Killer MultiPV=3 DAgger vs. Small-Scale Self-Play RL:**
   * Under finite compute, 4 generations of 64-game self-play RL (`24,363` noisy positions) drifted `val_brier` upward (`0.0140 → 0.0161`), whereas 36 targeted games vs. SF 2800–3190 labeled by 4 parallel Depth-16 MultiPV=3 Stockfish teachers (`1,996` critical positions) improved held-out `pol_ce` with zero catastrophic forgetting.

---

## Repository Contents

* **Core C++17 Engine:** `chess_fast_v9.cpp` (final MCTS-Solver + Zero-Copy Arrow engine) & `chess_fast.cpp` (v8 engine + parallel self-play pool)
* **Local GPU Arena & Starter Suite:** `local_boss_arena.py`, `board_env.py`, `eval_harness.py`, `decision_bot.py`, `train_decision_bot.py`, `llm_bot.py`, `arena.py`
* **Interactive Offline Dashboard:** `training_visualizer.py` → `training_dashboard.html` (standalone zero-CDN HTML comparing all 7 real Bot 2 runs + 4 Bot 1 runs + Stockfish Elo ladders)
* **Colab Training Notebooks:** `bot2_alphazero_v9_final_boss_a100.ipynb` (final flagship) plus the full `v0 → v8` and Bot 1 `Qwen3` notebook archive
* **Metrics JSON Archive:** All raw GPU evaluation & ladder JSONs (`bot2_v9_final_boss_195m_metrics.json`, `bot2_v8_cpp_195m_a100_metrics.json`, `bot2_lc0_v4_a100_metrics.json`, `bot2_lc0_bt4_a100_metrics.json`, etc.)
* **Final Bot Weights (`793 MB`):** Hosted as a binary asset (`bot2_v9_boss_195m_ema_best.pt`) on the **GitHub Release (`v1.0-final-boss`)** so the Git repository stays fast and lightweight to clone.

---

## Quickstart — Running `Bot 2 v9 FINAL BOSS` Locally

1. **Download the final checkpoint** [`bot2_v9_boss_195m_ema_best.pt` (`793 MB`)](https://github.com/abedeenhanzalah/two-bot-chess-arena/releases/tag/v1.0-final-boss) from the **`v1.0-final-boss` GitHub Release** into the project root.
2. **Compile the C++17 engine:**
   ```bash
   # Linux / macOS
   g++ -O3 -march=native -fopenmp -shared -fPIC -std=c++17 chess_fast_v9.cpp -o libchess_fast_v9.so

   # Windows (MinGW64)
   g++ -O3 -march=native -fopenmp -shared -std=c++17 chess_fast_v9.cpp -o chess_fast_v9.dll -static-libgcc -static-libstdc++
   ```
3. **Install dependencies** (`PyTorch` with CUDA + `python-chess` + `numpy`):
   ```bash
   pip install -r requirements.txt
   ```
4. **Benchmark or run a Stockfish Elo gauntlet on your GPU:**
   ```bash
   python local_boss_arena.py --mode bench --min-sims 6000 --max-sims 10000
   python local_boss_arena.py --mode elo --min-sims 6000 --max-sims 10000 --pairs 4
   ```
5. **View the offline dashboard:** Open `training_dashboard.html` directly in any browser (or regenerate via `python training_visualizer.py`).
