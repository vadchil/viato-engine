# ViatoEngine V3

**Human-like Neural Chess Engine (`Elo 1000–3000`)** compiled to a zero-dependency **WebAssembly (`.wasm`)** binary (`1.12 MB` lightweight default with embedded `ViatoNet V2`, or `6.22 MB` / `8.30 MB` standalone with embedded `ViatoNet V3` INT8) with universal **JavaScript / TypeScript / Web Worker / UCI CLI** wrappers — trained **100% on real Lichess and Chess.com human games** (`0% Stockfish` code, `0% Stockfish` labels).

Unlike traditional engines that weaken a superhuman alpha-beta search with artificial blunders, ViatoEngine models **how real humans actually choose moves**: neural human intuition (**`ViatoNet V3` 6-layer Transformer, `48.82%` Top-1 / `76.81%` Top-3 on unseen Chess.com**, plus lightweight **`ViatoNet V2`** fallback), **Depth-Adaptive PUCT** with a **32,768-slot Zobrist TT cache**, **Multi-PV insight with motifs**, **context-aware strategy** (*winning → simplify, losing → complicate, endgame → activate*), **psychological mood & in-game tilt**, and **time-pressure degradation** (`<8s` panic mode).

---

## Key Features

- **Dual Zero-Stockfish Neural Core (V3 Transformer + V2 Embedded):**
  - **`ViatoNet V3` (`5.85M` runtime params, `5.82 MB` INT8 `VIATNET3`):** 6-layer Pre-Norm 64-Square Chess Transformer (`d_model=256`, `8` heads, `ffn=768`, `15×15` 2D relative bias, AdaLN 10-bracket Elo `1050–3000`) with `32/32` Top-1 parity against PyTorch FP32 in WASM SIMD128. Available as a standalone 1-file bundle (`viato-v3-standalone.js`), embedded WASM (`viato-v3.wasm`), or lazy-loaded `viato-v3-int8.bin` on [GitHub Releases (`v3.0.0`)](https://github.com/vadchil/viato-engine/releases/tag/v3.0.0).
  - **`ViatoNet V2` (`378,836` params, `739.9 KB` FP16, embedded in `dist/`):** Sparse 768-dim piece-square encoder with FiLM Elo conditioning and rank-24 bilinear `From × To` policy head for instant `~6–10 ms` boot when offline or bandwidth-constrained.
- **Elo `1000–3000` & Cross-Platform Calibration:**
  - Continuous rating scaling from Beginner to Super-GM with `lichess`, `chesscom`, and `fide` calibration curves.
- **Depth-Adaptive PUCT, 32K TT Cache & Multi-PV Insight (`src/search.h`, `src/tt.h`):**
  - Dynamically adjusts simulation budget (`trivial / routine / complex / critical` + mid-search extension) with separate V3-tuned budgets (`1` sim @ 1000 Elo → `32` sims @ 3000 Elo, cap `48`, panic `<8s` cap `2`) and root NN evaluation reuse.
  - **`32,768`-slot Zobrist Transposition Table** (`NN_CACHE_BITS=15`) with platform-aware keys in V3 mode.
  - Returns `1–5` ranked **Multi-PV lines** with SAN/UCI PV, WDL bars, human playability, and 15 detected tactical/positional motifs.
- **Context-Aware Strategy Layer (`src/strategy.h`):**
  - Safety-bounded candidate re-ranking on top of ViatoNet + PUCT:
    - **Winning (`>= +145 cp` / `+200` mat) → `simplify`**: prioritizes piece/queen trades, resolves pawn tension, consolidates safely.
    - **Losing (`<= -145 cp` / `-200` mat) → `complicate`**: keeps pieces on board, boosts king-zone attacks, forks, open files, and active counterplay.
    - **Endgame (`phase <= 0.30`) → `endgame`**: activates king toward center/passed pawns, rewards opposition, pushes passed pawns.
- **Psychological Mood, In-Game Tilt & Time Pressure (`src/mood.h`):**
  - **Session Mood**: `focused` (`<0.85`), `normal` (`0.85–1.10`), `distracted` (`1.10–1.35`), `tilted` (`>1.35`).
  - **In-Game Mood Shift**: detects evaluation swings turn-by-turn — own blunders increase tilt; opponent blunders sharpen focus.
  - **Clock Pressure**: `>30s` **Normal**, `8–30s` **Stress**, and `<8s` **Panic** (aborts deep calculation in favor of fast pattern-recognition intuition with `<1s` move times).
- **Elo-Conditioned Human Opening Book (`239.2 KB`, `6,118` entries / `3,686` positions):**
  - Smoothly interpolates authentic human opening frequencies for any continuous Elo.
- **Zero Dependencies & Instant Boot (`~6 ms`):**
  - Runs everywhere: Browser (ES Module or single-file `<script>` over `file://`), Web Worker, Node.js (ESM & CommonJS `createSync`), Deno, Bun, and UCI GUIs.

---

## Quick Start

### 1. ES Module (Node.js, Browser, Vite, Next.js)

```js
import { ViatoEngine } from "./dist/viato-engine.js";

const engine = await ViatoEngine.create({
  elo: 1900,
  platform: "lichess",    // "lichess" | "chesscom" | "fide"
  style: "balanced",      // "balanced" | "aggressive" | "solid" | "tactical" | "positional"
  timeControl: "blitz",   // "bullet" | "blitz" | "rapid"
  mood: "random",         // "random" or explicit float 0.60..1.75 (default 1.0)
  multiPv: 3,             // 1..5 ranked insight lines
  enableAdaptive: true,   // Depth-Adaptive complexity scaling & mid-search extension
  enableStrategy: true,   // Winning->Simplify | Losing->Complicate | Endgame->Activate
  enableMood: true,       // Session Mood + In-Game Tilt + Time Pressure
  // weightsUrl: "./data/viato-v3-int8.bin", // Optional ViatoNet V3 INT8 upgrade
});

engine.setPosition("startpos", ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4"]);

const move = engine.think({
  timeLeftMs: 45000,      // >30s normal | 8-30s stress | <8s panic
  incMs: 2000,
  applyMove: true,
});

console.log({
  move: move.san,         // e.g. "Nf6"
  uci: move.uci,          // e.g. "g8f6"
  evalCp: move.evalCp,
  wdl: move.wdl,          // [winProb, drawProb, lossProb]
  thinkTimeMs: move.thinkTimeMs,
  strategy: move.strategy,
  psychology: move.psychology,
  candidates: move.candidates,
});
```

### 2. Single-File Browser Bundle (`<script>` or `file://`, No Server Required)

```html
<script src="./dist/viato-standalone.js"></script>
<script>
  ViatoEngine.create({ elo: 1700, mood: 0.80 }).then((engine) => {
    const res = engine.bestMoveFromFen(
      "r2q1rk1/pp2pp1p/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3K2R w KQ - 0 10",
      { useBook: false, timeLeftMs: 120000 }
    );
    console.log(res.san, res.strategy.mode, res.psychology.state);
  });
</script>
```

### 3. CommonJS (Synchronous or Async in Node.js)

```js
const { ViatoEngine } = require("./dist/viato-engine.cjs");

const engine = ViatoEngine.createSync({ elo: 2100, style: "positional" });
const res = engine.think({ timeLeftMs: 60000 });
console.log(res.san, res.evalCp, res.strategy.mode);
```

### 4. Web Worker (Non-Blocking Browser UI)

```js
const worker = new Worker("./dist/viato-worker.js", { type: "module" });
worker.onmessage = (e) => console.log(e.data);
worker.postMessage({ id: 1, type: "init", payload: { elo: 1850, mood: "random" } });
worker.postMessage({ id: 2, type: "think", payload: { timeLeftMs: 15000, applyMove: true } });
```

### 5. UCI Protocol CLI (CuteChess, Arena, BanksiaGUI, Lichess-Bot)

```bash
node dist/viato-uci.js
```

Supported UCI options:
- `UCI_Elo` (`1000`–`3000`)
- `MultiPV` (`1`–`5`, default `3`)
- `Platform` (`lichess | chesscom | fide`)
- `Personality` (`balanced | aggressive | solid | tactical | positional`)
- `TimeControl` (`bullet | blitz | rapid`)
- `DepthAdaptive` (`true | false`)
- `EnableStrategyLayer` (`true | false`)
- `EnableMoodSystem` (`true | false`)
- `SessionMood` (`60`–`175`, divided by 100 → `0.60`–`1.75`)
- `OwnBook` (`true | false`)
- `SimulateThinkTime` (`true | false`)

### 6. Interactive Browser Demo

Open `demo/index.html` directly in any browser (works over `file://` or [GitHub Pages](https://vadchil.github.io/viato-engine/)) to play against ViatoEngine V3 with **Multi-PV lines & motifs**, **Depth-Adaptive budget & TT cache**, **Strategy Layer**, **Mood/Tilt & Clock Pressure (`>30s / 8–30s / <8s`)**, **Cross-Elo Intuition (`1050–2900`)**, scenario presets, and **Load weights** (`.bin`) or `?weights=<url>` (for CORS-enabled HTTP/HTTPS URLs).

---

## API Reference

### `ViatoEngine.create(options?)` / `ViatoEngine.createSync(options?)` (CJS & Standalone)

| Option | Type | Default | Description |
|---|---|---|---|
| `elo` | `number` | `1600` | Target human rating (`1000`–`3000`, continuous). |
| `platform` | `string \| number` | `"lichess"` | `"lichess"`, `"chesscom"`, or `"fide"`. |
| `style` | `string \| number` | `"balanced"` | `"balanced"`, `"aggressive"`, `"solid"`, `"tactical"`, or `"positional"`. |
| `timeControl` | `string \| number` | `"blitz"` | `"bullet"`, `"blitz"`, or `"rapid"`. |
| `mood` | `number \| "random"` | `1.0` | Initial session mood (`<0.85` focused, `0.85–1.10` normal, `1.10–1.35` distracted, `>1.35` tilted). |
| `multiPv` | `number` | `3` | Number of ranked Multi-PV insight lines (`1`–`5`). |
| `useBook` | `boolean` | `true` | Enable Elo-conditioned human opening book. |
| `enableAdaptive` | `boolean` | `true` | Enable Depth-Adaptive complexity scaling & mid-search extension. |
| `enableStrategy` | `boolean` | `true` | Enable Context-Aware Strategy Layer. |
| `enableMood` | `boolean` | `true` | Enable Psychological Mood, In-Game Tilt & Time Pressure. |
| `seed` | `number \| bigint` | random | Deterministic PRNG seed for reproducible runs. |
| `wasmUrl` / `wasmBytes` | `string \| URL \| Uint8Array` | bundled | Optional custom WASM location or preloaded bytes. |
| `weightsUrl` / `weightsBytes` / `weightsPath` | `string \| URL \| Uint8Array` | embedded V2 | Optional `viato-v3-int8.bin` (or custom) weights (`weightsPath` is CJS-only). |

### Core Methods

| Method | Returns | Description |
|---|---|---|
| `newGame()` | `this` | Resets board to startpos and clears in-game tilt history (keeps session mood baseline). |
| `setFen(fen)` / `getFen()` | `this` / `string` | Sets or reads current FEN position. |
| `setPosition(fen?, moves?)` | `this` | Sets `"startpos"` or FEN and applies UCI/SAN move list. |
| `move(uciOrSan)` / `playMoves(list)` | `boolean` / `number` | Applies one or more UCI/SAN moves. |
| `getLegalMoves()` | `Array<{ uci, san }>` | Returns all legal moves in the current position. |
| `getGameStatus()` | `{ code, status, isOver }` | Detects `ongoing`, `checkmate`, `stalemate`, `draw_50move`, `draw_insufficient`, `draw_repetition`. |
| `setElo(elo)` / `setPlatform(p)` / `setStyle(s)` / `setTimeControl(tc)` | `this` | Updates default search profile dynamically. |
| `setMood(val \| "random")` / `getMood()` | `this` / `ViatoMoodInfo` | Sets or inspects `{ sessionMood, currentMood, state, lastShift, blunderStreak }`. |
| `loadCustomWeights(bytes)` / `loadWeightsFromUrl(url)` | `boolean` / `Promise<boolean>` | Loads `VIATNET3` (`viato-v3-int8.bin`) or `VIATNET2` weights at runtime and updates `hasV3Weights`. |
| `inspectPolicy({ elo?, temperature? })` | `ViatoPolicyInspection` | Raw ViatoNet (V3 if loaded, else V2) human intuition & WDL (no tree search). |
| `think(options?)` | `ViatoSearchResult` | Runs full human search (Book → Tactical Vision → PUCT → Strategy Layer → Mood/Panic sampling). |
| `bestMoveFromFen(fen, options?)` | `ViatoSearchResult` | Convenience helper combining `setFen` + `think`. |

### `think()` Result Schema

```json
{
  "uci": "e1c1",
  "san": "O-O-O",
  "elo": 2000,
  "evalCp": 369,
  "wdl": [0.712, 0.114, 0.174],
  "entropy": 1.642,
  "thinkTimeMs": 5120,
  "computeMs": 19.4,
  "nodes": 432,
  "depth": 9,
  "fromBook": false,
  "strategy": {
    "mode": "simplify",
    "reason": "Winning advantage: prioritizing piece trades, tension reduction, and low-risk conversion",
    "phase": 0.677,
    "materialCp": 330,
    "promoted": "Nxc6",
    "demoted": ""
  },
  "psychology": {
    "sessionMood": 1.0,
    "mood": 0.96,
    "state": "normal",
    "shift": -0.04,
    "timePressure": "normal",
    "panicMode": false
  },
  "pv": ["e1c1", "c6d4", "e3d4"],
  "candidates": [
    {
      "uci": "e1c1",
      "san": "O-O-O",
      "prob": 0.89,
      "prior": 0.24,
      "q": 0.77,
      "visits": 198,
      "strategyDelta": 0.583,
      "rankBefore": 2,
      "rankAfter": 1,
      "tag": "promoted"
    }
  ]
}
```

---

## Architecture Overview

| Layer | Source File | Role |
|---|---|---|
| **1. Bitboard Core** | `src/chess.h` | Legal move generation, magic-free fast sliders, SEE, Zobrist hashing, SAN/UCI/FEN (`6/6` Perft PASS, `276.6 Mnodes/s`). |
| **2. Feature Extractor** | `src/features.h` | 768 sparse PSQ + 40 position/clock/TC context + 56 relational move features (`last_to` proximity/attack/escape, trades, tension, king activation). |
| **3. ViatoNet V3 / V2** | `src/nn_v3.h`, `src/v3_format.h`, `src/nn.h` | V3: 5.85M-param 6-layer INT8 Transformer (`5.82 MB`, AdaLN Elo `1050–3000`, `15×15` 2D relative bias, SIMD128). V2: 378.8K-param FP16 embedded fallback (`739.9 KB`). |
| **4. Opening Book** | `src/book.h` | Elo-interpolated binary opening book (`6,118` entries across `3,686` positions) + empirical `[%clk]` think-time stats. |
| **5. TT / NN Cache** | `src/tt.h` | `32,768`-slot (`NN_CACHE_BITS=15`) static zero-malloc Zobrist cache reusing NN policy/value and qsearch across transpositions. |
| **6. Strategy Layer** | `src/strategy.h` | Safety-bounded context re-ranking (`simplify` / `complicate` / `endgame`) with transparent before/after candidate ranks. |
| **7. Psychology & Clock** | `src/mood.h` | Session mood, turn-by-turn tilt/focus shifts from eval deltas, and `>30s / 8–30s / <8s` cognitive degradation. |
| **8. Cognitive PUCT** | `src/search.h` | Policy-guided MCTS with Elo-scaled (and V3-tuned) node budget, Depth-Adaptive extension, Multi-PV motifs, root eval reuse, and human think-time synthesis. |
| **9. Freestanding WASM** | `src/wasm_api.c` | `-nostdlib` C11 WASM exports with static arena allocation, auto-detection of embedded `VIATNET3`/`VIATNET2` weights, and zero heap fragmentation. |

---

## Deep Benchmark: 160,000 Strictly Unseen Human Turns (V1 vs V2)

Evaluated on **160,000 strictly unseen turns** from **2,850 Lichess games** (`2026-01` & `2026-03` archives — **0% overlap** with training data or opening book, **0% Stockfish**). `Hyb` = Full Engine (Opening Book + Neural Policy).

### By Time Control

| Split | Unseen Turns | V1 Top-1 / Top-3 | V2 Top-1 / Top-3 | Gain (V2 − V1) | V2 Full-Engine (Hyb) | Policy Loss (V1 → V2) |
|---|---:|---:|---:|---:|---:|---:|
| **Overall** | **160,000** | 40.49% / 67.84% | **42.00% / 69.75%** | **+1.51% / +1.91%** | **42.17% / 69.82%** | 1.9706 → **1.8972** |
| **Bullet** | 61,589 | 40.45% / 67.26% | **42.14% / 69.53%** | **+1.68% / +2.27%** | **42.24% / 69.50%** | 1.9969 → **1.9125** |
| **Blitz** | 61,924 | 40.32% / 67.87% | **41.63% / 69.59%** | **+1.31% / +1.72%** | **41.84% / 69.70%** | 1.9621 → **1.8935** |
| **Rapid** | 36,487 | 40.84% / 68.77% | **42.38% / 70.41%** | **+1.54% / +1.64%** | **42.59% / 70.55%** | 1.9403 → **1.8776** |

### By Elo Bracket (`1050`–`2500+`)

| Bracket Elo | Unseen Turns | V1 Top-1 / Top-3 | V2 Top-1 / Top-3 | Gain (V2 − V1) | Policy Loss (V1 → V2) |
|---|---:|---:|---:|---:|---:|
| **~1050** | 19,417 | 40.25% / 67.80% | **41.74% / 68.94%** | +1.48% / +1.14% | 1.9874 → **1.9211** |
| **~1250** | 21,905 | 40.37% / 67.71% | **42.06% / 69.50%** | +1.68% / +1.79% | 1.9845 → **1.9187** |
| **~1450** | 22,000 | 40.08% / 67.37% | **41.49% / 69.74%** | +1.41% / +2.37% | 1.9912 → **1.9190** |
| **~1650** | 22,000 | 41.17% / 68.66% | **42.69% / 70.53%** | +1.52% / +1.87% | 1.9461 → **1.8714** |
| **~1850** | 22,000 | 41.30% / 68.67% | **43.02% / 71.05%** | +1.72% / +2.38% | 1.9290 → **1.8573** |
| **~2050** | 20,798 | 40.73% / 67.93% | **41.98% / 69.63%** | +1.25% / +1.70% | 1.9618 → **1.8828** |
| **~2250** | 18,471 | 40.00% / 67.20% | **41.32% / 69.02%** | +1.33% / +1.82% | 1.9894 → **1.9071** |
| **~2500+** | 13,409 | 39.53% / 66.90% | **41.23% / 69.16%** | +1.70% / +2.25% | 1.9852 → **1.9081** |

### By Human Clock Pressure (`[%clk]`)

| Clock Remaining | Unseen Turns | V1 Top-1 / ValueLoss | V2 Top-1 / ValueLoss | Policy Loss (V1 → V2) |
|---|---:|---:|---:|---:|
| **`>30s` Normal** | 131,379 | 40.52% / 0.8148 | **42.16%** / 0.8194 | 1.9688 → **1.8921** |
| **`8–30s` Stress** | 21,704 | 41.02% / 0.8407 | **41.98%** / **0.8107** | 1.9441 → **1.8933** |
| **`<8s` Panic** | 6,917 | 38.25% / 0.9636 | **38.95%** / **0.7998** | 2.0866 → **2.0070** |

* **WDL Brier Score:** `0.2176` (V1) → **`0.2149`** (V2).

### Head-to-Head WASM Elo Ladder Calibration (`68` Full Games)

| Matchup | Games | Higher Elo Score | Est. dElo | W / D / L | Checkmates | Status |
|---|---:|---:|---:|---|---:|---|
| **1400 vs 1000** | 16 | 16.0 / 16 (**100.0%**) | +600 | +16 =0 -0 | 16 | PASS |
| **1800 vs 1400** | 16 | 14.0 / 16 (**87.5%**) | +338 | +12 =4 -0 | 12 | PASS |
| **2200 vs 1800** | 14 | 10.5 / 14 (**75.0%**) | +191 | +9 =3 -2 | 11 | PASS |
| **2500 vs 2200** | 12 | 11.0 / 12 (**91.7%**) | +417 | +10 =2 -0 | 9 | PASS |
| **2200 vs 1000** | 10 | 10.0 / 10 (**100.0%**) | +600 | +10 =0 -0 | 10 | PASS |

---

## V3 Release: ViatoNet V3 (`VIATNET3` INT8) vs V2 Baseline on Unseen Chess.com

Evaluated on strictly unseen Chess.com games (`1,864` games, `2026/10` & `2026/11`, `0%` Stockfish, `0%` Lichess overlap). **ViatoNet V3** is a 6-layer Pre-Norm 64-Square Chess Transformer (`d_model=256`, `8` heads, `ffn=768`, 2D relative bias `15×15`, AdaLN 10-bracket Elo `1050–3000`, `5.85M` runtime params, **`5.82 MB` / `6,100,704 B` INT8**), trained for 6 epochs on `~3.01M` combined human turns (Chess.com + Lichess V2) with `fp16+gradscaler` on Kaggle T4.

| Split | V3 Turns | V3 Top-1 / Top-3 | V2 Cal Top-1 / Top-3 (`141,834` turns) | Delta (V3 − V2) |
|---|---:|---:|---:|---:|
| **OVERALL** | **142,470** | **48.82% / 76.81%** | 42.24% / 69.77% | **+6.58% / +7.04%** |
| **Bullet** | 62,218 | **48.41% / 76.24%** | 42.21% / 69.46% | +6.20% / +6.78% |
| **Blitz** | 52,292 | **49.25% / 77.23%** | 42.29% / 69.98% | +6.96% / +7.25% |
| **Rapid** | 27,960 | **48.95% / 77.27%** | 42.21% / 70.05% | +6.74% / +7.22% |
| **`<8s` Panic** | 7,637 | **47.32% / 75.85%** | 38.45% / 66.73% | **+8.87% / +9.12%** |
| **`8–30s` Stress** | 24,531 | **49.40% / 77.42%** | 41.50% / 69.07% | +7.90% / +8.35% |
| **`>30s` Normal** | 110,302 | **48.80% / 76.74%** | 42.52% / 70.06% | +6.28% / +6.68% |

* **Policy Loss:** `1.8825` (V2 Cal) → **`1.60752`** (V3)
* **WDL Brier Score:** `0.2074` (V2 Cal) → **`0.19627`** (V3)
* **WASM INT8 Parity (`32` golden positions vs PyTorch FP32):** **`32/32` Top-1 match**, `maxSqErr=0.00000`, `maxGlErr=0.00001`, `maxWdlErr=0.00847`, `meanTop1LogitDiff=0.0101`.
* **Runtime Tuning:** Automatic V3 PUCT budget scales from `1` sim (`1000` Elo) to `32` sims (`3000` Elo, capped at `48` with depth-adaptive extension), root NN evaluation is reused across expansion, and the Zobrist TT cache holds **`32,768` slots** (`NN_CACHE_BITS=15`).

### Prebuilt Release Bundles (`v3.0.0`)

All ready-to-use formats (with SHA-256 checksums) are published on [GitHub Releases (`v3.0.0`)](https://github.com/vadchil/viato-engine/releases/tag/v3.0.0):

| Bundle | Files | Size | Notes |
|---|---|---:|---|
| **Standalone V3 (1 file)** | `viato-v3-standalone.js` | `8.30 MB` | WASM + V3 INT8 + book in Base64; drop-in `<script src>`, works over `file://`, no CORS. |
| **V3 Embedded (WASM + JS)** | `viato-v3.wasm`, `viato-v3.js`, `viato-v3.cjs` | `6.22 MB` (`.wasm`) | V3 INT8 + book embedded directly; `hasV3Weights === true` at boot, no separate `.bin`. |
| **Lightweight Default (`dist/`)** | `viato-engine.wasm`, `viato-standalone.js`, wrappers + `viato-v3-int8.bin` | `1.12 MB` (`.wasm`) | V2 embedded for instant boot; optionally lazy-load `viato-v3-int8.bin` (`5.82 MB`). |

```js
import { ViatoEngine } from "./dist/viato-engine.js";

// Option A: load during create() (URL or local file path in Node.js)
const engine = await ViatoEngine.create({
  elo: 2400,
  platform: "chesscom",
  weightsUrl: "./data/viato-v3-int8.bin",
});

// Option B: lazy-load after instant V2 boot
const lazy = await ViatoEngine.create({ elo: 2400 });
await lazy.loadWeightsFromUrl("./data/viato-v3-int8.bin");
console.log(lazy.hasV3Weights); // true
```

---

## Development, Testing & Rebuilding

### Run Tests & Examples

```bash
npm test              # Runs 65 checks: 21 core WASM + 15 V2 + 13 V3 + 16 V3 runtime & golden parity
npm run example:basic # Runs basic Node.js usage demo
npm run example:game  # Runs simulated Blitz game loop with live mood & strategy telemetry
npm run benchmark     # Runs 68-game multi-threaded Elo 1000-2500 calibration tournament
npm run uci           # Launches UCI V3 CLI
```

### Recompile WebAssembly From Source (Clang + LLD)

```bash
python train/pack_assets.py

clang --target=wasm32 -O3 -msimd128 -nostdlib \
  -Wl,--no-entry -Wl,--export-dynamic -Wl,--strip-all \
  -Wl,--initial-memory=50331648 -Wl,-z,stack-size=1048576 \
  src/wasm_api.c src/embedded_assets.c \
  -o dist/viato-engine.wasm

npm run build:standalone
```

### Retrain ViatoNet V2 From Scratch (Lichess Archives)

```bash
python train/collect_v2_corpus.py
clang -O3 -march=native train/build_dataset_v2.c -o train/build_dataset_v2
./train/build_dataset_v2
clang -O3 -march=native -ffast-math train/train_viato_v2.c -o train/train_viato_v2
./train/train_viato_v2 --epochs 10
```

---

## Repository Structure

```text
viato-engine/
├── dist/                      # Ready-to-use compiled bundles (WASM, ESM, CJS, TS, Worker, UCI, Standalone)
├── demo/index.html            # Interactive chessboard with live Strategy, Mood/Tilt & Clock Pressure UI
├── examples/                  # Copy-pasteable Node.js usage & simulated match loop examples
├── src/                       # Zero-dependency C11 engine (chess, features, nn, nn_v3, v3_format, tt, book, strategy, mood, search, wasm_api)
├── data/                      # Pre-trained V2 FP16 weights (739.9 KB), opening book (239.2 KB); V3 INT8 weights hosted on Releases
├── train/                     # Corpus/dataset scripts, V2 trainer, V3 PyTorch GPU trainer (train/v3_gpu/), asset packer & standalone builder
├── tests/                     # Perft C suite, unseen benchmarks, 65-check WASM/V2/V3 runtime suite, Elo ladder tournament
└── .github/workflows/ci.yml   # Automated CI verifying WASM tests, C Perft, and examples
```

---

## License

MIT © 2026 Satria Fadhil Muhammad
