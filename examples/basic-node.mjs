/**
 * ViatoEngine V2 — Basic Developer Example (Node.js ESM)
 * Run: npm run example:basic
 */
import { ViatoEngine } from "../dist/viato-engine.js";

const engine = await ViatoEngine.create({
  elo: 1900,
  style: "balanced",
  timeControl: "blitz",
  mood: 1.0, // 0.75=focused, 1.0=normal, 1.25=distracted, 1.5=tilted, or "random"
  enableStrategy: true,
  enableMood: true,
  seed: 2026,
});

// 1. Standard opening position (uses Elo-conditioned Lichess Opening Book)
engine.setPosition("startpos", ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4"]);
const bookMove = engine.think({ timeLeftMs: 180000, incMs: 2000 });
console.log("1. Opening Book Hit:", {
  move: bookMove.san,
  fromBook: bookMove.fromBook,
  thinkTimeMs: bookMove.thinkTimeMs,
  top3: bookMove.candidates.slice(0, 3).map((c) => `${c.san} (${(c.prob * 100).toFixed(0)}%)`),
});

// 2. Winning middlegame (+Bishop): Strategy Layer activates "simplify"
engine.setFen("r2q1rk1/pp2pp1p/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3K2R w KQ - 0 10");
const winMove = engine.think({ useBook: false, timeLeftMs: 120000 });
console.log("\n2. Strategy Layer (Winning -> Simplify):", {
  move: winMove.san,
  mode: winMove.strategy.mode,
  promoted: winMove.strategy.promoted,
  evalCp: winMove.evalCp,
  candidates: winMove.candidates.slice(0, 3).map((c) => ({
    san: c.san,
    prob: `${(c.prob * 100).toFixed(0)}%`,
    strategyDelta: c.strategyDelta,
    tag: c.tag,
  })),
});

// 3. Time Pressure (<8s Panic): Engine switches to fast pattern-recognition intuition
const panicMove = engine.think({ useBook: false, timeLeftMs: 4500 });
console.log("\n3. Time Pressure (<8s Panic):", {
  move: panicMove.san,
  nodes: panicMove.nodes,
  thinkTimeMs: panicMove.thinkTimeMs,
  timePressure: panicMove.psychology.timePressure,
  panicMode: panicMove.psychology.panicMode,
});
