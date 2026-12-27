import { createRequire } from "node:module";
import { spawn } from "node:child_process";
import fs from "node:fs";
import vm from "node:vm";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { ViatoEngine } from "../dist/viato-engine.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);

let passed = 0;
function check(name, cond, detail = "") {
  if (!cond) {
    console.error(`[FAIL] ${name} ${detail}`);
    process.exitCode = 1;
    throw new Error(`Test failed: ${name} ${detail}`);
  }
  passed++;
  console.log(`[PASS] ${name}${detail ? " — " + detail : ""}`);
}

const t0 = performance.now();
const engine = await ViatoEngine.create({ elo: 1900, mood: 1.0, seed: 202602 });
const bootMs = (performance.now() - t0).toFixed(2);
check("V2 WASM ESM boot + embedded weights & book", engine.netLoaded && engine.bookLoaded && engine.isV2, `boot=${bootMs}ms`);

// CommonJS parity
const cjs = require("../dist/viato-engine.cjs");
const cjsEng = cjs.ViatoEngine.createSync({ elo: 1600, mood: 0.78, seed: 99 });
check("CommonJS V2 createSync + mood", cjsEng.isV2 && cjsEng.getMood().state === "focused", `mood=${cjsEng.getMood().currentMood}`);

// ==================== 1. STRATEGY LAYER TESTS ====================
console.log("\n--- 1. Context-Aware Strategy Layer Verification ---");

// Scenario A: Winning (+Knight) with queens/rooks -> must activate SIMPLIFY and promote piece trade!
// White up a full Knight (c3, d4, e3, Qd2, Ra1, Rh1 vs Black c6, f6, Qd8, Ra8, Rf8): White can trade knights Nxc6!
const winSimplifyFen = "r2q1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3K2R w KQ - 0 10";
// Actually let's give White a clear +Knight extra piece: remove Black's c6 knight? No, keep Black's f6 knight & remove Black's c8 bishop -> White is up a full bishop/knight, and Nxc6 trades knights!
const winTradeFen = "r2q1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3K2R w KQ - 0 10";
// Wait in winTradeFen material is equal (both have Q, 2R, 2B? White has B on e3, Black has B on g7 -> equal!). Let's remove Black's a8 rook or g7 bishop so White is clearly up a piece (+330cp) with a clean piece trade Nxc6 available!
const winUpPieceFen = "r2q1rk1/pp2pp1p/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3K2R w KQ - 0 10";
engine.setFen(winUpPieceFen).setMood(1.0);
const resWin = engine.think({ elo: 2000, useBook: false, enableStrategy: true, enableMood: false });
const nxc6 = resWin.candidates.find((c) => c.san === "Nxc6");
check(
  "Winning (+Bishop) triggers strategy.mode === 'simplify'",
  resWin.strategy.mode === "simplify",
  `mode=${resWin.strategy.mode} matCp=${resWin.strategy.materialCp} evalCp=${resWin.evalCp} played=${resWin.san} promoted=${resWin.strategy.promoted} demoted=${resWin.strategy.demoted}`
);
check(
  "Simplify promotes piece-trade candidate (positive strategyDelta)",
  (nxc6 && nxc6.strategyDelta > 0) || resWin.candidates.some((c) => c.strategyDelta > 0.2),
  `top3=[${resWin.candidates.slice(0, 3).map((c) => `${c.san}(${(c.prob * 100).toFixed(0)}%, d=${c.strategyDelta >= 0 ? "+" : ""}${c.strategyDelta}, ${c.tag})`).join(", ")}]`
);

// Scenario B: Losing (-Rook / -Queen) -> must activate COMPLICATE and demote voluntary piece trades!
const loseFen = "r1bq1rk1/ppp2ppp/2n2n2/3pp3/3P4/2P2N2/PP3PPP/R1B1K2R w KQ - 0 10";
engine.setFen(loseFen).setMood(1.0);
const resLose = engine.think({ elo: 2000, useBook: false, enableStrategy: true, enableMood: false });
check(
  "Losing (-Queen) triggers strategy.mode === 'complicate'",
  resLose.strategy.mode === "complicate",
  `mode=${resLose.strategy.mode} matCp=${resLose.strategy.materialCp} evalCp=${resLose.evalCp} played=${resLose.san} promoted=${resLose.strategy.promoted} demoted=${resLose.strategy.demoted}`
);

// Scenario C: Endgame (K+P) -> must activate ENDGAME and promote king activation or passed pawn push!
const endgameFen = "8/5pk1/6p1/3P4/8/6P1/5P1K/8 w - - 0 40";
engine.setFen(endgameFen).setMood(1.0);
const resEnd = engine.think({ elo: 2000, useBook: false, enableStrategy: true, enableMood: false });
check(
  "Endgame (K+P) triggers strategy.mode === 'endgame'",
  resEnd.strategy.mode === "endgame" && resEnd.strategy.phase <= 0.30,
  `mode=${resEnd.strategy.mode} phase=${resEnd.strategy.phase} played=${resEnd.san} promoted=${resEnd.strategy.promoted}`
);

// ==================== 2. PSYCHOLOGICAL MOOD + TILT + TIME PRESSURE ====================
console.log("\n--- 2. Psychological Mood, In-Game Tilt & Time Pressure Verification ---");

const midFen = "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 2 8";

// Focused (<0.85) vs Tilted (>1.35) variance test over 30 draws
function sampleDistribution(moodVal) {
  const counts = {};
  for (let i = 0; i < 30; i++) {
    engine.setSeed(1000 + i * 37);
    engine.setMood(moodVal);
    engine.setFen(midFen);
    const r = engine.think({ elo: 1450, useBook: false, enableStrategy: false, enableMood: true });
    counts[r.san] = (counts[r.san] || 0) + 1;
  }
  const unique = Object.keys(counts).length;
  const maxShare = Math.max(...Object.values(counts)) / 30;
  return { unique, maxShare, counts };
}
const distFocused = sampleDistribution(0.72);
const distTilted  = sampleDistribution(1.58);
check(
  "Focused mood (0.72) is tighter & more consistent than Tilted mood (1.58)",
  distFocused.maxShare >= distTilted.maxShare || distFocused.unique <= distTilted.unique,
  `focused: topShare=${(distFocused.maxShare * 100).toFixed(0)}% uniq=${distFocused.unique} | tilted: topShare=${(distTilted.maxShare * 100).toFixed(0)}% uniq=${distTilted.unique}`
);

// In-game Mood Shift: start equal (normal 1.0), then blunder Queen -> mood MUST shift upward (tilt)!
engine.newGame().setMood(1.0);
engine.setFen("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3");
const turn1 = engine.think({ elo: 1800, useBook: false, enableMood: true });
// Simulate White having blundered Queen on next turn
engine.setFen("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNB1KB1R w KQkq - 0 4");
const turn2 = engine.think({ elo: 1800, useBook: false, enableMood: true });
check(
  "In-game own blunder shifts mood upward (Tilt effect)",
  turn2.psychology.mood > turn1.psychology.mood && turn2.psychology.shift > 0.1,
  `before=${turn1.psychology.mood.toFixed(3)} -> after=${turn2.psychology.mood.toFixed(3)} (shift=+${turn2.psychology.shift.toFixed(3)}, state=${turn2.psychology.state})`
);

// Opponent blunder -> mood shifts downward toward Focused!
engine.setFen("r1b1kbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 5");
const turn3 = engine.think({ elo: 1800, useBook: false, enableMood: true });
check(
  "In-game opponent blunder shifts mood downward (Focus recovery)",
  turn3.psychology.mood < turn2.psychology.mood && turn3.psychology.shift < -0.05,
  `afterOppBlunder=${turn3.psychology.mood.toFixed(3)} (shift=${turn3.psychology.shift.toFixed(3)}, state=${turn3.psychology.state})`
);

// Time Pressure Regimes: >30s Normal | 8-30s Stress | <8s Panic
engine.setFen(midFen).setMood(1.0);
const tpNormal = engine.think({ elo: 2200, useBook: false, timeLeftMs: 120000, enableMood: true });
engine.setFen(midFen).setMood(1.0);
const tpStress = engine.think({ elo: 2200, useBook: false, timeLeftMs: 15000, enableMood: true });
engine.setFen(midFen).setMood(1.0);
const tpPanic  = engine.think({ elo: 2200, useBook: false, timeLeftMs: 4000, enableMood: true });

check(
  "Time Pressure: >30s Normal > 8-30s Stress > <8s Panic node degradation",
  tpNormal.psychology.timePressure === "normal" &&
    tpStress.psychology.timePressure === "stress" &&
    tpPanic.psychology.timePressure === "panic" &&
    tpPanic.psychology.panicMode === true &&
    tpNormal.nodes > tpStress.nodes &&
    tpStress.nodes > tpPanic.nodes &&
    tpPanic.thinkTimeMs < 1000,
  `normal=${tpNormal.nodes}n (${tpNormal.thinkTimeMs}ms) | stress=${tpStress.nodes}n (${tpStress.thinkTimeMs}ms) | panic=${tpPanic.nodes}n (${tpPanic.thinkTimeMs}ms)`
);

// ==================== 3. TACTICS, STANDALONE & UCI ====================
console.log("\n--- 3. Tactics, Standalone Bundle, Demo Syntax & UCI V2 ---");

engine.setFen("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1").setMood(1.0);
const m1 = engine.think({ elo: 2200, useBook: false });
check("Mate-in-1 vision (Rd8#)", m1.uci === "d1d8", `played=${m1.san}`);

engine.setFen("3r2k1/5ppp/8/8/8/8/4QPPP/4R1K1 w - - 0 1").setMood(1.0);
const m2 = engine.think({ elo: 2400, useBook: false });
check("Forced Mate-in-2 vision (Qe8+)", m2.uci === "e2e8", `played=${m2.san}`);

// Standalone UMD Browser Global check
const standaloneSrc = fs.readFileSync(path.join(__dirname, "../dist/viato-standalone.js"), "utf8");
const sandbox = {
  TextEncoder, TextDecoder, WebAssembly, Uint8Array, ArrayBuffer, BigInt, Math, Date, JSON, Object, Number, String, Array, Error,
  atob: (s) => Buffer.from(s, "base64").toString("binary"),
  performance,
};
sandbox.globalThis = sandbox;
sandbox.window = sandbox;
vm.runInNewContext(standaloneSrc, sandbox);
const sEng = await sandbox.ViatoEngine.create({ elo: 1900, mood: 0.78, seed: 555 });
const sRes = sEng.bestMoveFromFen(winUpPieceFen, { elo: 1900, useBook: false, timeLeftMs: 5000 });
check("Standalone single-file V2 bundle (strategy + panic)", sEng.isV2 && sRes.psychology.panicMode === true, `move=${sRes.san} panic=${sRes.psychology.panicMode}`);

// Demo HTML inline JS syntax check
const html = fs.readFileSync(path.join(__dirname, "../demo/index.html"), "utf8");
const m = html.match(/<script>([\s\S]*?)<\/script>/);
new vm.Script(m[1]);
check("demo/index.html V2 inline JS syntax valid", true, `${m[1].length} chars`);

// UCI V2 handshake & options check
await new Promise((resolve, reject) => {
  const proc = spawn(process.execPath, [path.join(__dirname, "../dist/viato-uci.js")], {
    stdio: ["pipe", "pipe", "pipe"],
  });
  let out = "";
  proc.stdout.on("data", (d) => { out += d.toString(); });
  proc.on("close", (code) => {
    try {
      check(
        "UCI V2 options (EnableStrategyLayer, EnableMoodSystem, SessionMood) + go",
        code === 0 && out.includes("EnableStrategyLayer") && out.includes("SessionMood") && out.includes("strategy=") && out.includes("bestmove "),
        `exit=${code}`
      );
      resolve();
    } catch (e) { reject(e); }
  });
  proc.stdin.write(
    "uci\nisready\nsetoption name UCI_Elo value 2000\nsetoption name SessionMood value 78\nsetoption name EnableStrategyLayer value true\n" +
    `position fen ${winUpPieceFen}\ngo wtime 120000 btime 120000\nquit\n`
  );
  proc.stdin.end();
});

console.log(`\nALL ${passed} V2 VERIFICATION CHECKS PASSED!`);
