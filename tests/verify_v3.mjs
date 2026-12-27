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
const engine = await ViatoEngine.create({ elo: 2800, platform: "lichess", mood: 1.0, seed: 202603, multiPv: 4 });
const bootMs = (performance.now() - t0).toFixed(2);
check("V3 WASM boot + isV3 capability flag", engine.netLoaded && engine.bookLoaded && engine.isV2 && engine.isV3, `boot=${bootMs}ms`);

// CommonJS V3 parity
const cjs = require("../dist/viato-engine.cjs");
const cjsEng = cjs.ViatoEngine.createSync({ elo: 3000, platform: "chesscom", multiPv: 5 });
check("CommonJS V3 createSync + Elo 3000 + PLATFORMS", cjsEng.isV3 && cjsEng.elo === 3000 && cjs.PLATFORMS.chesscom === 1, `elo=${cjsEng.elo}`);

// ==================== 1. ELO 1000-3000 & PLATFORM CALIBRATION ====================
console.log("\n--- 1. Elo 1000-3000 Scaling & Cross-Platform Calibration ---");

const midFen = "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 2 8";

engine.setElo(3500);
const clampedHigh = engine.elo;
engine.setElo(500);
const clampedLow = engine.elo;
check("Elo clamping enforces [1000, 3000]", clampedHigh === 3000 && clampedLow === 1000, `high=${clampedHigh} low=${clampedLow}`);

engine.setFen(midFen);
const rLi1500 = engine.think({ elo: 1500, platform: "lichess", useBook: false, enableAdaptive: false, enableMood: false });
engine.setFen(midFen);
const rCc1500 = engine.think({ elo: 1500, platform: "chesscom", useBook: false, enableAdaptive: false, enableMood: false });
engine.setFen(midFen);
const rFide1500 = engine.think({ elo: 1500, platform: "fide", useBook: false, enableAdaptive: false, enableMood: false });

check(
  "Platform calibration maps Chess.com/FIDE 1500 above Lichess 1500",
  rLi1500.platform === "lichess" &&
    rCc1500.platform === "chesscom" &&
    rFide1500.platform === "fide" &&
    rLi1500.internalElo === 1500 &&
    rCc1500.internalElo > 1550 &&
    rFide1500.internalElo > 1700,
  `lichess=${rLi1500.internalElo} chesscom=${rCc1500.internalElo} fide=${rFide1500.internalElo}`
);

engine.setFen(midFen);
const r2000 = engine.think({ elo: 2000, platform: "lichess", useBook: false, enableAdaptive: false, enableMood: false });
engine.setFen(midFen);
const r3000 = engine.think({ elo: 3000, platform: "lichess", useBook: false, enableAdaptive: false, enableMood: false });
check(
  "Super-GM Elo 3000 scales node budget cleanly above Elo 2000",
  r3000.elo === 3000 && r3000.internalElo === 3000 && r3000.nodes > r2000.nodes * 4,
  `2000=${r2000.nodes}n (d${r2000.depth}, ${r2000.computeMs}ms) | 3000=${r3000.nodes}n (d${r3000.depth}, ${r3000.computeMs}ms)`
);

// ==================== 2. DEPTH-ADAPTIVE ANALYSIS & TT CACHE ====================
console.log("\n--- 2. Depth-Adaptive Analysis & Zobrist TT/NN Cache ---");

// Forced / single legal move (trivial): Black king h8 can ONLY move to g8 (Rf7 & Kg6 cover h7/g7)
const forcedFen = "7k/5R2/6K1/8/8/8/8/8 b - - 0 1";
engine.setFen(forcedFen);
const forcedLegal = engine.getLegalMoves();
const rForced = engine.think({ elo: 2000, useBook: false, enableAdaptive: true, enableMood: false });
check(
  "Forced/trivial move resolves rapidly with trivial tier",
  forcedLegal.length === 1 && rForced.uci === "h8g8" && rForced.complexity.tier === "trivial" && rForced.nodes === 1,
  `legal=${forcedLegal.length} move=${rForced.san} tier=${rForced.complexity.tier} score=${rForced.complexity.score} nodes=${rForced.nodes}`
);

// Complex sharp middlegame with hanging tension & king pressure
const complexFen = "r1bq1rk1/pp2ppbp/2np1np1/6B1/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 0 9";
engine.setFen(complexFen);
const rAdaptOn = engine.think({ elo: 1900, useBook: false, enableAdaptive: true, enableMood: false });
engine.setFen(complexFen);
const rAdaptOff = engine.think({ elo: 1900, useBook: false, enableAdaptive: false, enableMood: false });
check(
  "Depth-Adaptive Analysis reports complexity score, tier & multiplier",
  rAdaptOn.complexity &&
    typeof rAdaptOn.complexity.score === "number" &&
    rAdaptOn.complexity.score >= 0 &&
    rAdaptOn.complexity.score <= 1 &&
    ["trivial", "routine", "complex", "critical"].includes(rAdaptOn.complexity.tier) &&
    rAdaptOff.complexity.budgetMultiplier === 1.0 &&
    rAdaptOn.nodes !== rAdaptOff.nodes,
  `adaptive=${rAdaptOn.complexity.tier}(score=${rAdaptOn.complexity.score}, mult=${rAdaptOn.complexity.budgetMultiplier}, ext=${rAdaptOn.complexity.extended}) ${rAdaptOn.nodes}n vs fixed=${rAdaptOff.nodes}n`
);

// Zobrist TT Cache check
check(
  "Zobrist Transposition Table / NN Cache active during PUCT search",
  r3000.cache && r3000.cache.ttProbes > 0 && r3000.cache.nnEvals > 0 && r3000.cache.ttHits >= 0,
  `probes=${r3000.cache.ttProbes} hits=${r3000.cache.ttHits} hitRate=${(r3000.cache.hitRate * 100).toFixed(1)}% nnEvals=${r3000.cache.nnEvals}`
);

// ==================== 3. GRANDMASTER MULTI-PV INSIGHT ====================
console.log("\n--- 3. Grandmaster Multi-PV Insight & Motifs ---");

engine.setFen(complexFen);
const rInsight = engine.think({ elo: 2600, useBook: false, enableMood: false, multiPv: 4 });
const lines = rInsight.insights?.lines || [];
const wdlOk = lines.every((l) => {
  const s = l.wdl[0] + l.wdl[1] + l.wdl[2];
  return Math.abs(s - 1.0) < 0.03;
});
check(
  "Multi-PV Insight returns 4 ranked lines with WDL, humanProb, PV SAN/UCI & motifs",
  lines.length === 4 &&
    lines[0].rank === 1 &&
    lines[3].rank === 4 &&
    wdlOk &&
    lines.every((l) => Array.isArray(l.pvSan) && l.pvSan.length >= 1 && Array.isArray(l.pvUci) && Array.isArray(l.motifs)),
  `lines=[${lines.map((l) => `#${l.rank} ${l.san}(${l.evalCp}cp, h=${(l.humanProb * 100).toFixed(0)}%, pvLen=${l.pvSan.length}, motifs=${l.motifs.join("/") || "positional"})`).join(" | ")}]`
);

// Verify motif tagging on a capture/check/endgame pawn push
engine.setFen("r2q1rk1/pp2pp1p/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3K2R w KQ - 0 10");
const rMotif = engine.think({ elo: 2200, useBook: false, enableMood: false, multiPv: 5 });
const hasAnyMotif = rMotif.insights.lines.some((l) => l.motifs.length > 0);
check(
  "GM Insight detects concrete positional/tactical motifs",
  hasAnyMotif,
  `sample=[${rMotif.insights.lines.slice(0, 3).map((l) => `${l.san}:{${l.motifs.join(",")}}`).join(" ")}]`
);

// ==================== 4. STANDALONE, DEMO HTML & UCI V3 ====================
console.log("\n--- 4. Standalone V3 Bundle, Demo UI Syntax & UCI V3 ---");

const standaloneSrc = fs.readFileSync(path.join(__dirname, "../dist/viato-standalone.js"), "utf8");
const sandbox = {
  TextEncoder, TextDecoder, WebAssembly, Uint8Array, ArrayBuffer, BigInt, Math, Date, JSON, Object, Number, String, Array, Error,
  atob: (s) => Buffer.from(s, "base64").toString("binary"),
  performance,
};
sandbox.globalThis = sandbox;
sandbox.window = sandbox;
vm.runInNewContext(standaloneSrc, sandbox);
const sEng = await sandbox.ViatoEngine.create({ elo: 2700, platform: "chesscom", multiPv: 4, seed: 777 });
const sRes = sEng.bestMoveFromFen(complexFen, { useBook: false, enableMood: false });
check(
  "Standalone single-file V3 bundle (Elo 2700 + Chess.com + MultiPV)",
  sEng.isV3 && sRes.platform === "chesscom" && sRes.insights.lines.length === 4,
  `move=${sRes.san} intElo=${sRes.internalElo} tier=${sRes.complexity.tier}`
);

const html = fs.readFileSync(path.join(__dirname, "../demo/index.html"), "utf8");
const m = html.match(/<script>([\s\S]*?)<\/script>/);
new vm.Script(m[1]);
check("demo/index.html V3 inline JS syntax valid", html.includes('max="3000"') && html.includes("platformSelect") && html.includes("insightList"), `${m[1].length} chars`);

await new Promise((resolve, reject) => {
  const proc = spawn(process.execPath, [path.join(__dirname, "../dist/viato-uci.js")], {
    stdio: ["pipe", "pipe", "pipe"],
  });
  let out = "";
  proc.stdout.on("data", (d) => { out += d.toString(); });
  proc.on("close", (code) => {
    try {
      check(
        "UCI V3 handshake (Elo 1000-3000, MultiPV, Platform, DepthAdaptive, TT)",
        code === 0 &&
          out.includes("min 1000 max 3000") &&
          out.includes("option name MultiPV") &&
          out.includes("option name Platform") &&
          out.includes("option name DepthAdaptive") &&
          out.includes("multipv 1") &&
          out.includes("multipv 3") &&
          out.includes("complexity=") &&
          out.includes("tt=") &&
          out.includes("bestmove "),
        `exit=${code}`
      );
      resolve();
    } catch (e) { reject(e); }
  });
  proc.stdin.write(
    "uci\nisready\nsetoption name UCI_Elo value 2600\nsetoption name Platform value chesscom\nsetoption name MultiPV value 3\nsetoption name DepthAdaptive value true\n" +
    `position fen ${complexFen}\ngo wtime 120000 btime 120000\nquit\n`
  );
  proc.stdin.end();
});

console.log(`\nALL ${passed} V3 VERIFICATION CHECKS PASSED!`);
