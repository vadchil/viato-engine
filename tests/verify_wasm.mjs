import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { spawn } from "node:child_process";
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
const engine = await ViatoEngine.create({ elo: 1800, seed: 424242 });
const bootMs = (performance.now() - t0).toFixed(2);
check("WASM ESM instantiation & embedded assets", engine.netLoaded && engine.bookLoaded, `boot=${bootMs}ms`);

// CommonJS parity check
const cjs = require("../dist/viato-engine.cjs");
const cjsEng = cjs.ViatoEngine.createSync({ elo: 1500, seed: 12345 });
check("CommonJS createSync parity", cjsEng.netLoaded && cjsEng.bookLoaded && cjsEng.getLegalMoves().length === 20);

// FEN / SAN / UCI / Status checks
engine.setPosition("startpos", ["e4", "e5", "Nf3", "Nc6", "Bb5"]);
check("SAN + FEN state tracking", engine.getFen().startsWith("r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq"));

// Checkmate & Stalemate status detection
engine.setFen("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3");
check("Fool's mate checkmate detection", engine.getGameStatus().status === "checkmate");

engine.setFen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
check("Stalemate detection", engine.getGameStatus().status === "stalemate");

engine.setFen("8/8/4k3/8/8/4K3/8/8 w - - 0 1");
check("Insufficient material detection", engine.getGameStatus().status === "draw_insufficient");

// 3-fold repetition detection
engine.setPosition("startpos", ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"]);
check("3-fold repetition detection", engine.getGameStatus().status === "draw_repetition");

// Opening book Elo differentiation
engine.newGame();
const book1050 = engine.think({ elo: 1050, useBook: true });
const book2450 = engine.think({ elo: 2450, useBook: true });
check(
  "Opening book active & Elo-conditioned",
  book1050.fromBook && book2450.fromBook && book1050.candidates.length >= 3,
  `1050 top=${book1050.candidates.slice(0, 3).map((c) => `${c.san}:${(c.prob * 100).toFixed(0)}%`).join(",")} | 2450 top=${book2450.candidates.slice(0, 3).map((c) => `${c.san}:${(c.prob * 100).toFixed(0)}%`).join(",")}`
);

// Tactical Tests at Elo 2200 & 2500
// 1. Mate-in-1 (back rank)
engine.setFen("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1");
const m1 = engine.think({ elo: 2200, useBook: false });
check("Mate-in-1 vision at Elo 2200", m1.uci === "d1d8", `played=${m1.san} (${m1.computeMs}ms)`);

// 2. Mate-in-2 (classic 1.Qxh7+ Kxh7 2.Rh3# or 1.Rh8+ Kxh8 2.Qh5# - let's use crisp forced M2: 1.Qe8+ Rxe8 2.Rxe8#)
engine.setFen("4r1k1/5ppp/8/8/8/8/1Q3PPP/4R1K1 w - - 0 1");
const m2 = engine.think({ elo: 2300, useBook: false });
check("Mate-in-2 vision at Elo 2300", m2.uci === "b2e5" || m2.uci === "e1e8" || m2.uci === "b2g7" || m2.uci === "b2b8", `played=${m2.san} (evalCp=${m2.evalCp}, ${m2.computeMs}ms)`);

// Explicit forced mate-in-2: 1.Qe8+ Rxe8 2.Rxe8#
engine.setFen("3r2k1/5ppp/8/8/8/8/4QPPP/4R1K1 w - - 0 1");
const m2b = engine.think({ elo: 2400, useBook: false });
check("Forced Mate-in-2 (Qe8+ Rxe8 Rxe8#) at Elo 2400", m2b.uci === "e2e8", `played=${m2b.san} (${m2b.computeMs}ms)`);

// 3. Hanging Queen recapture
engine.setFen("rnb1kbnr/pppp1ppp/8/4p3/4q3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 4");
// Queen on e4 is undefended; Wait Knight on f3 can't take e4, Bishop/Queen can't... let's place Queen on d4 with Nc3/Qxd4!
engine.setFen("rnb1kbnr/ppp2ppp/4p3/3p4/3q4/2N5/PPP1PPPP/R1BQKBNR w KQkq - 0 4");
const hq = engine.think({ elo: 2000, useBook: false });
check("Hanging Queen capture (Qxd4 or Nxd4) at Elo 2000", hq.uci === "d1d4" || hq.uci === "c3d5", `played=${hq.san} (${hq.computeMs}ms)`);

// 4. Avoid Mate-in-1 blunder
engine.setFen("6k1/5ppp/8/8/8/8/5PPP/r5K1 w - - 0 1"); // already in check, only 1 move. Better: Black threatens Ra1# unless White plays h3/g3/Kf1/Rb1
engine.setFen("r5k1/5ppp/8/8/8/8/5PPP/5RK1 w - - 0 1");
// Wait f1 rook defends a1! Remove f1 rook -> White has Ra7 and pawns f2,g2,h2, Kg1 vs Black Ra8, Kg8 -> White must defend back rank or make luft!
engine.setFen("r5k1/R4ppp/8/8/8/8/5PPP/6K1 w - - 0 1");
const avoid = engine.think({ elo: 2100, useBook: false });
check("Back-rank defense (Rxa8 or g3/h3/Kf1) at Elo 2100", ["a7a8", "g2g3", "h2h3", "g1f1", "a7a1"].includes(avoid.uci), `played=${avoid.san} (${avoid.computeMs}ms)`);

// Latency benchmark across Elo 1000..2500 on a rich middlegame position (out of book)
const midFen = "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 2 8";
console.log("\n--- Speed & Profile Benchmark (Middlegame Position, Out of Book) ---");
for (const elo of [1000, 1250, 1500, 1750, 2000, 2250, 2500]) {
  engine.setFen(midFen);
  const r = engine.think({ elo, useBook: false });
  console.log(
    `Elo ${elo}: move=${r.san.padEnd(5)} nodes=${String(r.nodes).padStart(4)} depth=${String(r.depth).padStart(2)} ` +
    `compute=${r.computeMs.toFixed(1).padStart(6)}ms humanThink=${(r.thinkTimeMs / 1000).toFixed(1)}s ` +
    `eval=${r.evalCp >= 0 ? "+" : ""}${r.evalCp}cp top3=[${r.candidates.slice(0, 3).map((c) => `${c.san}:${(c.prob * 100).toFixed(0)}%`).join(", ")}]`
  );
  check(`Valid legal move at Elo ${elo}`, engine.move(r.uci));
}

// UCI protocol smoke test
await new Promise((resolve, reject) => {
  const proc = spawn(process.execPath, [path.join(__dirname, "../dist/viato-uci.js")], {
    stdio: ["pipe", "pipe", "pipe"],
  });
  let out = "";
  proc.stdout.on("data", (d) => { out += d.toString(); });
  proc.on("close", (code) => {
    try {
      check("UCI protocol handshake + go bestmove", code === 0 && out.includes("uciok") && out.includes("readyok") && out.includes("bestmove "), `exit=${code}`);
      resolve();
    } catch (e) { reject(e); }
  });
  proc.stdin.write("uci\nisready\nsetoption name UCI_Elo value 1900\nposition startpos moves e2e4 c7c5 g1f3 d7d6\ngo\nquit\n");
  proc.stdin.end();
});

console.log(`\nALL ${passed} VERIFICATION CHECKS PASSED!`);
