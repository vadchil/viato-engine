import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";
import { ViatoEngine } from "../dist/viato-engine.js";

const require = createRequire(import.meta.url);
const { ViatoEngine: CjsViatoEngine } = require("../dist/viato-engine.cjs");

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

let passed = 0;
function check(name, cond, detail = "") {
  if (!cond) {
    console.error(`[FAIL] ${name} ${detail}`);
    process.exit(1);
  }
  passed++;
  console.log(`[PASS] ${name}${detail ? " — " + detail : ""}`);
}

function makeRng(seed) {
  let s = BigInt(seed) & ((1n << 64n) - 1n);
  return () => {
    s = (s + 0x9e3779b97f4a7c15n) & ((1n << 64n) - 1n);
    let z = s;
    z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & ((1n << 64n) - 1n);
    z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & ((1n << 64n) - 1n);
    z = z ^ (z >> 31n);
    return Number(z & 0xffffffn) / 0x1000000;
  };
}

// Builds a synthetic VIATNET3 INT8 binary matching src/v3_format.h & train/v3_gpu/export_int8.py
function buildSyntheticViatnet3(seed = 20261228) {
  const rand = makeRng(seed);
  const D = 256, L = 6, H = 8, FFN = 768, SQ = 48, GL = 32;
  const specs = [];
  const addLinear = (prefix, rows, cols) => {
    specs.push([`${prefix}.weight`, rows >= 16 && cols >= 16 ? 1 : 0, rows, cols]);
    specs.push([`${prefix}.bias`, 0, 1, rows]);
  };
  const addLN = (prefix, dim) => {
    specs.push([`${prefix}.weight`, 0, 1, dim, "ones"]);
    specs.push([`${prefix}.bias`, 0, 1, dim, "zeros"]);
  };

  addLinear("sq_embed", D, SQ);
  specs.push(["pos_embed", 0, 1, 64 * D]);
  addLinear("cond_fc1", D, GL + 10);
  addLinear("cond_fc2", D, D);
  for (let i = 0; i < L; i++) {
    addLN(`blocks.${i}.norm1`, D);
    addLinear(`blocks.${i}.attn.qkv`, 3 * D, D);
    addLinear(`blocks.${i}.attn.proj`, D, D);
    specs.push([`blocks.${i}.attn.rel_bias`, 0, H, 225, "zeros"]);
    addLN(`blocks.${i}.norm2`, D);
    addLinear(`blocks.${i}.ffn_fc1`, FFN, D);
    addLinear(`blocks.${i}.ffn_fc2`, D, FFN);
    addLinear(`blocks.${i}.cond_proj`, 4 * D, D);
  }
  addLN("final_norm", D);
  addLinear("pol_from", D, D);
  addLinear("pol_to", D, D);
  addLinear("pol_from_bias", 1, D);
  addLinear("pol_to_bias", 1, D);
  specs.push(["pol_rel_bias", 0, 1, 225, "zeros"]);
  addLinear("promo_head", 4, D);
  addLinear("val_fc1", 128, 2 * D);
  addLinear("val_fc2", 3, 128);

  const chunks = [];
  const descs = [];
  let offset = 0;
  let totalParams = 0;

  for (const [name, dtype, rows, cols, mode] of specs) {
    let raw;
    if (dtype === 1) {
      raw = Buffer.allocUnsafe(rows * 4 + rows * cols);
      for (let r = 0; r < rows; r++) {
        const sc = 0.0005 + rand() * 0.001;
        raw.writeFloatLE(sc, r * 4);
      }
      for (let i = 0; i < rows * cols; i++) {
        raw.writeInt8(Math.floor((rand() * 2 - 1) * 120), rows * 4 + i);
      }
    } else {
      raw = Buffer.allocUnsafe(rows * cols * 4);
      for (let i = 0; i < rows * cols; i++) {
        let v = 0.0;
        if (mode === "ones") v = 1.0;
        else if (mode === "zeros") v = 0.0;
        else v = (rand() * 2 - 1) * 0.02;
        raw.writeFloatLE(v, i * 4);
      }
    }
    const desc = Buffer.alloc(68);
    desc.write(name, 0, Math.min(47, name.length), "ascii");
    desc.writeUInt32LE(dtype, 48);
    desc.writeUInt32LE(rows, 52);
    desc.writeUInt32LE(cols, 56);
    desc.writeUInt32LE(offset, 60);
    desc.writeUInt32LE(raw.length, 64);
    descs.push(desc);
    chunks.push(raw);
    offset += raw.length;
    const pad = (4 - (offset % 4)) % 4;
    if (pad) {
      chunks.push(Buffer.alloc(pad));
      offset += pad;
    }
    totalParams += rows * cols;
  }

  const hdr = Buffer.alloc(48);
  hdr.writeBigUInt64LE(0x3354454e54414956n, 0); // "VIATNET3"
  hdr.writeUInt32LE(3, 8);
  hdr.writeUInt32LE(3, 12);
  hdr.writeUInt32LE(D, 16);
  hdr.writeUInt32LE(L, 20);
  hdr.writeUInt32LE(H, 24);
  hdr.writeUInt32LE(FFN, 28);
  hdr.writeUInt32LE(SQ, 32);
  hdr.writeUInt32LE(GL, 36);
  hdr.writeUInt32LE(specs.length, 40);
  hdr.writeUInt32LE(totalParams, 44);

  return { blob: Buffer.concat([hdr, ...descs, ...chunks]), numTensors: specs.length, totalParams };
}

function debugEval(engine, elo, tc, plat, clkSec) {
  const len = engine._ex.viato_debug_v3_eval_json(elo, tc, plat, clkSec);
  return JSON.parse(engine._readOut(len));
}

const engine = await ViatoEngine.create({ elo: 2400, platform: "chesscom", seed: 12345 });
check("Default boot uses V2 fallback (hasV3Weights === false)", engine.isV3 === true && engine.hasV3Weights === false && engine._uploadCap === 8 * 1024 * 1024, `uploadCap=${engine._uploadCap}`);

// Feature encoder checks without V3 weights loaded
engine.newGame();
const encStart = debugEval(engine, 1800, 1, 1, 180.0);
check(
  "V3 encoder startpos global context matches expected flags",
  encStart.v3Loaded === false &&
    encStart.gl.length === 32 &&
    encStart.gl[0] === 1 && encStart.gl[1] === 1 && encStart.gl[2] === 1 && encStart.gl[3] === 1 &&
    encStart.gl[4] === 0 &&
    Math.abs(encStart.gl[5] - 1.0) < 1e-4 &&
    encStart.gl[24] === 1 && encStart.gl[27] === 1 &&
    encStart.gl[29] === 0 && encStart.gl[30] === 0,
  `sqSum=${encStart.sqSum} phase=${encStart.gl[5]}`
);

engine.move("e2e4");
const encAfter = debugEval(engine, 1800, 0, 1, 5.0);
check(
  "V3 encoder tracks t-1 history & <8s panic regime after move",
  encAfter.sqSum > encStart.sqSum + 25 && encAfter.gl[23] === 1 && encAfter.gl[29] === 1 && encAfter.gl[30] === 0,
  `sqSumStart=${encStart.sqSum} -> sqSumAfter=${encAfter.sqSum}`
);

// Pin check: White knight on e2 pinned by Black rook on e8 to White king on e1
engine.setFen("4r1k1/8/8/8/8/8/4N3/4K3 w - - 0 1");
const encPin = debugEval(engine, 2000, 1, 0, 60.0);
check("V3 encoder handles custom FEN & clears t-1 history", Number.isFinite(encPin.sqSum) && encPin.gl[4] === 0 && encPin.gl[26] === 1, `sqSum=${encPin.sqSum}`);

// Reject corrupt/truncated VIATNET3 blob
const { blob, numTensors, totalParams } = buildSyntheticViatnet3();
const truncated = blob.subarray(0, 1024);
check("Truncated VIATNET3 blob rejected cleanly", engine.loadCustomWeights(truncated) === false && engine.hasV3Weights === false);

const badMagic = Buffer.from(blob);
badMagic.writeUInt32LE(0xdeadbeef, 0);
check("Bad-magic blob rejected cleanly", engine.loadCustomWeights(badMagic) === false && engine.hasV3Weights === false);

// Load valid full synthetic VIATNET3 blob
const tLoad0 = performance.now();
const okLoad = engine.loadCustomWeights(blob);
const loadMs = (performance.now() - tLoad0).toFixed(2);
check(
  "Valid full synthetic VIATNET3 blob loads cleanly",
  okLoad === true && engine.hasV3Weights === true && engine._ex.viato_has_v3_weights() === 1,
  `size=${(blob.length / 1024 / 1024).toFixed(2)} MiB tensors=${numTensors} params=${totalParams.toLocaleString()} load=${loadMs}ms`
);

// Atomic rejection: corrupt upload after valid load must preserve valid V3 weights
check("Corrupt upload after valid load preserves active V3 weights", engine.loadCustomWeights(truncated) === false && engine.hasV3Weights === true);

// Single forward pass latency & finite outputs
engine.setFen("r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 2 8");
const tEv0 = performance.now();
const ev = debugEval(engine, 2400, 1, 1, 120.0);
const evMs = (performance.now() - tEv0).toFixed(2);
const allFinite = [
  ev.sqSum,
  ...ev.gl,
  ...ev.top5Logits,
  ...ev.wdlLogits,
  ...ev.promoLogits,
].every(Number.isFinite);
check(
  "V3 Transformer forward pass produces finite outputs",
  ev.v3Loaded === true && allFinite && ev.top5Idx.length === 5 && ev.wdlLogits.length === 3 && ev.promoLogits.length === 4,
  `singleEval=${evMs}ms top1Idx=${ev.top5Idx[0]} wdlLogits=[${ev.wdlLogits.join(",")}]`
);

// End-to-end search with V3 weights active
const legal = engine.getLegalMoves().map((m) => m.uci);
const tThink0 = performance.now();
const res = engine.think({ elo: 2400, platform: "chesscom", timeControl: "blitz", timeLeftMs: 120000, maxNodes: 2, useBook: false, enableAdaptive: false, enableMood: false });
const thinkMs = (performance.now() - tThink0).toFixed(2);
const wdlSum = res.wdl[0] + res.wdl[1] + res.wdl[2];
check(
  "End-to-end think() with V3 weights returns legal move, v3Weights=true & normalized WDL",
  legal.includes(res.uci) && res.v3Weights === true && Math.abs(wdlSum - 1.0) < 0.02 && res.cache.nnEvals >= 2 && res.cache.nnEvals <= 3,
  `move=${res.san} nodes=${res.nodes} nnEvals=${res.cache.nnEvals} wdlSum=${wdlSum.toFixed(4)} time=${thinkMs}ms`
);

// V3 automatic node budget scaling (1 at 1000 Lichess Elo, panic capped at 2)
engine.setFen("r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 2 8");
const rV3Low = engine.think({ elo: 1000, platform: "lichess", timeControl: "blitz", timeLeftMs: 120000, useBook: false, enableAdaptive: false, enableMood: false });
const rV3Panic = engine.think({ elo: 3000, platform: "chesscom", timeControl: "bullet", timeLeftMs: 4000, useBook: false, enableAdaptive: false, enableMood: true });
check(
  "V3 auto node budget scales down for Transformer latency & panic cap",
  rV3Low.complexity.baseNodes === 1 && rV3Low.nodes === 1 && rV3Low.cache.nnEvals === 2 && rV3Panic.nodes <= 2 && rV3Panic.v3Weights === true,
  `elo1000(base=${rV3Low.complexity.baseNodes}, nodes=${rV3Low.nodes}, evals=${rV3Low.cache.nnEvals}) | panic3000(nodes=${rV3Panic.nodes})`
);

// Wrapper lazy-loading (ESM loadWeightsFromUrl / weightsUrl & CJS weightsPath)
const tmpWeights = path.join(os.tmpdir(), `viato_v3_synth_${process.pid}.bin`);
fs.writeFileSync(tmpWeights, blob);
try {
  const esmLazy = await ViatoEngine.create({ elo: 2000, weightsUrl: pathToFileURL(tmpWeights) });
  check("ESM ViatoEngine.create({ weightsUrl }) loads VIATNET3", esmLazy.hasV3Weights === true);

  const esmDeferred = await ViatoEngine.create({ elo: 2000 });
  const v2Res = esmDeferred.think({ elo: 1000, useBook: false, enableAdaptive: false, enableMood: false, maxNodes: 8 });
  await esmDeferred.loadWeightsFromUrl(tmpWeights);
  check("ESM loadWeightsFromUrl upgrades V2->V3 cleanly", v2Res.v3Weights === false && esmDeferred.hasV3Weights === true);

  const cjsSync = CjsViatoEngine.createSync({ elo: 2000, weightsPath: tmpWeights });
  const cjsAsync = await CjsViatoEngine.create({ elo: 2000, weightsUrl: pathToFileURL(tmpWeights) });
  check("CJS weightsPath (sync) & weightsUrl (async) load VIATNET3", cjsSync.hasV3Weights === true && cjsAsync.hasV3Weights === true);
} finally {
  fs.unlinkSync(tmpWeights);
}

// Optional golden_v3.json parity check if Colab artifacts are present in data/
const weightsPath = path.join(ROOT, "data", "viato-v3-int8.bin");
const goldenPath = path.join(ROOT, "data", "golden_v3.json");
if (fs.existsSync(weightsPath) && fs.existsSync(goldenPath)) {
  console.log("\n--- Running Golden Parity Check (data/viato-v3-int8.bin vs data/golden_v3.json) ---");
  const realWeights = fs.readFileSync(weightsPath);
  check("Real trained viato-v3-int8.bin loaded", engine.loadCustomWeights(realWeights) === true);
  const golden = JSON.parse(fs.readFileSync(goldenPath, "utf8"));
  let maxSqErr = 0, maxGlErr = 0, top1Match = 0;
  for (const g of golden) {
    engine.newGame();
    if (g.moves_prefix.length > 0) engine.playMoves(g.moves_prefix.join(" "));
    const out = debugEval(engine, g.mover_elo, g.tc_cls, g.platform, g.clk_before);
    maxSqErr = Math.max(maxSqErr, Math.abs(out.sqSum - g.sq_sum));
    for (let i = 0; i < 32; i++) maxGlErr = Math.max(maxGlErr, Math.abs(out.gl[i] - g.gl[i]));
    if (out.top5Idx[0] === g.top5_idx[0]) top1Match++;
  }
  check(
    "Golden encoder parity (sqSum & gl[32])",
    maxSqErr < 0.05 && maxGlErr < 0.01,
    `n=${golden.length} maxSqErr=${maxSqErr.toFixed(5)} maxGlErr=${maxGlErr.toFixed(5)} top1Match=${top1Match}/${golden.length}`
  );
} else {
  console.log("[SKIP] Golden parity check (place viato-v3-int8.bin & golden_v3.json in data/ after Colab training)");
}

console.log(`\nALL V3 RUNTIME CHECKS PASSED: ${passed}/${passed}`);
