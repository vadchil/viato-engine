import os from "node:os";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { fileURLToPath } from "node:url";
import { ViatoEngine } from "../dist/viato-engine.js";

/**
 * Multi-threaded Head-to-Head WASM Elo Ladder Calibration Tournament
 * Uses Node.js worker_threads across CPU cores to play full games between
 * Elo 1000, 1400, 1800, 2200, and 2500 directly on dist/viato-engine.wasm.
 */

if (!isMainThread) {
  const engineW = await ViatoEngine.create({ seed: 100001 });
  const engineB = await ViatoEngine.create({ seed: 200002 });

  function playGame(eloWhite, eloBlack, gameSeed) {
    engineW.newGame().setSeed(BigInt(gameSeed) * 2654435761n + 17n);
    engineB.newGame().setSeed(BigInt(gameSeed) * 2246822519n + 31n);

    for (let ply = 0; ply < 180; ply++) {
      const active = ply % 2 === 0 ? engineW : engineB;
      const other = ply % 2 === 0 ? engineB : engineW;
      const elo = ply % 2 === 0 ? eloWhite : eloBlack;

      const status = active.getGameStatus();
      if (status.isOver) {
        if (status.status === "checkmate") {
          return { result: ply % 2 === 0 ? 0.0 : 1.0, reason: "checkmate", plies: ply };
        }
        return { result: 0.5, reason: status.status, plies: ply };
      }

      const res = active.think({ elo, useBook: true, applyMove: true });
      if (!res.uci) return { result: 0.5, reason: "nomove", plies: ply };
      other.playMoves(res.uci);
    }

    // Adjudicate by Elo 2500 evaluation + material if game reaches 180 plies
    const adj = engineW.inspectPolicy({ elo: 2500 });
    const scoreW = adj.wdl[0] + 0.5 * adj.wdl[1];
    const result = scoreW > 0.72 ? 1.0 : scoreW < 0.28 ? 0.0 : 0.5;
    return { result, reason: "adjudicated", plies: 180 };
  }

  const results = [];
  for (const job of workerData.jobs) {
    const out = playGame(job.eloWhite, job.eloBlack, job.seed);
    results.push({ ...job, ...out });
  }
  parentPort.postMessage(results);
} else {
  const matches = [
    { id: "1400_vs_1000", low: 1000, high: 1400, games: 16 },
    { id: "1800_vs_1400", low: 1400, high: 1800, games: 16 },
    { id: "2200_vs_1800", low: 1800, high: 2200, games: 14 },
    { id: "2500_vs_2200", low: 2200, high: 2500, games: 12 },
    { id: "2200_vs_1000", low: 1000, high: 2200, games: 10 },
  ];

  const allJobs = [];
  for (const m of matches) {
    for (let g = 0; g < m.games; g++) {
      const highIsWhite = g % 2 === 0;
      allJobs.push({
        matchId: m.id,
        low: m.low,
        high: m.high,
        highIsWhite,
        eloWhite: highIsWhite ? m.high : m.low,
        eloBlack: highIsWhite ? m.low : m.high,
        seed: g * 97 + m.low * 13 + m.high * 7 + 1,
      });
    }
  }

  const numWorkers = Math.min(8, Math.max(2, os.cpus().length - 2));
  const buckets = Array.from({ length: numWorkers }, () => []);
  // Round-robin distribute heavy 2500 games evenly across workers
  allJobs.forEach((job, idx) => buckets[idx % numWorkers].push(job));

  const t0 = performance.now();
  const thisFile = fileURLToPath(import.meta.url);
  const allResults = (
    await Promise.all(
      buckets.map(
        (jobs) =>
          new Promise((resolve, reject) => {
            const w = new Worker(thisFile, { workerData: { jobs } });
            w.on("message", resolve);
            w.on("error", reject);
            w.on("exit", (code) => {
              if (code !== 0) reject(new Error(`Worker exited with code ${code}`));
            });
          })
      )
    )
  ).flat();

  const totalSec = ((performance.now() - t0) / 1000).toFixed(1);
  console.log(`=== VIATO ENGINE WASM ELO LADDER CALIBRATION (${allJobs.length} games, ${numWorkers} threads, ${totalSec}s) ===\n`);

  let allMonotonic = true;
  for (const m of matches) {
    const games = allResults.filter((r) => r.matchId === m.id);
    let score = 0;
    let wins = 0, draws = 0, losses = 0, mates = 0, totPlies = 0;
    for (const g of games) {
      const sHigh = g.highIsWhite ? g.result : 1.0 - g.result;
      score += sHigh;
      if (sHigh === 1.0) wins++;
      else if (sHigh === 0.5) draws++;
      else losses++;
      if (g.reason === "checkmate") mates++;
      totPlies += g.plies;
    }
    const pct = (100 * score) / games.length;
    const eloDiff = pct >= 99.5 ? "+600" : pct <= 0.5 ? "-600" : `${Math.round(-400 * Math.log10(1 / (pct / 100) - 1))}`;
    const ok = pct >= 60.0;
    if (!ok) allMonotonic = false;
    console.log(
      `Elo ${m.high} vs Elo ${m.low} (${games.length}g): ` +
      `score=${score.toFixed(1)}/${games.length} (${pct.toFixed(1)}%, est dElo=${eloDiff}) ` +
      `[+${wins} =${draws} -${losses}] mates=${mates} avgPlies=${(totPlies / games.length).toFixed(0)} -> ${ok ? "PASS" : "NEEDS TUNING"}`
    );
  }

  console.log(`\nCalibration Summary: ${allMonotonic ? "MONOTONIC LADDER PASS" : "REQUIRES CALIBRATION TUNING"}`);
  if (!allMonotonic) process.exitCode = 1;
}
