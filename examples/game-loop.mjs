/**
 * ViatoEngine V2 — Simulated Human Blitz Match Loop (Elo 1650 vs Elo 1950)
 * Demonstrates live Strategy Layer shifts, In-Game Mood/Tilt tracking, and Clock Pressure.
 * Run: npm run example:game
 */
import { ViatoEngine } from "../dist/viato-engine.js";

const white = await ViatoEngine.create({ elo: 1650, style: "aggressive", mood: "random", seed: 101 });
const black = await ViatoEngine.create({ elo: 1950, style: "solid", mood: "random", seed: 202 });

let wClock = 180000;
let bClock = 180000;
const inc = 2000;

console.log(`Initial Moods | White (1650): ${white.getMood().state} (${white.getMood().currentMood}) | Black (1950): ${black.getMood().state} (${black.getMood().currentMood})\n`);

for (let ply = 0; ply < 24; ply++) {
  const isWhite = ply % 2 === 0;
  const active = isWhite ? white : black;
  const other = isWhite ? black : white;
  const clock = isWhite ? wClock : bClock;

  const status = active.getGameStatus();
  if (status.isOver) {
    console.log(`Game Over: ${status.status}`);
    break;
  }

  const res = active.think({ timeLeftMs: clock, incMs: inc, applyMove: true });
  other.playMoves(res.uci);

  if (isWhite) wClock = Math.max(1000, wClock - res.thinkTimeMs + inc);
  else bClock = Math.max(1000, bClock - res.thinkTimeMs + inc);

  const moveNum = `${Math.floor(ply / 2) + 1}${isWhite ? "." : "..."}`;
  console.log(
    `${moveNum.padEnd(5)} ${res.san.padEnd(6)} | eval=${String(res.evalCp).padStart(5)}cp | ` +
    `strat=${res.strategy.mode.padEnd(10)} | mood=${res.psychology.state}(${res.psychology.mood.toFixed(2)}) | ` +
    `tp=${res.psychology.timePressure.padEnd(6)} | think=${(res.thinkTimeMs / 1000).toFixed(1)}s`
  );
}
