#!/usr/bin/env node
/**
 * ViatoEngine V3 UCI Protocol CLI (Elo 1000-3000 + MultiPV + Depth-Adaptive + Strategy + Mood)
 * Usage: node dist/viato-uci.js
 */
import readline from "node:readline";
import { ViatoEngine } from "./viato-engine.js";

const engine = await ViatoEngine.create({
  elo: 1600,
  style: "balanced",
  platform: "lichess",
  useBook: true,
  enableStrategy: true,
  enableMood: true,
  enableAdaptive: true,
  multiPv: 3,
});

let opts = {
  elo: 1600,
  style: "balanced",
  timeControl: "blitz",
  platform: "lichess",
  ownBook: true,
  enableStrategy: true,
  enableMood: true,
  enableAdaptive: true,
  multiPv: 3,
  simulateThinkTime: false,
};

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });

function send(line) {
  process.stdout.write(line + "\n");
}

rl.on("line", async (raw) => {
  const line = raw.trim();
  if (!line) return;
  const parts = line.split(/\s+/);
  const cmd = parts[0];

  if (cmd === "uci") {
    send("id name ViatoEngine 3.0-dev (Human Neural WASM 1000-3000 + Adaptive + MultiPV)");
    send("id author ViatoEngine Project");
    send("option name UCI_LimitStrength type check default true");
    send("option name UCI_Elo type spin default 1600 min 1000 max 3000");
    send("option name MultiPV type spin default 3 min 1 max 5");
    send("option name Platform type combo default lichess var lichess var chesscom var fide");
    send("option name Personality type combo default balanced var balanced var aggressive var solid var tactical var positional");
    send("option name TimeControl type combo default blitz var bullet var blitz var rapid");
    send("option name DepthAdaptive type check default true");
    send("option name EnableStrategyLayer type check default true");
    send("option name EnableMoodSystem type check default true");
    send("option name SessionMood type spin default 100 min 60 max 175");
    send("option name OwnBook type check default true");
    send("option name SimulateThinkTime type check default false");
    send("uciok");
  } else if (cmd === "isready") {
    send("readyok");
  } else if (cmd === "ucinewgame") {
    engine.newGame();
  } else if (cmd === "setoption") {
    const nameIdx = parts.indexOf("name");
    const valIdx = parts.indexOf("value");
    if (nameIdx >= 0 && valIdx > nameIdx) {
      const name = parts.slice(nameIdx + 1, valIdx).join(" ").toLowerCase();
      const val = parts.slice(valIdx + 1).join(" ").trim();
      if (name === "uci_elo") {
        opts.elo = Math.max(1000, Math.min(3000, parseInt(val, 10) || 1600));
        engine.setElo(opts.elo);
      } else if (name === "multipv") {
        opts.multiPv = Math.max(1, Math.min(5, parseInt(val, 10) || 3));
        engine.setMultiPv(opts.multiPv);
      } else if (name === "platform") {
        opts.platform = val.toLowerCase();
        engine.setPlatform(opts.platform);
      } else if (name === "personality") {
        opts.style = val.toLowerCase();
        engine.setStyle(opts.style);
      } else if (name === "timecontrol") {
        opts.timeControl = val.toLowerCase();
        engine.setTimeControl(opts.timeControl);
      } else if (name === "depthadaptive") {
        opts.enableAdaptive = val.toLowerCase() === "true";
        engine.enableAdaptive = opts.enableAdaptive;
      } else if (name === "enablestrategylayer") {
        opts.enableStrategy = val.toLowerCase() === "true";
        engine.enableStrategy = opts.enableStrategy;
      } else if (name === "enablemoodsystem") {
        opts.enableMood = val.toLowerCase() === "true";
        engine.enableMood = opts.enableMood;
      } else if (name === "sessionmood") {
        const m = (parseInt(val, 10) || 100) / 100;
        engine.setMood(m);
      } else if (name === "ownbook") {
        opts.ownBook = val.toLowerCase() === "true";
        engine.useBook = opts.ownBook;
      } else if (name === "simulatethinktime") {
        opts.simulateThinkTime = val.toLowerCase() === "true";
      }
    }
  } else if (cmd === "position") {
    const movesIdx = parts.indexOf("moves");
    let fen = "startpos";
    if (parts[1] === "fen") {
      const fenEnd = movesIdx >= 0 ? movesIdx : parts.length;
      fen = parts.slice(2, fenEnd).join(" ");
    }
    const moves = movesIdx >= 0 ? parts.slice(movesIdx + 1) : [];
    try {
      engine.setPosition(fen, moves);
    } catch (e) {
      send(`info string error ${e.message}`);
    }
  } else if (cmd === "go") {
    let maxNodes = 0;
    let wtime = 0, btime = 0, winc = 0, binc = 0;
    for (let i = 1; i < parts.length; i++) {
      if (parts[i] === "nodes" && parts[i + 1]) maxNodes = parseInt(parts[++i], 10) || 0;
      else if (parts[i] === "wtime" && parts[i + 1]) wtime = parseInt(parts[++i], 10) || 0;
      else if (parts[i] === "btime" && parts[i + 1]) btime = parseInt(parts[++i], 10) || 0;
      else if (parts[i] === "winc" && parts[i + 1]) winc = parseInt(parts[++i], 10) || 0;
      else if (parts[i] === "binc" && parts[i + 1]) binc = parseInt(parts[++i], 10) || 0;
    }
    const stm = engine.getFen().split(" ")[1];
    const timeLeftMs = stm === "w" ? wtime : btime;
    const incMs = stm === "w" ? winc : binc;

    const res = engine.think({
      elo: opts.elo,
      style: opts.style,
      timeControl: opts.timeControl,
      platform: opts.platform,
      maxNodes,
      useBook: opts.ownBook,
      enableStrategy: opts.enableStrategy,
      enableMood: opts.enableMood,
      enableAdaptive: opts.enableAdaptive,
      multiPv: opts.multiPv,
      timeLeftMs,
      incMs,
    });

    if (opts.simulateThinkTime && res.thinkTimeMs > res.computeMs) {
      const wait = Math.min(12000, Math.max(0, res.thinkTimeMs - res.computeMs));
      await new Promise((r) => setTimeout(r, wait));
    }

    const lines = res.insights && res.insights.lines && res.insights.lines.length > 0 ? res.insights.lines : null;
    if (lines) {
      for (const l of lines) {
        const wdl1000 = l.wdl.map((x) => Math.round(x * 1000)).join(" ");
        const pvStr = (l.pvUci || [l.uci]).join(" ");
        send(
          `info depth ${res.depth} multipv ${l.rank} nodes ${res.nodes} time ${Math.max(1, Math.round(res.computeMs))} score cp ${l.evalCp} wdl ${wdl1000} pv ${pvStr}`
        );
      }
    }
    const strat = res.strategy ? res.strategy.mode : "neutral";
    const psy = res.psychology ? `${res.psychology.state}(${res.psychology.mood.toFixed(2)})/${res.psychology.timePressure}` : "normal";
    const comp = res.complexity ? `${res.complexity.tier}(${res.complexity.score.toFixed(2)})` : "routine";
    const tt = res.cache ? `${res.cache.ttHits}/${res.cache.ttProbes}` : "0/0";
    send(`info string strategy=${strat} mood=${psy} complexity=${comp} tt=${tt} humanThinkMs=${res.thinkTimeMs} book=${res.fromBook}`);
    send(`bestmove ${res.uci || "0000"}`);
  } else if (cmd === "d") {
    send(`info string fen ${engine.getFen()}`);
  } else if (cmd === "quit") {
    process.exit(0);
  }
});
