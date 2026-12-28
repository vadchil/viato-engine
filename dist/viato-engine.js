/**
 * ViatoEngine V3 (Stage 1 Core) - Human-Like Neural Chess Engine (Elo 1000-3000)
 * 100% trained on real human games (zero Stockfish code, zero Stockfish labels).
 * Features:
 *   - Elo 1000-3000 (Beginner -> Super-GM) with Chess.com / Lichess / FIDE rating calibration
 *   - Depth-Adaptive Analysis (trivial / routine / complex / critical + mid-search extension)
 *   - Zobrist Transposition Table & NN Evaluation Cache
 *   - Grandmaster Multi-PV Insight (1-5 lines with SAN/UCI PV, WDL & tactical/positional motifs)
 *   - Context-Aware Strategy Layer (Simplify / Complicate / Endgame)
 *   - Psychological Mood System (Focused / Normal / Distracted / Tilted + Time Pressure <8s Panic)
 * Universal ES Module for Browser, Node.js, Deno, Bun, and Web Workers.
 */

export const STYLES = Object.freeze({
  balanced: 0,
  aggressive: 1,
  solid: 2,
  tactical: 3,
  positional: 4,
});

export const TIME_CONTROLS = Object.freeze({
  bullet: 0,
  blitz: 1,
  rapid: 2,
});

export const PLATFORMS = Object.freeze({
  lichess: 0,
  chesscom: 1,
  fide: 2,
});

export const GAME_STATUS = Object.freeze({
  0: "ongoing",
  1: "checkmate",
  2: "stalemate",
  3: "draw_50move",
  4: "draw_insufficient",
  5: "draw_repetition",
});

const encoder = new TextEncoder();
const decoder = new TextDecoder();

function resolveStyle(style) {
  if (typeof style === "number") return Math.max(0, Math.min(4, style | 0));
  if (typeof style === "string") {
    const key = style.toLowerCase();
    if (key in STYLES) return STYLES[key];
  }
  return STYLES.balanced;
}

function resolveTimeControl(tc) {
  if (typeof tc === "number") return Math.max(0, Math.min(2, tc | 0));
  if (typeof tc === "string") {
    const key = tc.toLowerCase();
    if (key in TIME_CONTROLS) return TIME_CONTROLS[key];
  }
  return TIME_CONTROLS.blitz;
}

function resolvePlatform(plat) {
  if (typeof plat === "number") return Math.max(0, Math.min(2, plat | 0));
  if (typeof plat === "string") {
    const key = plat.toLowerCase().replace(/[^a-z]/g, "");
    if (key === "chesscom" || key === "chess") return PLATFORMS.chesscom;
    if (key === "fide") return PLATFORMS.fide;
    if (key === "lichess") return PLATFORMS.lichess;
  }
  return PLATFORMS.lichess;
}

async function fetchBinarySource(source, label = "ViatoEngine asset") {
  const isHttp =
    (typeof source === "string" && /^https?:\/\//i.test(source)) ||
    (source instanceof URL && (source.protocol === "http:" || source.protocol === "https:"));

  if (!isHttp && typeof process !== "undefined" && process.versions && process.versions.node) {
    const fs = await import("node:fs");
    const url = await import("node:url");
    const filePath =
      typeof source === "string"
        ? source.startsWith("file:")
          ? url.fileURLToPath(source)
          : source
        : url.fileURLToPath(source);
    const buf = fs.readFileSync(filePath);
    return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  }

  const resp = await fetch(source);
  if (!resp.ok) {
    throw new Error(`Failed to fetch ${label} (${resp.status}): ${source}`);
  }
  return await resp.arrayBuffer();
}

async function loadWasmBytes(options = {}) {
  if (options.wasmBytes) {
    return options.wasmBytes instanceof ArrayBuffer
      ? options.wasmBytes
      : options.wasmBytes.buffer.slice(
          options.wasmBytes.byteOffset,
          options.wasmBytes.byteOffset + options.wasmBytes.byteLength
        );
  }
  const wasmUrl = options.wasmUrl || new URL("./viato-engine.wasm", import.meta.url);
  return await fetchBinarySource(wasmUrl, "ViatoEngine WASM");
}

export class ViatoEngine {
  constructor(instance, defaults = {}) {
    this._instance = instance;
    this._ex = instance.exports;
    this._mem = this._ex.memory;
    this._inPtr = this._ex.viato_in_ptr();
    this._inCap = this._ex.viato_in_cap();
    this._outPtr = this._ex.viato_out_ptr();
    this._uploadPtr = this._ex.viato_upload_ptr();
    this._uploadCap = this._ex.viato_upload_cap();

    const initFlags = this._ex.viato_init();
    this.netLoaded = (initFlags & 1) !== 0;
    this.bookLoaded = (initFlags & 2) !== 0;
    this.isV2 = (initFlags & 4) !== 0;
    this.isV3 = (initFlags & 8) !== 0;
    this.hasV3Weights = (initFlags & 16) !== 0;

    this.elo = typeof defaults.elo === "number" ? Math.max(1000, Math.min(3000, Math.round(defaults.elo))) : 1600;
    this.style = defaults.style || "balanced";
    this.timeControl = defaults.timeControl || "blitz";
    this.platform = defaults.platform || "lichess";
    this.useBook = defaults.useBook !== false;
    this.enableStrategy = defaults.enableStrategy !== false;
    this.enableMood = defaults.enableMood !== false;
    this.enableAdaptive = defaults.enableAdaptive !== false;
    this.multiPv = typeof defaults.multiPv === "number" ? Math.max(1, Math.min(5, defaults.multiPv | 0)) : 3;

    if (defaults.seed !== undefined) {
      this.setSeed(defaults.seed);
    } else {
      const s1 = (Date.now() ^ (Math.random() * 0xffffffff)) >>> 0;
      const s2 = ((Math.random() * 0xffffffff) ^ 0x9e3779b9) >>> 0;
      this._ex.viato_set_seed(s1, s2);
    }

    if (typeof defaults.mood === "number") {
      this.setMood(defaults.mood);
    } else if (defaults.mood === "random") {
      this.setMood(0);
    } else {
      this.setMood(1.0);
    }
  }

  static async create(options = {}) {
    const bytes = await loadWasmBytes(options);
    const { instance } = await WebAssembly.instantiate(bytes, {});
    const engine = new ViatoEngine(instance, options);
    if (options.weightsBytes) {
      if (!engine.loadCustomWeights(options.weightsBytes)) {
        throw new Error("Invalid custom weights binary");
      }
    } else if (options.weightsUrl) {
      await engine.loadWeightsFromUrl(options.weightsUrl);
    }
    return engine;
  }

  _writeIn(str) {
    const encoded = encoder.encode(str);
    if (encoded.length + 1 > this._inCap) {
      throw new Error(`Input exceeds WASM buffer capacity (${this._inCap})`);
    }
    const view = new Uint8Array(this._mem.buffer, this._inPtr, this._inCap);
    view.set(encoded);
    view[encoded.length] = 0;
  }

  _readOut(len) {
    const view = new Uint8Array(this._mem.buffer, this._outPtr, len);
    return decoder.decode(view);
  }

  setSeed(seed) {
    const big = typeof seed === "bigint" ? seed : BigInt(Math.floor(Number(seed) || 1));
    const lo = Number(big & 0xffffffffn) >>> 0;
    const hi = Number((big >> 32n) & 0xffffffffn) >>> 0;
    this._ex.viato_set_seed(lo, hi);
    return this;
  }

  setElo(elo) {
    this.elo = Math.max(1000, Math.min(3000, Math.round(Number(elo) || 1600)));
    return this;
  }

  setStyle(style) {
    this.style = style;
    return this;
  }

  setTimeControl(tc) {
    this.timeControl = tc;
    return this;
  }

  setPlatform(platform) {
    this.platform = platform;
    return this;
  }

  setMultiPv(n) {
    this.multiPv = Math.max(1, Math.min(5, Math.round(Number(n) || 3)));
    return this;
  }

  setMood(mood = 0) {
    if (!this._ex.viato_set_mood) return this;
    const val = mood === "random" ? 0 : Number(mood);
    this._ex.viato_set_mood(Number.isFinite(val) ? val : 1.0);
    return this;
  }

  getMood() {
    if (!this._ex.viato_get_mood_json) {
      return { sessionMood: 1.0, currentMood: 1.0, state: "normal", lastShift: 0, blunderStreak: 0 };
    }
    return JSON.parse(this._readOut(this._ex.viato_get_mood_json()));
  }

  loadCustomWeights(uint8Array) {
    const bytes = uint8Array instanceof Uint8Array ? uint8Array : new Uint8Array(uint8Array);
    if (bytes.length > this._uploadCap) {
      throw new Error(`Weights exceed upload buffer (${this._uploadCap} bytes)`);
    }
    new Uint8Array(this._mem.buffer, this._uploadPtr, bytes.length).set(bytes);
    const ok = this._ex.viato_load_custom_weights(bytes.length) === 1;
    if (ok) {
      this.netLoaded = true;
      this.hasV3Weights = this._ex.viato_has_v3_weights ? this._ex.viato_has_v3_weights() === 1 : false;
    }
    return ok;
  }

  async loadWeightsFromUrl(weightsUrl) {
    const bytes = await fetchBinarySource(weightsUrl, "ViatoEngine weights");
    if (!this.loadCustomWeights(bytes)) {
      throw new Error(`Invalid custom weights binary: ${weightsUrl}`);
    }
    return true;
  }

  newGame() {
    this._ex.viato_new_game();
    return this;
  }

  setFen(fen) {
    this._writeIn(fen);
    if (this._ex.viato_set_fen() !== 1) {
      throw new Error(`Invalid FEN: ${fen}`);
    }
    return this;
  }

  getFen() {
    const len = this._ex.viato_get_fen();
    return this._readOut(len);
  }

  setPosition(fen = "startpos", moves = []) {
    if (!fen || fen === "startpos") {
      this.newGame();
    } else {
      this.setFen(fen);
    }
    const moveStr = Array.isArray(moves) ? moves.join(" ") : String(moves || "");
    if (moveStr.trim().length > 0) {
      const applied = this.playMoves(moveStr);
      if (applied < 0) {
        throw new Error(`Illegal move in sequence: ${moveStr}`);
      }
    }
    return this;
  }

  playMoves(moves) {
    const str = Array.isArray(moves) ? moves.join(" ") : String(moves || "");
    this._writeIn(str);
    return this._ex.viato_apply_moves();
  }

  move(moveStr) {
    return this.playMoves(moveStr) === 1;
  }

  getLegalMoves() {
    const len = this._ex.viato_legal_moves_json();
    return JSON.parse(this._readOut(len));
  }

  getGameStatus() {
    const code = this._ex.viato_game_status();
    return {
      code,
      status: GAME_STATUS[code] || "ongoing",
      isOver: code !== 0,
    };
  }

  inspectPolicy(options = {}) {
    const elo = Math.max(1000, Math.min(3000, Math.round(options.elo ?? this.elo)));
    const temp = typeof options.temperature === "number" ? options.temperature : 1.0;
    const len = this._ex.viato_inspect_policy_json(elo, temp);
    return JSON.parse(this._readOut(len));
  }

  think(options = {}) {
    const elo = Math.max(1000, Math.min(3000, Math.round(options.elo ?? this.elo)));
    const style = resolveStyle(options.style ?? this.style);
    const maxNodes = options.maxNodes ? Math.max(1, options.maxNodes | 0) : 0;
    const useBook = (options.useBook ?? this.useBook) ? 1 : 0;
    const temp = typeof options.temperature === "number" ? options.temperature : 0.0;
    const timeLeftMs = options.timeLeftMs ? Math.max(0, options.timeLeftMs | 0) : 0;
    const incMs = options.incMs ? Math.max(0, options.incMs | 0) : 0;
    const tcClass = resolveTimeControl(options.timeControl ?? this.timeControl);
    const enableStrategy = (options.enableStrategy ?? this.enableStrategy) ? 1 : 0;
    const enableMood = (options.enableMood ?? this.enableMood) ? 1 : 0;
    const platform = resolvePlatform(options.platform ?? this.platform);
    const enableAdaptive = (options.enableAdaptive ?? this.enableAdaptive) ? 1 : 0;
    const multiPv = Math.max(1, Math.min(5, Math.round(options.multiPv ?? this.multiPv)));

    const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
    const len = this._ex.viato_search_v3_json
      ? this._ex.viato_search_v3_json(
          elo, style, maxNodes, useBook, temp, timeLeftMs, incMs,
          tcClass, enableStrategy, enableMood, platform, enableAdaptive, multiPv
        )
      : this._ex.viato_search_v2_json
        ? this._ex.viato_search_v2_json(elo, style, maxNodes, useBook, temp, timeLeftMs, incMs, tcClass, enableStrategy, enableMood)
        : this._ex.viato_search_json(elo, style, maxNodes, useBook, temp, timeLeftMs, incMs);
    const elapsedMs = (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0;

    const result = JSON.parse(this._readOut(len));
    result.computeMs = Math.round(elapsedMs * 100) / 100;

    if (options.applyMove && result.uci) {
      this.playMoves(result.uci);
    }
    return result;
  }

  bestMoveFromFen(fen, options = {}) {
    this.setFen(fen);
    return this.think(options);
  }
}

export async function createViatoEngine(options = {}) {
  return ViatoEngine.create(options);
}

export default ViatoEngine;
