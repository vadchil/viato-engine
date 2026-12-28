export type ViatoStyle = "balanced" | "aggressive" | "solid" | "tactical" | "positional";
export type ViatoTimeControl = "bullet" | "blitz" | "rapid";
export type ViatoPlatform = "lichess" | "chesscom" | "fide";
export type ViatoStrategyMode = "neutral" | "simplify" | "complicate" | "endgame";
export type ViatoMoodStateName = "focused" | "normal" | "distracted" | "tilted";
export type ViatoTimePressure = "normal" | "stress" | "panic";
export type ViatoComplexityTier = "trivial" | "routine" | "complex" | "critical";

export interface ViatoCreateOptions {
  wasmUrl?: string | URL;
  wasmBytes?: ArrayBuffer | Uint8Array;
  weightsUrl?: string | URL;
  weightsBytes?: ArrayBuffer | Uint8Array;
  weightsPath?: string;
  elo?: number; // 1000..3000
  style?: ViatoStyle | number;
  timeControl?: ViatoTimeControl | number;
  platform?: ViatoPlatform | number;
  useBook?: boolean;
  enableStrategy?: boolean;
  enableMood?: boolean;
  enableAdaptive?: boolean;
  multiPv?: number; // 1..5
  mood?: number | "random";
  seed?: number | bigint;
}

export interface ViatoThinkOptions {
  elo?: number; // 1000..3000
  style?: ViatoStyle | number;
  timeControl?: ViatoTimeControl | number;
  platform?: ViatoPlatform | number;
  maxNodes?: number;
  useBook?: boolean;
  enableStrategy?: boolean;
  enableMood?: boolean;
  enableAdaptive?: boolean;
  multiPv?: number; // 1..5
  temperature?: number;
  timeLeftMs?: number;
  incMs?: number;
  applyMove?: boolean;
}

export interface ViatoMoodInfo {
  sessionMood: number;
  currentMood: number;
  state: ViatoMoodStateName;
  lastShift: number;
  blunderStreak: number;
}

export interface ViatoComplexityInfo {
  score: number;
  tier: ViatoComplexityTier;
  budgetMultiplier: number;
  baseNodes: number;
  extended: boolean;
  reason: string;
}

export interface ViatoCacheInfo {
  ttProbes: number;
  ttHits: number;
  hitRate: number;
  nnEvals: number;
}

export interface ViatoStrategyInfo {
  mode: ViatoStrategyMode;
  reason: string;
  phase: number;
  materialCp: number;
  promoted: string;
  demoted: string;
}

export interface ViatoPsychologyInfo {
  sessionMood: number;
  mood: number;
  state: ViatoMoodStateName;
  shift: number;
  timePressure: ViatoTimePressure;
  panicMode: boolean;
}

export interface ViatoCandidateMove {
  uci: string;
  san: string;
  prob: number;
  prior: number;
  q: number;
  visits: number;
  strategyDelta: number;
  rankBefore: number;
  rankAfter: number;
  tag: "promoted" | "demoted" | "unchanged";
}

export interface ViatoInsightLine {
  rank: number;
  uci: string;
  san: string;
  evalCp: number;
  wdl: [number, number, number];
  q: number;
  humanProb: number;
  prior: number;
  visits: number;
  motifs: string[];
  pvUci: string[];
  pvSan: string[];
}

export interface ViatoSearchResult {
  uci: string;
  san: string;
  elo: number;
  platform: ViatoPlatform;
  internalElo: number;
  evalCp: number;
  wdl: [number, number, number];
  entropy: number;
  thinkTimeMs: number;
  nodes: number;
  depth: number;
  fromBook: boolean;
  v3Weights: boolean;
  complexity: ViatoComplexityInfo;
  cache: ViatoCacheInfo;
  strategy: ViatoStrategyInfo;
  psychology: ViatoPsychologyInfo;
  pv: string[];
  candidates: ViatoCandidateMove[];
  insights: { lines: ViatoInsightLine[] };
  computeMs: number;
}

export interface ViatoPolicyInspection {
  elo: number;
  wdl: [number, number, number];
  evalCp: number;
  entropy: number;
  moves: Array<{ uci: string; san: string; prob: number }>;
}

export interface ViatoLegalMove {
  uci: string;
  san: string;
}

export interface ViatoGameStatus {
  code: number;
  status: "ongoing" | "checkmate" | "stalemate" | "draw_50move" | "draw_insufficient" | "draw_repetition";
  isOver: boolean;
}

export declare const STYLES: Readonly<Record<ViatoStyle, number>>;
export declare const TIME_CONTROLS: Readonly<Record<ViatoTimeControl, number>>;
export declare const PLATFORMS: Readonly<Record<ViatoPlatform, number>>;
export declare const GAME_STATUS: Readonly<Record<number, ViatoGameStatus["status"]>>;

export declare class ViatoEngine {
  netLoaded: boolean;
  bookLoaded: boolean;
  isV2: boolean;
  isV3: boolean;
  hasV3Weights: boolean;
  elo: number;
  style: ViatoStyle | number;
  timeControl: ViatoTimeControl | number;
  platform: ViatoPlatform | number;
  useBook: boolean;
  enableStrategy: boolean;
  enableMood: boolean;
  enableAdaptive: boolean;
  multiPv: number;

  static create(options?: ViatoCreateOptions): Promise<ViatoEngine>;
  setSeed(seed: number | bigint): this;
  setElo(elo: number): this;
  setStyle(style: ViatoStyle | number): this;
  setTimeControl(tc: ViatoTimeControl | number): this;
  setPlatform(platform: ViatoPlatform | number): this;
  setMultiPv(n: number): this;
  setMood(mood?: number | "random"): this;
  getMood(): ViatoMoodInfo;
  loadCustomWeights(uint8Array: Uint8Array | ArrayBuffer): boolean;
  loadWeightsFromUrl(weightsUrl: string | URL): Promise<boolean>;
  newGame(): this;
  setFen(fen: string): this;
  getFen(): string;
  setPosition(fen?: string, moves?: string | string[]): this;
  playMoves(moves: string | string[]): number;
  move(moveStr: string): boolean;
  getLegalMoves(): ViatoLegalMove[];
  getGameStatus(): ViatoGameStatus;
  inspectPolicy(options?: { elo?: number; temperature?: number }): ViatoPolicyInspection;
  think(options?: ViatoThinkOptions): ViatoSearchResult;
  bestMoveFromFen(fen: string, options?: ViatoThinkOptions): ViatoSearchResult;
}

export declare function createViatoEngine(options?: ViatoCreateOptions): Promise<ViatoEngine>;
export default ViatoEngine;
