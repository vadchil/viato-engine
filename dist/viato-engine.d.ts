export type ViatoStyle = "balanced" | "aggressive" | "solid" | "tactical" | "positional";
export type ViatoTimeControl = "bullet" | "blitz" | "rapid";
export type ViatoStrategyMode = "neutral" | "simplify" | "complicate" | "endgame";
export type ViatoMoodStateName = "focused" | "normal" | "distracted" | "tilted";
export type ViatoTimePressure = "normal" | "stress" | "panic";

export interface ViatoCreateOptions {
  wasmUrl?: string | URL;
  wasmBytes?: ArrayBuffer | Uint8Array;
  elo?: number;
  style?: ViatoStyle | number;
  timeControl?: ViatoTimeControl | number;
  useBook?: boolean;
  enableStrategy?: boolean;
  enableMood?: boolean;
  mood?: number | "random";
  seed?: number | bigint;
}

export interface ViatoThinkOptions {
  elo?: number;
  style?: ViatoStyle | number;
  timeControl?: ViatoTimeControl | number;
  maxNodes?: number;
  useBook?: boolean;
  enableStrategy?: boolean;
  enableMood?: boolean;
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

export interface ViatoSearchResult {
  uci: string;
  san: string;
  elo: number;
  evalCp: number;
  wdl: [number, number, number];
  entropy: number;
  thinkTimeMs: number;
  nodes: number;
  depth: number;
  fromBook: boolean;
  strategy: ViatoStrategyInfo;
  psychology: ViatoPsychologyInfo;
  pv: string[];
  candidates: ViatoCandidateMove[];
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
export declare const GAME_STATUS: Readonly<Record<number, ViatoGameStatus["status"]>>;

export declare class ViatoEngine {
  netLoaded: boolean;
  bookLoaded: boolean;
  isV2: boolean;
  elo: number;
  style: ViatoStyle | number;
  timeControl: ViatoTimeControl | number;
  useBook: boolean;
  enableStrategy: boolean;
  enableMood: boolean;

  static create(options?: ViatoCreateOptions): Promise<ViatoEngine>;
  setSeed(seed: number | bigint): this;
  setElo(elo: number): this;
  setStyle(style: ViatoStyle | number): this;
  setTimeControl(tc: ViatoTimeControl | number): this;
  setMood(mood?: number | "random"): this;
  getMood(): ViatoMoodInfo;
  loadCustomWeights(uint8Array: Uint8Array | ArrayBuffer): boolean;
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
