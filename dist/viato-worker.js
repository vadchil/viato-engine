import { ViatoEngine } from "./viato-engine.js";

let engine = null;

self.onmessage = async (event) => {
  const { id, type, payload = {} } = event.data || {};
  try {
    if (type === "init") {
      engine = await ViatoEngine.create(payload);
      self.postMessage({
        id,
        ok: true,
        result: {
          netLoaded: engine.netLoaded,
          bookLoaded: engine.bookLoaded,
          isV2: engine.isV2,
          isV3: engine.isV3,
          hasV3Weights: engine.hasV3Weights,
          mood: engine.getMood(),
          fen: engine.getFen(),
        },
      });
      return;
    }
    if (!engine) {
      engine = await ViatoEngine.create();
    }
    switch (type) {
      case "newGame":
        engine.newGame();
        self.postMessage({ id, ok: true, result: { fen: engine.getFen(), mood: engine.getMood() } });
        break;
      case "setMood":
        engine.setMood(payload.mood ?? 0);
        self.postMessage({ id, ok: true, result: engine.getMood() });
        break;
      case "getMood":
        self.postMessage({ id, ok: true, result: engine.getMood() });
        break;
      case "setPosition":
        engine.setPosition(payload.fen || "startpos", payload.moves || []);
        self.postMessage({ id, ok: true, result: { fen: engine.getFen(), status: engine.getGameStatus() } });
        break;
      case "playMoves": {
        const applied = engine.playMoves(payload.moves || "");
        self.postMessage({ id, ok: applied >= 0, result: { applied, fen: engine.getFen(), status: engine.getGameStatus() } });
        break;
      }
      case "legalMoves":
        self.postMessage({ id, ok: true, result: engine.getLegalMoves() });
        break;
      case "inspectPolicy":
        self.postMessage({ id, ok: true, result: engine.inspectPolicy(payload) });
        break;
      case "think": {
        const res = engine.think(payload);
        self.postMessage({ id, ok: true, result: { ...res, fen: engine.getFen(), status: engine.getGameStatus() } });
        break;
      }
      case "loadWeights": {
        const ok = engine.loadCustomWeights(payload.bytes || payload);
        self.postMessage({ id, ok, result: { netLoaded: engine.netLoaded, hasV3Weights: engine.hasV3Weights } });
        break;
      }
      case "loadWeightsFromUrl": {
        await engine.loadWeightsFromUrl(payload.url || payload);
        self.postMessage({ id, ok: true, result: { netLoaded: engine.netLoaded, hasV3Weights: engine.hasV3Weights } });
        break;
      }
      default:
        throw new Error(`Unknown worker command: ${type}`);
    }
  } catch (err) {
    self.postMessage({ id, ok: false, error: err && err.message ? err.message : String(err) });
  }
};
