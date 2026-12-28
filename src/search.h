#ifndef VIATO_SEARCH_H
#define VIATO_SEARCH_H

#include "chess.h"
#include "features.h"
#include "book.h"
#include "nn.h"
#include "nn_v3.h"
#include "strategy.h"
#include "mood.h"
#include "tt.h"

// Personalities
#define STYLE_BALANCED    0
#define STYLE_AGGRESSIVE  1
#define STYLE_SOLID       2
#define STYLE_TACTICAL    3
#define STYLE_POSITIONAL  4

// Depth-Adaptive Complexity Tiers
#define COMP_TRIVIAL   0
#define COMP_ROUTINE   1
#define COMP_COMPLEX   2
#define COMP_CRITICAL  3

// Grandmaster Insight Motif Bitmask
#define MOTIF_CHECK           (1u << 0)
#define MOTIF_WINNING_TACTIC  (1u << 1)
#define MOTIF_FORK_THREAT     (1u << 2)
#define MOTIF_KING_ATTACK     (1u << 3)
#define MOTIF_QUEEN_TRADE     (1u << 4)
#define MOTIF_PIECE_TRADE     (1u << 5)
#define MOTIF_PASSED_PAWN     (1u << 6)
#define MOTIF_KING_ACTIVATION (1u << 7)
#define MOTIF_OUTPOST         (1u << 8)
#define MOTIF_OPEN_FILE       (1u << 9)
#define MOTIF_CENTER_CONTROL  (1u << 10)
#define MOTIF_HANGING_DEFENSE (1u << 11)
#define MOTIF_CASTLING        (1u << 12)
#define MOTIF_DEVELOPMENT     (1u << 13)
#define MOTIF_RECAPTURE       (1u << 14)

// Search arena limits (static allocation -> zero malloc, works in wasm32 -nostdlib)
#define MAX_MCTS_NODES   16384
#define MAX_MCTS_EDGES   262144
#define V3_MAX_AUTO_SIMS 48
#define MAX_HISTORY     512
#define MAX_PV_LEN      16
#define MAX_MULTI_PV    5

typedef struct {
    Move     move;
    float    prior;
    float    w_sum;
    uint32_t visits;
    int32_t  child;
} MctsEdge;

typedef struct {
    int32_t  edge_start;
    uint16_t num_edges;
    uint8_t  expanded;
    uint8_t  terminal;  // 0=no, 1=loss(checkmated), 2=draw
    uint32_t visits;
    float    value_eval;
} MctsNode;

typedef struct {
    float    elo;             // 1000..3000 (continuous, supports Beginner -> Super-GM)
    int      style;           // 0..4
    int      max_nodes;       // 0 = auto-calibrated by Elo + Depth-Adaptive Analysis
    int      use_book;        // 1 = enabled, 0 = disabled
    float    temp_override;   // <=0 = auto-calibrated by Elo
    int      time_left_ms;    // remaining clock in ms (>30s Normal, 8-30s Stress, <8s Panic)
    int      inc_ms;          // increment in ms
    int      tc_class;        // 0=Bullet, 1=Blitz, 2=Rapid
    int      enable_strategy; // 1 = Context-Aware Strategy Layer (Simplify/Complicate/Endgame)
    int      enable_mood;     // 1 = Psychological Mood + In-Game Tilt + Time Pressure
    int      platform;        // 0=Lichess, 1=Chess.com, 2=FIDE
    int      enable_adaptive; // 1 = Depth-Adaptive Analysis based on position complexity
    int      multi_pv;        // 1..5 Grandmaster Multi-PV lines (default 3)
    uint64_t seed;            // 0 = advance internal PRNG
} SearchConfig;

typedef struct {
    Move     move;
    float    eval_cp;
    float    win_prob;
    float    draw_prob;
    float    loss_prob;
    float    q;
    float    human_prob;
    float    prior;
    uint32_t visits;
    uint32_t motif_mask;
    int      pv_len;
    Move     pv[MAX_PV_LEN];
} InsightLine;

typedef struct {
    Move     best_move;
    float    win_prob;
    float    draw_prob;
    float    loss_prob;
    float    eval_cp;
    float    entropy;
    int      think_time_ms;
    int      nodes;
    int      max_depth;
    int      from_book;
    int      pv_len;
    Move     pv[MAX_PV_LEN];

    // Rating Platform Calibration
    int      platform;
    float    internal_elo;

    // Depth-Adaptive Analysis Telemetry
    float    complexity_score; // 0.0..1.0
    int      complexity_tier;  // 0=trivial, 1=routine, 2=complex, 3=critical
    float    budget_mult;
    int      base_nodes;
    int      adaptive_extended; // 1 if mid-search critical extension fired

    // Transposition Table / NN Cache Telemetry
    uint32_t tt_probes;
    uint32_t tt_hits;
    uint32_t nn_evals;

    // Context-Aware Strategy Layer Telemetry
    int      strat_mode;
    float    strat_phase;
    int      strat_material_cp;
    Move     strat_promoted;
    Move     strat_demoted;

    // Psychological Mood & Time Pressure Telemetry
    float    session_mood;
    float    current_mood;
    float    mood_shift;
    int      mood_state;
    int      time_pressure;

    // Top-8 Candidates with Strategy Before/After Ranks
    int      num_candidates;
    Move     cand_moves[8];
    float    cand_probs[8];
    float    cand_priors[8];
    float    cand_q[8];
    uint32_t cand_visits[8];
    float    cand_strat_delta[8];
    int      cand_rank_before[8];
    int      cand_rank_after[8];

    // Grandmaster Multi-PV Insight Lines
    int         num_insights;
    InsightLine insights[MAX_MULTI_PV];
} SearchResult;

typedef struct {
    ViatoNet             net;
    int                  net_loaded;
    ViatoNetV3           net_v3;
    V3Scratch            v3_scratch;
    int                  v3_loaded;
    uint8_t              prev_piece[64];
    int                  has_prev_piece;
    OpeningBook          book;
    int                  book_loaded;
    MoodState            mood;
    NnTranspositionTable tt;
    uint64_t             rng;
    uint64_t             history[MAX_HISTORY];
    int                  history_len;

    MctsNode             nodes[MAX_MCTS_NODES];
    MctsEdge             edges[MAX_MCTS_EDGES];
    int                  node_count;
    int                  edge_count;
} ViatoEngineState;

static inline const char *complexity_tier_name(int tier) {
    switch (tier) {
        case COMP_TRIVIAL:  return "trivial";
        case COMP_COMPLEX:  return "complex";
        case COMP_CRITICAL: return "critical";
        default:            return "routine";
    }
}

static inline const char *complexity_tier_reason(int tier, int extended) {
    if (extended) return "Critical tactical swing detected mid-search: extended depth and simulations";
    switch (tier) {
        case COMP_TRIVIAL:  return "Clear forcing or obvious move: resolved rapidly with reduced node budget";
        case COMP_COMPLEX:  return "Multi-candidate positional/tactical tension: increased analysis depth";
        case COMP_CRITICAL: return "High tactical volatility or close top candidates: maximum depth-adaptive budget";
        default:            return "Standard human decision complexity: balanced Elo-calibrated depth";
    }
}

static inline uint64_t v_rng_next(ViatoEngineState *st) {
    uint64_t x = st->rng;
    if (x == 0) x = 0x9E3779B97F4A7C15ULL;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    st->rng = x;
    return x;
}

static inline float v_rand01(ViatoEngineState *st) {
    return (float)((v_rng_next(st) >> 40) & 0xFFFFFFu) / (float)0x1000000u;
}

static inline float v_randn(ViatoEngineState *st) {
    float s = 0.0f;
    for (int i = 0; i < 6; i++) s += v_rand01(st);
    return (s - 3.0f) * 1.41421356f;
}

static inline float sample_session_mood(ViatoEngineState *st) {
    float r = v_rand01(st);
    if (r < 0.22f) return 0.72f + v_rand01(st) * 0.12f;
    if (r < 0.72f) return 0.86f + v_rand01(st) * 0.23f;
    if (r < 0.90f) return 1.11f + v_rand01(st) * 0.23f;
    return 1.36f + v_rand01(st) * 0.22f;
}

static inline int is_repetition(const ViatoEngineState *st, uint64_t hash, const uint64_t *path, int path_len) {
    int count = 0;
    for (int i = 0; i < st->history_len; i++) if (st->history[i] == hash) count++;
    for (int i = 0; i < path_len; i++) if (path[i] == hash) count++;
    return count >= 2;
}

static inline int material_cp_stm(const Board *b) {
    int us = b->side, them = us ^ 1;
    int score =
        (popcount64(b->bb[us][PAWN])   - popcount64(b->bb[them][PAWN]))   * 100 +
        (popcount64(b->bb[us][KNIGHT]) - popcount64(b->bb[them][KNIGHT])) * 315 +
        (popcount64(b->bb[us][BISHOP]) - popcount64(b->bb[them][BISHOP])) * 330 +
        (popcount64(b->bb[us][ROOK])   - popcount64(b->bb[them][ROOK]))   * 500 +
        (popcount64(b->bb[us][QUEEN])  - popcount64(b->bb[them][QUEEN]))  * 910;
    if (popcount64(b->bb[us][BISHOP]) >= 2) score += 30;
    if (popcount64(b->bb[them][BISHOP]) >= 2) score -= 30;
    return score;
}

static int tactical_qsearch(const Board *b, int ply, int max_ply, int alpha, int beta) {
    int chk = in_check(b, b->side);
    if (!chk) {
        int stand = material_cp_stm(b);
        if (stand >= beta) return beta;
        if (stand > alpha) alpha = stand;
        if (ply >= max_ply) return alpha;
    } else if (ply >= max_ply + 2) {
        return material_cp_stm(b);
    }

    Move moves[256];
    int n = gen_legal_moves(b, moves);
    if (n == 0) return chk ? (-20000 + ply * 50) : 0;

    Move fmoves[64];
    int  fscores[64];
    int  nf = 0;
    for (int i = 0; i < n && nf < 64; i++) {
        Move m = moves[i];
        int cap = move_cap(m), promo = move_promo(m);
        if (!chk && cap == NO_PIECE && promo == NO_PIECE) continue;
        if (!chk && promo == NO_PIECE) {
            int s = see_eval(b, m);
            if (s < -40) continue;
            fscores[nf] = s * 4 + SEE_VAL[cap] - move_piece(m) * 10;
        } else {
            fscores[nf] = (cap != NO_PIECE ? SEE_VAL[cap] * 2 : 0) + (promo == QUEEN ? 900 : 0);
        }
        fmoves[nf++] = m;
    }

    for (int i = 0; i < nf; i++) {
        int best_j = i;
        for (int j = i + 1; j < nf; j++) if (fscores[j] > fscores[best_j]) best_j = j;
        if (best_j != i) {
            Move tm = fmoves[i]; fmoves[i] = fmoves[best_j]; fmoves[best_j] = tm;
            int ts = fscores[i]; fscores[i] = fscores[best_j]; fscores[best_j] = ts;
        }
        Board nb = *b;
        board_make_move(&nb, fmoves[i]);
        int score = -tactical_qsearch(&nb, ply + 1, max_ply, -beta, -alpha);
        if (score >= beta) return beta;
        if (score > alpha) alpha = score;
    }
    return alpha;
}

static Move find_mate_in_1(const Board *b, const Move *legal, int nlegal) {
    for (int i = 0; i < nlegal; i++) {
        Board nb = *b;
        board_make_move(&nb, legal[i]);
        if (!in_check(&nb, nb.side)) continue;
        Move opp[256];
        if (gen_legal_moves(&nb, opp) == 0) return legal[i];
    }
    return 0;
}

static Move find_mate_in_2(const Board *b, const Move *legal, int nlegal) {
    for (int i = 0; i < nlegal; i++) {
        Board nb = *b;
        board_make_move(&nb, legal[i]);
        if (!in_check(&nb, nb.side)) continue;
        Move opp[256];
        int nopp = gen_legal_moves(&nb, opp);
        if (nopp == 0) return legal[i];
        if (nopp > 8) continue;
        int all_mated = 1;
        for (int j = 0; j < nopp; j++) {
            Board nb2 = nb;
            board_make_move(&nb2, opp[j]);
            Move our2[256];
            int nour2 = gen_legal_moves(&nb2, our2);
            if (!find_mate_in_1(&nb2, our2, nour2)) { all_mated = 0; break; }
        }
        if (all_mated) return legal[i];
    }
    return 0;
}

static inline float cp_to_winprob(float cp) {
    return 1.0f / (1.0f + v_expf(-v_clampf(cp / 310.0f, -12.0f, 12.0f)));
}

static inline float winprob_to_cp(float p) {
    p = v_clampf(p, 0.002f, 0.998f);
    return 310.0f * v_logf(p / (1.0f - p));
}

static uint32_t detect_move_motifs(const Board *b, Move m, const PosTacCache *tc) {
    float mf[MOVE_FEAT_DIM];
    extract_move_features(b, m, tc, mf);
    uint32_t mask = 0;
    if (mf[29] > 0.5f) mask |= MOTIF_CHECK;
    if (mf[23] > 0.5f) mask |= MOTIF_WINNING_TACTIC;
    if (mf[32] > 0.5f) mask |= MOTIF_FORK_THREAT;
    if (mf[33] > 0.5f) mask |= MOTIF_KING_ATTACK;
    if (mf[46] > 0.5f) mask |= MOTIF_QUEEN_TRADE;
    else if (mf[45] > 0.5f) mask |= MOTIF_PIECE_TRADE;
    if (mf[38] > 0.5f) mask |= MOTIF_PASSED_PAWN;
    if (mf[49] > 0.35f || mf[50] > 0.35f) mask |= MOTIF_KING_ACTIVATION;
    if (mf[53] > 0.5f) mask |= MOTIF_OUTPOST;
    if (mf[39] > 0.5f) mask |= MOTIF_OPEN_FILE;
    if (mf[34] > 0.8f) mask |= MOTIF_CENTER_CONTROL;
    if (mf[44] > 0.5f || mf[21] > 0.4f) mask |= MOTIF_HANGING_DEFENSE;
    if (mf[17] > 0.5f || mf[18] > 0.5f) mask |= MOTIF_CASTLING;
    if (mf[35] > 0.5f) mask |= MOTIF_DEVELOPMENT;
    if (mf[20] > 0.5f) mask |= MOTIF_RECAPTURE;
    return mask;
}

static void apply_style_prior(
    const Board *b,
    const Move *legal,
    int nlegal,
    int style,
    float logits[256],
    float probs[256],
    float temp
) {
    if (style == STYLE_BALANCED || nlegal <= 1) return;
    PosTacCache tc;
    build_pos_tac_cache(b, &tc);

    float max_l = -1e30f;
    for (int i = 0; i < nlegal; i++) {
        float mf[MOVE_FEAT_DIM];
        extract_move_features(b, legal[i], &tc, mf);
        float bonus = 0.0f;
        if (style == STYLE_AGGRESSIVE) {
            bonus = 0.30f * mf[29] + 0.35f * mf[33] + 0.25f * mf[31] + 0.20f * mf[36] - 0.10f * mf[17];
        } else if (style == STYLE_SOLID) {
            bonus = 0.35f * mf[17] + 0.20f * mf[18] + 0.25f * mf[28] - 0.30f * mf[27] - 0.25f * mf[25];
        } else if (style == STYLE_TACTICAL) {
            bonus = 0.35f * mf[23] + 0.40f * mf[32] + 0.30f * mf[29] + 0.25f * mf[31];
        } else if (style == STYLE_POSITIONAL) {
            bonus = 0.30f * mf[34] + 0.30f * mf[35] + 0.35f * mf[39] + 0.25f * mf[38] + 0.20f * mf[17];
        }
        logits[i] += bonus;
        if (logits[i] > max_l) max_l = logits[i];
    }
    float inv_t = 1.0f / (temp > 0.05f ? temp : 0.05f);
    float sum = 0.0f;
    for (int i = 0; i < nlegal; i++) { probs[i] = v_expf((logits[i] - max_l) * inv_t); sum += probs[i]; }
    float inv = 1.0f / (sum + 1e-12f);
    for (int i = 0; i < nlegal; i++) probs[i] *= inv;
}

typedef struct {
    int   sims;
    float cpuct;
    float prior_temp;
    float root_temp;
    float tac_blend;
    int   q_depth;
    float blunder_noise;
    float mate1_vision;
    float mate2_vision;
    float avoid_m1;
    int   max_book_ply;
} EloProfile;

// Calibrated continuously from Elo 1000 (Beginner) -> 2500 (IM/GM) -> 3000 (Super-GM)
static EloProfile get_elo_profile(float elo) {
    elo = v_clampf(elo, 1000.0f, 3000.0f);
    float t15 = v_clampf((elo - 1000.0f) / 1500.0f, 0.0f, 1.0f); // 0..1 across 1000..2500
    float t20 = v_clampf((elo - 1000.0f) / 2000.0f, 0.0f, 1.0f); // 0..1 across 1000..3000
    float tgm = v_clampf((elo - 2500.0f) / 500.0f, 0.0f, 1.0f);  // 0..1 across 2500..3000

    EloProfile p;
    // 14 at 1000 -> 78 at 1500 -> 430 at 2000 -> 2000 at 2500 -> 3400 at 2750 -> 5000 at 3000
    float sim_f = (elo <= 2500.0f)
        ? (14.0f * v_expf(t15 * 4.96f))
        : (2000.0f * v_expf(tgm * 0.916f));
    p.sims = (int)(sim_f + 0.5f);
    if (p.sims < 12) p.sims = 12;
    if (p.sims > 6500) p.sims = 6500;

    p.cpuct = 1.25f + 0.65f * t20;
    p.prior_temp = 1.14f - 0.34f * t20;
    p.root_temp  = 0.72f * v_expf(-3.35f * t20); // 0.72 at 1000 -> 0.058 at 2500 -> 0.025 at 3000
    p.tac_blend  = 0.10f + 0.48f * (t20 * t20 * (3.0f - 2.0f * t20));
    p.q_depth    = (elo < 1250.0f) ? 1 : (elo < 1600.0f ? 2 : (elo < 2050.0f ? 3 : (elo < 2600.0f ? 4 : 5)));
    p.blunder_noise = 0.09f * (1.0f - t15) * (1.0f - t15);
    p.mate1_vision = v_clampf(0.75f + 0.45f * t15, 0.0f, 1.0f);
    p.mate2_vision = v_clampf((t15 - 0.15f) * 1.25f, 0.0f, 1.0f);
    p.avoid_m1     = v_clampf(0.60f + 0.70f * t15, 0.0f, 1.0f);
    p.max_book_ply = 6 + (int)(t20 * 14.0f + 0.5f); // 6 plies at 1000 -> 20 plies at 3000 GM
    return p;
}

// Compute Position Complexity Score (0.0..1.0) & Tier for Depth-Adaptive Analysis
static void evaluate_position_complexity(
    const Board *b,
    const NetEval *root_ev,
    int nlegal,
    float *out_score,
    int *out_tier,
    float *out_mult
) {
    PosTacCache tc;
    build_pos_tac_cache(b, &tc);

    // 1. Find top-1 and top-2 prior probabilities
    float p1 = 0.0f, p2 = 0.0f;
    for (int i = 0; i < nlegal; i++) {
        float pr = root_ev->probs[i];
        if (pr > p1) { p2 = p1; p1 = pr; }
        else if (pr > p2) { p2 = pr; }
    }
    float gap = p1 - p2; // small gap = hard decision between multiple strong candidates

    // 2. Normalized policy entropy (0..1)
    float max_ent = (nlegal > 1) ? v_logf((float)nlegal) : 1.0f;
    float ent_norm = v_clampf(root_ev->entropy / (max_ent > 0.5f ? max_ent : 1.0f), 0.0f, 1.0f);

    // 3. Tactical tension (check, hanging pieces, king ring pressure, NN vs material discrepancy)
    float tension = 0.0f;
    if (in_check(b, b->side)) tension += 0.25f;
    int n_hang = popcount64(tc.our_hanging) + popcount64(tc.enemy_hanging);
    tension += v_clampf((float)n_hang * 0.16f, 0.0f, 0.35f);
    int k_atk = popcount64(KING_ATK[tc.us_ksq] & tc.enemy_atk) + popcount64(KING_ATK[tc.enemy_ksq] & tc.our_atk);
    tension += v_clampf((float)k_atk * 0.04f, 0.0f, 0.25f);
    float mat_wp = cp_to_winprob((float)tc.material_cp);
    float disc = v_absf(root_ev->value - mat_wp);
    tension += v_clampf(disc * 0.8f, 0.0f, 0.30f);

    // 4. Combine into complexity score
    float closeness = v_clampf(1.0f - gap * 2.2f, 0.0f, 1.0f);
    float score = 0.38f * ent_norm + 0.34f * closeness + 0.28f * v_clampf(tension, 0.0f, 1.0f);
    if (p1 > 0.82f && tension < 0.20f) score *= 0.45f; // obvious recapture / forced idea
    score = v_clampf(score, 0.0f, 1.0f);

    int tier;
    float mult;
    if (score < 0.25f)      { tier = COMP_TRIVIAL;  mult = 0.35f; }
    else if (score < 0.52f) { tier = COMP_ROUTINE;  mult = 1.00f; }
    else if (score < 0.72f) { tier = COMP_COMPLEX;  mult = 1.45f; }
    else                    { tier = COMP_CRITICAL; mult = 1.95f; }

    *out_score = score;
    *out_tier  = tier;
    *out_mult  = mult;
}

static int estimate_human_think_ms(
    const ViatoEngineState *st,
    const Board *b,
    float elo,
    float entropy,
    int from_book,
    int nlegal,
    int time_left_ms,
    int inc_ms,
    int time_pressure,
    ViatoEngineState *rng_st
) {
    if (time_pressure == TP_PANIC) {
        int ms = 180 + (int)(v_rand01(rng_st) * 620.0f);
        if (time_left_ms > 0 && ms > time_left_ms / 4) ms = time_left_ms / 4;
        return ms < 120 ? 120 : ms;
    }
    if (nlegal <= 1) return 320 + (int)(v_rand01(rng_st) * 420.0f);
    if (from_book) {
        float base = 420.0f + (float)b->fullmove * 105.0f;
        int ms = (int)(base * (0.65f + v_rand01(rng_st) * 0.80f));
        if (time_left_ms > 0 && ms > time_left_ms / 15) ms = time_left_ms / 15;
        return ms < 220 ? 220 : ms;
    }

    float rbf[ELO_RBF_DIM];
    compute_elo_rbf(elo, rbf);
    int ply = (b->fullmove - 1) * 2 + b->side;
    int phase = (ply < 16) ? 0 : (ply < 56 ? 1 : 2);

    float mean_s = 5.5f;
    if (st->book_loaded && st->book.hdr) {
        mean_s = 0.0f;
        for (int k = 0; k < ELO_RBF_DIM; k++) mean_s += rbf[k] * st->book.hdr->clk_mean[k][phase];
    }

    float complexity = v_clampf(0.35f + 0.50f * entropy, 0.25f, 2.2f);
    float raw_s = mean_s * complexity * v_expf(0.32f * v_randn(rng_st));
    raw_s = v_clampf(raw_s, 0.45f, 35.0f);

    int ms = (int)(raw_s * 1000.0f);
    if (time_pressure == TP_STRESS) ms = (ms * 45) / 100;
    if (time_left_ms > 0) {
        int budget = time_left_ms / 22 + (inc_ms * 7) / 10;
        if (time_left_ms < 15000) budget = time_left_ms / 14 + (inc_ms / 2);
        if (ms > budget * 2) ms = (ms + budget * 3) / 4;
        if (ms > time_left_ms / 3) ms = time_left_ms / 3;
    }
    return ms < 220 ? 220 : ms;
}

static inline void state_eval_net(
    ViatoEngineState *st,
    const Board *b,
    const uint8_t *prev_piece,
    int has_prev,
    const Move *legal,
    int nlegal,
    float elo,
    int tc_class,
    int platform,
    int time_left_ms,
    float temperature,
    NetEval *out
) {
    if (st->v3_loaded) {
        v3_net_evaluate(&st->net_v3, &st->v3_scratch, b, prev_piece, has_prev,
                        legal, nlegal, elo, tc_class, platform, time_left_ms, temperature, out);
    } else {
        net_evaluate_ex(&st->net, b, legal, nlegal, elo, tc_class, time_left_ms, temperature, out);
    }
}

static int expand_node(
    ViatoEngineState *st,
    int node_idx,
    const Board *b,
    const uint8_t *prev_piece,
    int has_prev,
    const EloProfile *prof,
    float elo,
    int tc_class,
    int platform,
    int time_left_ms,
    int style,
    int is_root,
    const NetEval *pre_ev,
    float *out_entropy
) {
    MctsNode *node = &st->nodes[node_idx];
    Move legal[256];
    int nlegal = gen_legal_moves(b, legal);

    if (nlegal == 0) {
        node->expanded = 1;
        node->num_edges = 0;
        if (in_check(b, b->side)) { node->terminal = 1; node->value_eval = 0.0f; }
        else                      { node->terminal = 2; node->value_eval = 0.5f; }
        if (out_entropy) *out_entropy = 0.0f;
        return 0;
    }
    if (b->halfmove >= 100 || is_insufficient_material(b)) {
        node->expanded = 1; node->num_edges = 0; node->terminal = 2; node->value_eval = 0.5f;
        if (out_entropy) *out_entropy = 0.0f;
        return 0;
    }

    float val = 0.5f;
    float wdl[3] = {0.33f, 0.34f, 0.33f};
    float ent = 1.0f;
    float priors[256];
    int elo_bin = (int)((v_clampf(elo, 1000.0f, 3000.0f) - 1000.0f) / 100.0f);
    int tp_cls = classify_time_pressure(time_left_ms);
    uint64_t tt_key = tt_make_key(b->hash, elo_bin, tc_class, tp_cls);
    if (st->v3_loaded) tt_key ^= ((uint64_t)(platform & 3) * 0xBF58476D1CE4E5B9ULL);

    int has_q = 0, qcp = 0;
    int hit = 0;
    if (!is_root && !pre_ev) {
        hit = tt_probe(&st->tt, tt_key, legal, nlegal, &val, wdl, &ent, &has_q, &qcp, priors);
    }

    if (!hit) {
        NetEval ev;
        if (pre_ev) {
            ev = *pre_ev;
            float max_l = ev.logits[0];
            for (int i = 1; i < nlegal; i++) if (ev.logits[i] > max_l) max_l = ev.logits[i];
            float inv_t = (prof->prior_temp > 0.05f) ? (1.0f / prof->prior_temp) : 20.0f;
            float psum = 0.0f;
            for (int i = 0; i < nlegal; i++) {
                ev.probs[i] = v_expf((ev.logits[i] - max_l) * inv_t);
                psum += ev.probs[i];
            }
            float pinv = 1.0f / (psum + 1e-12f);
            float e_acc = 0.0f;
            for (int i = 0; i < nlegal; i++) {
                float p = ev.probs[i] * pinv;
                ev.probs[i] = p;
                if (p > 1e-7f) e_acc -= p * v_logf(p);
            }
            ev.entropy = e_acc;
        } else {
            st->tt.nn_evals++;
            state_eval_net(st, b, prev_piece, has_prev, legal, nlegal, elo, tc_class, platform, time_left_ms, prof->prior_temp, &ev);
        }
        if (is_root && style != STYLE_BALANCED) {
            apply_style_prior(b, legal, nlegal, style, ev.logits, ev.probs, prof->prior_temp);
        }
        val = ev.value;
        wdl[0] = ev.wdl[0]; wdl[1] = ev.wdl[1]; wdl[2] = ev.wdl[2];
        ent = ev.entropy;
        for (int i = 0; i < nlegal; i++) priors[i] = ev.probs[i];

        if (prof->q_depth > 0 && prof->tac_blend > 0.01f) {
            qcp = tactical_qsearch(b, 0, prof->q_depth, -25000, 25000);
            has_q = 1;
        }
        if (!is_root) {
            tt_store(&st->tt, tt_key, legal, priors, nlegal, val, wdl, ent, has_q, qcp);
        }
    }

    if (out_entropy) *out_entropy = ent;

    if (has_q && prof->tac_blend > 0.01f) {
        if (qcp > 15000) val = 0.995f;
        else if (qcp < -15000) val = 0.005f;
        else val = (1.0f - prof->tac_blend) * val + prof->tac_blend * cp_to_winprob((float)qcp);
    }
    if (prof->blunder_noise > 0.001f && !is_root) {
        val = v_clampf(val + v_randn(st) * prof->blunder_noise, 0.01f, 0.99f);
    }

    node->value_eval = val;
    node->expanded = 1;

    if (st->edge_count + nlegal > MAX_MCTS_EDGES) { node->num_edges = 0; return 0; }
    node->edge_start = st->edge_count;
    node->num_edges = (uint16_t)nlegal;
    for (int i = 0; i < nlegal; i++) {
        MctsEdge *e = &st->edges[st->edge_count++];
        e->move = legal[i];
        e->prior = priors[i];
        e->w_sum = 0.0f;
        e->visits = 0;
        e->child = -1;
    }
    return nlegal;
}

static void extract_edge_pv(const ViatoEngineState *st, const MctsEdge *root_edge, Move out_pv[MAX_PV_LEN], int *out_len) {
    out_pv[0] = root_edge->move;
    int len = 1;
    int cur_c = root_edge->child;
    while (cur_c >= 0 && len < MAX_PV_LEN) {
        const MctsNode *cn = &st->nodes[cur_c];
        if (!cn->expanded || cn->num_edges == 0) break;
        int best_ci = -1; uint32_t bv = 0;
        for (int i = 0; i < cn->num_edges; i++) {
            const MctsEdge *edge = &st->edges[cn->edge_start + i];
            if (edge->visits > bv) { bv = edge->visits; best_ci = cn->edge_start + i; }
        }
        if (best_ci < 0 || bv == 0) break;
        out_pv[len++] = st->edges[best_ci].move;
        cur_c = st->edges[best_ci].child;
    }
    *out_len = len;
}

static void viato_search(
    ViatoEngineState *st,
    const Board *root_board,
    const SearchConfig *cfg,
    SearchResult *res
) {
    uint8_t *rp = (uint8_t *)res;
    for (size_t i = 0; i < sizeof(SearchResult); i++) rp[i] = 0;

    if (cfg->seed != 0) st->rng = cfg->seed;
    tt_new_search(&st->tt);

    int platform = (cfg->platform >= 0 && cfg->platform <= 2) ? cfg->platform : PLAT_LICHESS;
    float requested_elo = v_clampf(cfg->elo > 0.0f ? cfg->elo : 1600.0f, 1000.0f, 3000.0f);
    float elo = platform_to_internal_elo(requested_elo, platform);
    int tc_class = (cfg->tc_class >= 0 && cfg->tc_class <= 2) ? cfg->tc_class : TC_BLITZ;
    int multi_pv = (cfg->multi_pv >= 1 && cfg->multi_pv <= MAX_MULTI_PV) ? cfg->multi_pv : 3;

    res->platform = platform;
    res->internal_elo = elo;

    EloProfile prof = get_elo_profile(elo);

    Move legal[256];
    int nlegal = gen_legal_moves(root_board, legal);
    if (nlegal <= 0) return;

    // Pre-evaluate root position for In-Game Mood Shift & Depth-Adaptive Complexity
    float net_elo = st->v3_loaded ? requested_elo : elo;
    NetEval root_ev;
    st->tt.nn_evals++;
    state_eval_net(st, root_board, st->prev_piece, st->has_prev_piece, legal, nlegal, net_elo, tc_class, platform, cfg->time_left_ms, 1.0f, &root_ev);
    float pre_eval_cp = winprob_to_cp(root_ev.value);
    if (cfg->enable_mood) {
        mood_update_from_eval(&st->mood, root_board->side, pre_eval_cp);
    }
    MoodMod mmod = mood_compute_modifiers(&st->mood, cfg->enable_mood, cfg->time_left_ms, elo);

    res->session_mood  = st->mood.session_mood;
    res->current_mood  = mmod.mood_value;
    res->mood_shift    = mmod.mood_shift;
    res->mood_state    = mmod.mood_state;
    res->time_pressure = mmod.time_pressure;

    // Evaluate Depth-Adaptive Position Complexity
    float comp_score = 0.45f, comp_mult = 1.0f;
    int comp_tier = COMP_ROUTINE;
    evaluate_position_complexity(root_board, &root_ev, nlegal, &comp_score, &comp_tier, &comp_mult);
    res->complexity_score = comp_score;
    res->complexity_tier  = comp_tier;
    res->budget_mult      = cfg->enable_adaptive ? comp_mult : 1.0f;

    // ViatoNet V3 Transformer is far sharper per eval than V2 (~40-65 ms/eval in WASM SIMD128),
    // so scale its default simulation budget smoothly from 1 (1000 Elo) to 32 (3000 Elo).
    if (st->v3_loaded) {
        float t20 = v_clampf((elo - 1000.0f) / 2000.0f, 0.0f, 1.0f);
        prof.sims = 1 + (int)(31.0f * t20 * t20 + 0.5f);
    }

    int base_sims = (cfg->max_nodes > 0) ? cfg->max_nodes : prof.sims;
    res->base_nodes = base_sims;

    // Combine Elo budget + Depth-Adaptive multiplier + Mood & Time Pressure modifiers
    if (cfg->max_nodes > 0) {
        prof.sims = cfg->max_nodes;
    } else {
        float adapt = (cfg->enable_adaptive && mmod.time_pressure != TP_PANIC) ? comp_mult : 1.0f;
        prof.sims = (int)((float)base_sims * adapt * mmod.sim_multiplier + 0.5f);
        if (mmod.panic_cap_nodes > 0) {
            int pcap = st->v3_loaded ? 2 : mmod.panic_cap_nodes;
            if (prof.sims > pcap) prof.sims = pcap;
        }
        int max_auto = st->v3_loaded ? V3_MAX_AUTO_SIMS : (MAX_MCTS_NODES - 8);
        if (prof.sims > max_auto) prof.sims = max_auto;
    }
    int min_sims = st->v3_loaded ? 1 : 8;
    if (prof.sims < min_sims) prof.sims = min_sims;
    if (prof.sims > MAX_MCTS_NODES - 8) prof.sims = MAX_MCTS_NODES - 8;

    prof.blunder_noise += mmod.noise_add;
    if (mmod.time_pressure == TP_PANIC && prof.q_depth > 1) prof.q_depth = 1;
    if (mmod.mood_state == MOOD_TILTED) {
        prof.mate2_vision *= 0.65f;
        prof.avoid_m1 *= 0.85f;
    }

    PosTacCache root_tc;
    build_pos_tac_cache(root_board, &root_tc);

    // Trivial forced move
    if (nlegal == 1) {
        res->best_move = legal[0];
        res->win_prob = root_ev.wdl[0]; res->draw_prob = root_ev.wdl[1]; res->loss_prob = root_ev.wdl[2];
        res->eval_cp = pre_eval_cp;
        res->nodes = 1; res->max_depth = 1;
        res->complexity_tier = COMP_TRIVIAL; res->complexity_score = 0.0f; res->budget_mult = 0.1f;
        res->pv_len = 1; res->pv[0] = legal[0];
        res->num_candidates = 1;
        res->cand_moves[0] = legal[0]; res->cand_probs[0] = 1.0f; res->cand_priors[0] = 1.0f;
        res->cand_q[0] = root_ev.value; res->cand_visits[0] = 1;
        res->cand_rank_before[0] = 1; res->cand_rank_after[0] = 1;
        res->num_insights = 1;
        res->insights[0].move = legal[0]; res->insights[0].eval_cp = pre_eval_cp;
        res->insights[0].win_prob = root_ev.wdl[0]; res->insights[0].draw_prob = root_ev.wdl[1]; res->insights[0].loss_prob = root_ev.wdl[2];
        res->insights[0].q = root_ev.value; res->insights[0].human_prob = 1.0f; res->insights[0].prior = 1.0f;
        res->insights[0].visits = 1; res->insights[0].pv_len = 1; res->insights[0].pv[0] = legal[0];
        res->insights[0].motif_mask = detect_move_motifs(root_board, legal[0], &root_tc);
        res->tt_probes = st->tt.probes; res->tt_hits = st->tt.hits; res->nn_evals = st->tt.nn_evals;
        res->think_time_ms = estimate_human_think_ms(st, root_board, elo, 0.0f, 0, 1, cfg->time_left_ms, cfg->inc_ms, mmod.time_pressure, st);
        return;
    }

    // 1. Elo-Conditioned Human Opening Book Probe
    int root_ply = (root_board->fullmove - 1) * 2 + root_board->side;
    if (cfg->use_book && st->book_loaded && root_ply < prof.max_book_ply) {
        Move bmoves[BOOK_MAX_MOVES];
        float bprobs[BOOK_MAX_MOVES];
        float bwr = 0.5f;
        int nb = book_probe(&st->book, root_board, legal, nlegal, elo, bmoves, bprobs, &bwr);
        if (nb > 0) {
            float r = v_rand01(st), acc = 0.0f;
            int pick = 0;
            for (int i = 0; i < nb; i++) { acc += bprobs[i]; if (r <= acc) { pick = i; break; } }
            res->best_move = bmoves[pick];
            res->from_book = 1;
            res->nodes = 1; res->max_depth = 1;
            res->pv_len = 1; res->pv[0] = bmoves[pick];
            res->eval_cp = winprob_to_cp(bwr);
            res->win_prob = bwr * 0.72f; res->draw_prob = 0.28f; res->loss_prob = 1.0f - res->win_prob - res->draw_prob;
            res->num_candidates = nb > 8 ? 8 : nb;
            float bent = 0.0f;
            for (int i = 0; i < res->num_candidates; i++) {
                res->cand_moves[i] = bmoves[i]; res->cand_probs[i] = bprobs[i]; res->cand_priors[i] = bprobs[i];
                res->cand_q[i] = bwr; res->cand_visits[i] = (uint32_t)(bprobs[i] * 100.0f);
                res->cand_rank_before[i] = i + 1; res->cand_rank_after[i] = i + 1;
                if (bprobs[i] > 1e-6f) bent -= bprobs[i] * v_logf(bprobs[i]);
            }
            res->num_insights = nb < multi_pv ? nb : multi_pv;
            for (int i = 0; i < res->num_insights; i++) {
                InsightLine *il = &res->insights[i];
                il->move = bmoves[i]; il->eval_cp = res->eval_cp;
                il->win_prob = res->win_prob; il->draw_prob = res->draw_prob; il->loss_prob = res->loss_prob;
                il->q = bwr; il->human_prob = bprobs[i]; il->prior = bprobs[i];
                il->visits = (uint32_t)(bprobs[i] * 100.0f);
                il->pv_len = 1; il->pv[0] = bmoves[i];
                il->motif_mask = detect_move_motifs(root_board, bmoves[i], &root_tc);
            }
            res->entropy = bent;
            res->tt_probes = st->tt.probes; res->tt_hits = st->tt.hits; res->nn_evals = st->tt.nn_evals;
            res->think_time_ms = estimate_human_think_ms(st, root_board, elo, bent, 1, nlegal, cfg->time_left_ms, cfg->inc_ms, mmod.time_pressure, st);
            return;
        }
    }

    // 2. Elo- & Mood-Gated Mate-in-1 / Mate-in-2 Tactical Vision
    Move m1 = find_mate_in_1(root_board, legal, nlegal);
    if (m1 && v_rand01(st) < prof.mate1_vision) {
        res->best_move = m1;
        res->win_prob = 0.999f; res->draw_prob = 0.001f; res->loss_prob = 0.0f;
        res->eval_cp = 10000.0f; res->nodes = 1; res->max_depth = 1;
        res->pv_len = 1; res->pv[0] = m1;
        res->num_candidates = 1; res->cand_moves[0] = m1; res->cand_probs[0] = 1.0f;
        res->cand_priors[0] = 1.0f; res->cand_q[0] = 1.0f; res->cand_visits[0] = 1;
        res->cand_rank_before[0] = 1; res->cand_rank_after[0] = 1;
        res->num_insights = 1;
        res->insights[0].move = m1; res->insights[0].eval_cp = 10000.0f;
        res->insights[0].win_prob = 0.999f; res->insights[0].draw_prob = 0.001f; res->insights[0].loss_prob = 0.0f;
        res->insights[0].q = 1.0f; res->insights[0].human_prob = 1.0f; res->insights[0].prior = 1.0f;
        res->insights[0].visits = 1; res->insights[0].pv_len = 1; res->insights[0].pv[0] = m1;
        res->insights[0].motif_mask = MOTIF_CHECK | MOTIF_WINNING_TACTIC;
        res->tt_probes = st->tt.probes; res->tt_hits = st->tt.hits; res->nn_evals = st->tt.nn_evals;
        res->think_time_ms = (mmod.time_pressure == TP_PANIC) ? 280 : (600 + (int)(v_rand01(st) * 900.0f));
        return;
    }
    if (elo >= 1450.0f && mmod.time_pressure != TP_PANIC && prof.mate2_vision > 0.0f) {
        Move m2 = find_mate_in_2(root_board, legal, nlegal);
        if (m2 && v_rand01(st) < prof.mate2_vision) {
            res->best_move = m2;
            res->win_prob = 0.998f; res->draw_prob = 0.002f; res->loss_prob = 0.0f;
            res->eval_cp = 9500.0f; res->nodes = 4; res->max_depth = 3;
            res->pv_len = 1; res->pv[0] = m2;
            res->num_candidates = 1; res->cand_moves[0] = m2; res->cand_probs[0] = 1.0f;
            res->cand_priors[0] = 1.0f; res->cand_q[0] = 0.998f; res->cand_visits[0] = 4;
            res->cand_rank_before[0] = 1; res->cand_rank_after[0] = 1;
            res->num_insights = 1;
            res->insights[0].move = m2; res->insights[0].eval_cp = 9500.0f;
            res->insights[0].win_prob = 0.998f; res->insights[0].draw_prob = 0.002f; res->insights[0].loss_prob = 0.0f;
            res->insights[0].q = 0.998f; res->insights[0].human_prob = 1.0f; res->insights[0].prior = 1.0f;
            res->insights[0].visits = 4; res->insights[0].pv_len = 1; res->insights[0].pv[0] = m2;
            res->insights[0].motif_mask = MOTIF_CHECK | MOTIF_WINNING_TACTIC;
            res->tt_probes = st->tt.probes; res->tt_hits = st->tt.hits; res->nn_evals = st->tt.nn_evals;
            res->think_time_ms = 1100 + (int)(v_rand01(st) * 1600.0f);
            return;
        }
    }

    // 3. Policy-Guided Cognitive PUCT / MCTS Search with TT Cache & Mid-Search Depth-Adaptive Extension
    st->node_count = 1;
    st->edge_count = 0;
    st->nodes[0].expanded = 0; st->nodes[0].terminal = 0; st->nodes[0].visits = 0;
    st->nodes[0].num_edges = 0; st->nodes[0].edge_start = 0;

    float root_entropy = 1.0f;
    int root_n = expand_node(st, 0, root_board, st->prev_piece, st->has_prev_piece, &prof, net_elo, tc_class, platform, cfg->time_left_ms, cfg->style, 1, &root_ev, &root_entropy);
    if (root_n <= 0) { res->best_move = legal[0]; return; }

    int max_depth_seen = 1;
    int sims = prof.sims;
    int checkpoint_sim = (sims * 6) / 10;
    int checked_ext = 0;
    int path_nodes[64], path_edges[64];
    uint64_t path_hashes[64];

    for (int sim = 0; sim < sims; sim++) {
        // Mid-search Depth-Adaptive Critical Moment Extension
        int min_ext_sim = st->v3_loaded ? 8 : 40;
        if (cfg->enable_adaptive && cfg->max_nodes == 0 && mmod.time_pressure != TP_PANIC &&
            !checked_ext && sim == checkpoint_sim && sim >= min_ext_sim) {
            checked_ext = 1;
            const MctsNode *rn = &st->nodes[0];
            uint32_t v1 = 0, v2 = 0;
            float q1 = 0.5f, q2 = 0.5f;
            for (int i = 0; i < rn->num_edges; i++) {
                const MctsEdge *e = &st->edges[rn->edge_start + i];
                if (e->visits > v1) {
                    v2 = v1; q2 = q1;
                    v1 = e->visits; q1 = e->w_sum / (float)e->visits;
                } else if (e->visits > v2) {
                    v2 = e->visits; q2 = e->w_sum / (float)e->visits;
                }
            }
            int tight_race = (v2 * 100 >= v1 * 55) && (v_absf(q1 - q2) < 0.045f);
            int eval_swing = v_absf(q1 - root_ev.value) > 0.11f;
            if (tight_race || eval_swing) {
                int extra = sims / 2;
                int new_sims = sims + extra;
                int max_ext = st->v3_loaded ? V3_MAX_AUTO_SIMS : (MAX_MCTS_NODES - 8);
                if (new_sims > max_ext) new_sims = max_ext;
                if (new_sims > sims) {
                    sims = new_sims;
                    res->adaptive_extended = 1;
                    res->complexity_tier = COMP_CRITICAL;
                    res->budget_mult = (float)sims / (float)(base_sims > 0 ? base_sims : 1);
                }
            }
        }

        Board b = *root_board;
        int cur = 0, depth = 0;

        while (depth < 60) {
            MctsNode *nd = &st->nodes[cur];
            if (nd->terminal || !nd->expanded || nd->num_edges == 0) break;

            float sqrt_n = v_sqrtf((float)nd->visits + 1.0f);
            float fpu = (cur == 0) ? (nd->value_eval - 0.12f) : (nd->value_eval - 0.22f);
            if (fpu < 0.05f) fpu = 0.05f;

            int best_e = -1;
            float best_score = -1e30f;
            for (int i = 0; i < nd->num_edges; i++) {
                int eidx = nd->edge_start + i;
                const MctsEdge *e = &st->edges[eidx];
                float q = (e->visits > 0) ? (e->w_sum / (float)e->visits) : fpu;
                float u = prof.cpuct * e->prior * sqrt_n / (1.0f + (float)e->visits);
                float sc = q + u;
                if (sc > best_score) { best_score = sc; best_e = eidx; }
            }
            if (best_e < 0) break;

            path_nodes[depth] = cur;
            path_edges[depth] = best_e;
            path_hashes[depth] = b.hash;

            uint8_t parent_piece[64];
            for (int sq = 0; sq < 64; sq++) parent_piece[sq] = b.piece[sq];
            board_make_move(&b, st->edges[best_e].move);
            depth++;
            if (depth > max_depth_seen) max_depth_seen = depth;

            if (is_repetition(st, b.hash, path_hashes, depth)) {
                float v = 0.5f;
                for (int d = depth - 1; d >= 0; d--) {
                    v = 1.0f - v;
                    st->edges[path_edges[d]].visits++;
                    st->edges[path_edges[d]].w_sum += v;
                    st->nodes[path_nodes[d]].visits++;
                }
                cur = -1;
                break;
            }

            if (st->edges[best_e].child < 0) {
                if (st->node_count >= MAX_MCTS_NODES) {
                    Move lm[256];
                    int nl = gen_legal_moves(&b, lm);
                    float v = 0.5f;
                    if (nl == 0) v = in_check(&b, b.side) ? 0.0f : 0.5f;
                    else {
                        NetEval lev;
                        st->tt.nn_evals++;
                        state_eval_net(st, &b, parent_piece, 1, lm, 0, net_elo, tc_class, platform, cfg->time_left_ms, 1.0f, &lev);
                        v = lev.value;
                    }
                    for (int d = depth - 1; d >= 0; d--) {
                        v = 1.0f - v;
                        st->edges[path_edges[d]].visits++;
                        st->edges[path_edges[d]].w_sum += v;
                        st->nodes[path_nodes[d]].visits++;
                    }
                    cur = -1;
                    break;
                }
                int child = st->node_count++;
                st->nodes[child].expanded = 0; st->nodes[child].terminal = 0;
                st->nodes[child].visits = 0; st->nodes[child].num_edges = 0; st->nodes[child].edge_start = 0;
                st->edges[best_e].child = child;
                cur = child;
                expand_node(st, cur, &b, parent_piece, 1, &prof, net_elo, tc_class, platform, cfg->time_left_ms, STYLE_BALANCED, 0, NULL, NULL);
                break;
            } else {
                cur = st->edges[best_e].child;
            }
        }

        if (cur >= 0) {
            float v = st->nodes[cur].value_eval;
            st->nodes[cur].visits++;
            for (int d = depth - 1; d >= 0; d--) {
                v = 1.0f - v;
                st->edges[path_edges[d]].visits++;
                st->edges[path_edges[d]].w_sum += v;
                st->nodes[path_nodes[d]].visits++;
            }
        }
    }

    // 4. Root Candidate Scoring + Context-Aware Strategy Layer + Mood/Panic Selection
    MctsNode *root = &st->nodes[0];
    int ne = root->num_edges;
    Move  root_moves[256];
    float scores[256];
    float qvals[256];
    uint8_t allows_m1[256] = {0};

    float best_q = -1.0f;
    uint32_t max_v = 1;
    int best_idx = 0;

    for (int i = 0; i < ne; i++) {
        const MctsEdge *e = &st->edges[root->edge_start + i];
        root_moves[i] = e->move;
        float q = (e->visits > 0) ? (e->w_sum / (float)e->visits) : (root->value_eval - 0.15f);
        qvals[i] = q;
        if (e->visits > max_v) max_v = e->visits;
        if (e->visits > 0 || e->prior > 0.04f) {
            Board nb = *root_board;
            board_make_move(&nb, e->move);
            Move opp[256];
            int nopp = gen_legal_moves(&nb, opp);
            if (nopp > 0 && find_mate_in_1(&nb, opp, nopp) != 0) {
                allows_m1[i] = 1;
                if (elo >= 1400.0f) qvals[i] *= 0.15f;
            }
        }
        if (e->visits > 0 && qvals[i] > best_q) { best_q = qvals[i]; best_idx = i; }
    }

    float t_elo = v_clampf((elo - 1000.0f) / 2000.0f, 0.0f, 1.0f);
    int safe_exists = 0;
    for (int i = 0; i < ne; i++) if (!allows_m1[i]) { safe_exists = 1; break; }
    int filter_m1 = safe_exists && (v_rand01(st) < prof.avoid_m1);

    for (int i = 0; i < ne; i++) {
        const MctsEdge *e = &st->edges[root->edge_start + i];
        float v_frac = (float)e->visits / (float)max_v;
        float prior_log = v_logf(e->prior + 1e-5f);
        float q_weight  = 2.2f + 11.5f * t_elo;
        float v_weight  = 0.5f + 2.8f * t_elo;
        float p_weight  = 0.85f * (1.0f - 0.78f * t_elo);

        if (mmod.time_pressure == TP_PANIC) {
            q_weight *= 0.55f;
            p_weight = 1.15f;
        }

        float sc = q_weight * qvals[i] + v_weight * v_frac + p_weight * prior_log;
        if (e->visits == 0 && elo >= 1500.0f && mmod.time_pressure != TP_PANIC) sc -= 3.0f + 4.5f * t_elo;
        if (elo >= 1900.0f && (best_q - qvals[i]) > (0.14f - 0.08f * t_elo)) {
            sc -= 6.5f * (best_q - qvals[i]);
        }
        if (filter_m1 && allows_m1[i]) sc -= 25.0f;
        scores[i] = sc;
    }

    // 4b. Apply Context-Aware Strategy Layer
    StrategyReport srep;
    float search_eval_cp = winprob_to_cp(best_q > 0.0f ? best_q : root->value_eval);
    if (cfg->enable_strategy && mmod.time_pressure != TP_PANIC) {
        apply_strategy_layer(root_board, root_moves, qvals, ne, search_eval_cp, elo, scores, &srep);
    } else {
        srep.mode = STRAT_NEUTRAL;
        srep.phase = root_tc.phase;
        srep.material_cp = (float)root_tc.material_cp;
        srep.promoted_idx = -1;
        srep.demoted_idx = -1;
        for (int i = 0; i < ne; i++) {
            srep.delta[i] = 0.0f;
            int r = 1;
            for (int j = 0; j < ne; j++) if (scores[j] > scores[i]) r++;
            srep.rank_before[i] = r;
            srep.rank_after[i] = r;
        }
    }

    res->strat_mode = srep.mode;
    res->strat_phase = srep.phase;
    res->strat_material_cp = (int)srep.material_cp;
    res->strat_promoted = (srep.promoted_idx >= 0) ? root_moves[srep.promoted_idx] : 0;
    res->strat_demoted  = (srep.demoted_idx >= 0) ? root_moves[srep.demoted_idx] : 0;

    // 4c. Apply Mood & Time Pressure temperature multiplier
    float rtemp = (cfg->temp_override > 0.0f) ? cfg->temp_override : (prof.root_temp * mmod.temp_multiplier);
    if (rtemp < 0.02f) rtemp = 0.02f;

    float max_sc = -1e30f;
    for (int i = 0; i < ne; i++) if (scores[i] > max_sc) max_sc = scores[i];

    float final_probs[256], psum = 0.0f;
    float inv_rt = 1.0f / rtemp;
    for (int i = 0; i < ne; i++) {
        final_probs[i] = v_expf((scores[i] - max_sc) * inv_rt);
        psum += final_probs[i];
    }
    float pinv = 1.0f / (psum + 1e-12f);
    for (int i = 0; i < ne; i++) final_probs[i] *= pinv;

    float u = v_rand01(st), acc = 0.0f;
    int chosen = best_idx;
    for (int i = 0; i < ne; i++) { acc += final_probs[i]; if (u <= acc) { chosen = i; break; } }

    MctsEdge *ce = &st->edges[root->edge_start + chosen];
    res->best_move = ce->move;
    res->nodes = sims;
    res->max_depth = max_depth_seen;
    res->entropy = root_entropy;
    res->tt_probes = st->tt.probes;
    res->tt_hits   = st->tt.hits;
    res->nn_evals  = st->tt.nn_evals;

    float final_q = qvals[chosen];
    res->eval_cp = winprob_to_cp(final_q);
    if (cfg->enable_mood) {
        st->mood.last_eval_cp[root_board->side] = res->eval_cp;
    }

    float draw_p = root_ev.wdl[1] * (1.0f - v_absf(2.0f * final_q - 1.0f) * 0.65f);
    draw_p = v_clampf(draw_p, 0.02f, 0.65f);
    float win_p  = v_clampf(final_q - 0.5f * draw_p, 0.0f, 1.0f - draw_p);
    float loss_p = v_clampf(1.0f - win_p - draw_p, 0.0f, 1.0f);
    res->win_prob = win_p; res->draw_prob = draw_p; res->loss_prob = loss_p;

    extract_edge_pv(st, ce, res->pv, &res->pv_len);

    // Top-8 candidates sorted by final_probs descending
    int order[256];
    for (int i = 0; i < ne; i++) order[i] = i;
    int top_k = ne < 8 ? ne : 8;
    for (int i = 0; i < top_k; i++) {
        int bj = i;
        for (int j = i + 1; j < ne; j++) if (final_probs[order[j]] > final_probs[order[bj]]) bj = j;
        int tmp = order[i]; order[i] = order[bj]; order[bj] = tmp;
        int oi = order[i];
        const MctsEdge *e = &st->edges[root->edge_start + oi];
        res->cand_moves[i]       = e->move;
        res->cand_probs[i]       = final_probs[oi];
        res->cand_priors[i]      = e->prior;
        res->cand_q[i]           = qvals[oi];
        res->cand_visits[i]      = e->visits;
        res->cand_strat_delta[i] = srep.delta[oi];
        res->cand_rank_before[i] = srep.rank_before[oi];
        res->cand_rank_after[i]  = srep.rank_after[oi];
    }
    res->num_candidates = top_k;

    // 5. Grandmaster Multi-PV Insight Lines (ranked by objective Q + visits, with human playability + motifs)
    int ins_order[256];
    float ins_rank_sc[256];
    for (int i = 0; i < ne; i++) {
        ins_order[i] = i;
        const MctsEdge *e = &st->edges[root->edge_start + i];
        ins_rank_sc[i] = qvals[i] * 2.0f + ((float)e->visits / (float)max_v) * 0.65f + e->prior * 0.25f;
        if (allows_m1[i]) ins_rank_sc[i] -= 10.0f;
    }
    int n_ins = ne < multi_pv ? ne : multi_pv;
    for (int i = 0; i < n_ins; i++) {
        int bj = i;
        for (int j = i + 1; j < ne; j++) if (ins_rank_sc[ins_order[j]] > ins_rank_sc[ins_order[bj]]) bj = j;
        int tmp = ins_order[i]; ins_order[i] = ins_order[bj]; ins_order[bj] = tmp;
        int oi = ins_order[i];
        const MctsEdge *e = &st->edges[root->edge_start + oi];
        InsightLine *il = &res->insights[i];
        il->move = e->move;
        il->q = qvals[oi];
        il->eval_cp = winprob_to_cp(qvals[oi]);
        float dp = v_clampf(root_ev.wdl[1] * (1.0f - v_absf(2.0f * qvals[oi] - 1.0f) * 0.65f), 0.02f, 0.65f);
        float wp = v_clampf(qvals[oi] - 0.5f * dp, 0.0f, 1.0f - dp);
        il->win_prob = wp; il->draw_prob = dp; il->loss_prob = v_clampf(1.0f - wp - dp, 0.0f, 1.0f);
        il->human_prob = final_probs[oi];
        il->prior = e->prior;
        il->visits = e->visits;
        il->motif_mask = detect_move_motifs(root_board, e->move, &root_tc);
        extract_edge_pv(st, e, il->pv, &il->pv_len);
    }
    res->num_insights = n_ins;

    res->think_time_ms = estimate_human_think_ms(
        st, root_board, elo, root_entropy, 0, nlegal, cfg->time_left_ms, cfg->inc_ms, mmod.time_pressure, st
    );
}

#endif // VIATO_SEARCH_H
