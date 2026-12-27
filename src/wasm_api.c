#include <stdint.h>
#include <stddef.h>
#include "chess.h"
#include "features.h"
#include "book.h"
#include "nn.h"
#include "strategy.h"
#include "mood.h"
#include "tt.h"
#include "v3_format.h"
#include "search.h"
#include "embedded_assets.h"

#ifdef __wasm__
#define VIATO_EXPORT __attribute__((visibility("default")))
#else
#define VIATO_EXPORT
#endif

#ifdef __wasm__
void *memset(void *dst, int c, size_t n) {
    uint8_t *p = (uint8_t *)dst;
    uint8_t v = (uint8_t)c;
    for (size_t i = 0; i < n; i++) p[i] = v;
    return dst;
}
void *memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (size_t i = 0; i < n; i++) d[i] = s[i];
    return dst;
}
#endif

static ViatoEngineState g_state;
static Board            g_board;
static int              g_initialized = 0;

#define IO_BUF_SIZE     49152
#define UPLOAD_BUF_SIZE (6 * 1024 * 1024) // Up to 6 MB for V3 INT8 Transformer weights

static char    g_in_buf[IO_BUF_SIZE];
static char    g_out_buf[IO_BUF_SIZE];
static uint8_t g_upload_buf[UPLOAD_BUF_SIZE];

typedef struct {
    char *buf;
    int   pos;
    int   cap;
} StrBuf;

static void sb_init(StrBuf *sb, char *buf, int cap) {
    sb->buf = buf; sb->pos = 0; sb->cap = cap - 1; sb->buf[0] = '\0';
}
static void sb_ch(StrBuf *sb, char c) {
    if (sb->pos < sb->cap) { sb->buf[sb->pos++] = c; sb->buf[sb->pos] = '\0'; }
}
static void sb_str(StrBuf *sb, const char *s) {
    while (*s && sb->pos < sb->cap) sb->buf[sb->pos++] = *s++;
    sb->buf[sb->pos] = '\0';
}
static void sb_int(StrBuf *sb, int v) {
    if (v < 0) { sb_ch(sb, '-'); v = -v; }
    char tmp[16]; int n = 0;
    if (v == 0) tmp[n++] = '0';
    else { while (v > 0) { tmp[n++] = (char)('0' + (v % 10)); v /= 10; } }
    while (n--) sb_ch(sb, tmp[n]);
}
static void sb_float(StrBuf *sb, float x, int decimals) {
    if (x < 0.0f) { sb_ch(sb, '-'); x = -x; }
    int mult = 1;
    for (int i = 0; i < decimals; i++) mult *= 10;
    int scaled = (int)(x * (float)mult + 0.5f);
    int ip = scaled / mult;
    int fp = scaled % mult;
    sb_int(sb, ip);
    if (decimals > 0) {
        sb_ch(sb, '.');
        int div = mult / 10;
        while (div >= 1) {
            sb_ch(sb, (char)('0' + ((fp / div) % 10)));
            div /= 10;
        }
    }
}

static void sb_motifs_json(StrBuf *sb, uint32_t mask) {
    static const struct { uint32_t bit; const char *label; } M[] = {
        { MOTIF_CHECK,           "check" },
        { MOTIF_WINNING_TACTIC,  "winning_tactic" },
        { MOTIF_FORK_THREAT,     "double_threat" },
        { MOTIF_KING_ATTACK,     "king_attack" },
        { MOTIF_QUEEN_TRADE,     "queen_trade" },
        { MOTIF_PIECE_TRADE,     "piece_trade" },
        { MOTIF_PASSED_PAWN,     "passed_pawn" },
        { MOTIF_KING_ACTIVATION, "king_activation" },
        { MOTIF_OUTPOST,         "outpost" },
        { MOTIF_OPEN_FILE,       "open_file" },
        { MOTIF_CENTER_CONTROL,  "center_control" },
        { MOTIF_HANGING_DEFENSE, "defends_piece" },
        { MOTIF_CASTLING,        "castling" },
        { MOTIF_DEVELOPMENT,     "development" },
        { MOTIF_RECAPTURE,       "recapture" },
    };
    sb_ch(sb, '[');
    int first = 1;
    for (int i = 0; i < (int)(sizeof(M) / sizeof(M[0])); i++) {
        if (mask & M[i].bit) {
            if (!first) sb_ch(sb, ',');
            first = 0;
            sb_ch(sb, '"'); sb_str(sb, M[i].label); sb_ch(sb, '"');
        }
    }
    sb_ch(sb, ']');
}

static void ensure_init(void) {
    if (g_initialized) return;
    g_initialized = 1;
    chess_init();
    g_state.rng = 0x564941544F563300ULL;
    g_state.history_len = 0;
    g_state.net_loaded = net_load_from_memory(&g_state.net, VIATO_WEIGHTS_DATA, VIATO_WEIGHTS_DATA_LEN);
    g_state.book_loaded = book_init_from_memory(&g_state.book, VIATO_BOOK_DATA, VIATO_BOOK_DATA_LEN);
    mood_init(&g_state.mood, 1.0f);
    tt_new_search(&g_state.tt);
    board_startpos(&g_board);
    g_state.history[0] = g_board.hash;
    g_state.history_len = 1;
}

VIATO_EXPORT int viato_init(void) {
    ensure_init();
    // bit 0: netLoaded, bit 1: bookLoaded, bit 2: V2 API, bit 3: V3 API (1000-3000 + Adaptive + TT + MultiPV)
    return (g_state.net_loaded ? 1 : 0) | (g_state.book_loaded ? 2 : 0) | 4 | 8;
}

VIATO_EXPORT char *viato_in_ptr(void) { return g_in_buf; }
VIATO_EXPORT int   viato_in_cap(void) { return IO_BUF_SIZE; }
VIATO_EXPORT char *viato_out_ptr(void) { return g_out_buf; }
VIATO_EXPORT uint8_t *viato_upload_ptr(void) { return g_upload_buf; }
VIATO_EXPORT int   viato_upload_cap(void) { return UPLOAD_BUF_SIZE; }

VIATO_EXPORT int viato_load_custom_weights(int byte_len) {
    ensure_init();
    if (byte_len <= 0 || byte_len > UPLOAD_BUF_SIZE) return 0;
    int ok = net_load_from_memory(&g_state.net, g_upload_buf, (size_t)byte_len);
    if (ok) g_state.net_loaded = 1;
    return ok;
}

VIATO_EXPORT int viato_set_seed(uint32_t seed_lo, uint32_t seed_hi) {
    ensure_init();
    uint64_t s = ((uint64_t)seed_hi << 32) | (uint64_t)seed_lo;
    g_state.rng = s ? s : 0x564941544F563300ULL;
    return 1;
}

VIATO_EXPORT int viato_set_mood(float mood_value) {
    ensure_init();
    float m = (mood_value <= 0.0f) ? sample_session_mood(&g_state) : mood_value;
    mood_init(&g_state.mood, m);
    return classify_mood(g_state.mood.current_mood);
}

VIATO_EXPORT int viato_get_mood_json(void) {
    ensure_init();
    StrBuf sb;
    sb_init(&sb, g_out_buf, IO_BUF_SIZE);
    sb_str(&sb, "{\"sessionMood\":"); sb_float(&sb, g_state.mood.session_mood, 3);
    sb_str(&sb, ",\"currentMood\":"); sb_float(&sb, g_state.mood.current_mood, 3);
    sb_str(&sb, ",\"state\":\""); sb_str(&sb, mood_state_name(classify_mood(g_state.mood.current_mood)));
    sb_str(&sb, "\",\"lastShift\":"); sb_float(&sb, g_state.mood.last_shift, 3);
    sb_str(&sb, ",\"blunderStreak\":"); sb_int(&sb, g_state.mood.blunder_streak);
    sb_ch(&sb, '}');
    return sb.pos;
}

VIATO_EXPORT int viato_new_game(void) {
    ensure_init();
    board_startpos(&g_board);
    g_state.history[0] = g_board.hash;
    g_state.history_len = 1;
    g_state.mood.current_mood = g_state.mood.session_mood;
    g_state.mood.has_prev_eval[0] = 0;
    g_state.mood.has_prev_eval[1] = 0;
    g_state.mood.last_shift = 0.0f;
    g_state.mood.blunder_streak = 0;
    return 1;
}

VIATO_EXPORT int viato_set_fen(void) {
    ensure_init();
    if (!board_from_fen(&g_board, g_in_buf)) return 0;
    g_state.history[0] = g_board.hash;
    g_state.history_len = 1;
    return 1;
}

VIATO_EXPORT int viato_get_fen(void) {
    ensure_init();
    return board_to_fen(&g_board, g_out_buf);
}

VIATO_EXPORT int viato_apply_moves(void) {
    ensure_init();
    const char *p = g_in_buf;
    int applied = 0;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
        if (!*p) break;
        char tok[16];
        int n = 0;
        while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r' && n < 15) tok[n++] = *p++;
        tok[n] = '\0';
        Move m = parse_uci_move(&g_board, tok);
        if (!m) {
            Move legal[256];
            int nl = gen_legal_moves(&g_board, legal);
            m = parse_san_move(&g_board, tok, legal, nl);
        }
        if (!m) return -1;
        board_make_move(&g_board, m);
        if (g_state.history_len < MAX_HISTORY) g_state.history[g_state.history_len++] = g_board.hash;
        applied++;
    }
    return applied;
}

VIATO_EXPORT int viato_legal_moves_json(void) {
    ensure_init();
    Move legal[256];
    int n = gen_legal_moves(&g_board, legal);
    StrBuf sb;
    sb_init(&sb, g_out_buf, IO_BUF_SIZE);
    sb_ch(&sb, '[');
    for (int i = 0; i < n; i++) {
        if (i > 0) sb_ch(&sb, ',');
        char uci[8], san[16];
        move_to_uci(legal[i], uci);
        move_to_san(&g_board, legal[i], san);
        sb_str(&sb, "{\"uci\":\""); sb_str(&sb, uci);
        sb_str(&sb, "\",\"san\":\""); sb_str(&sb, san);
        sb_str(&sb, "\"}");
    }
    sb_ch(&sb, ']');
    return sb.pos;
}

VIATO_EXPORT int viato_game_status(void) {
    ensure_init();
    Move legal[256];
    int n = gen_legal_moves(&g_board, legal);
    if (n == 0) return in_check(&g_board, g_board.side) ? 1 : 2;
    if (g_board.halfmove >= 100) return 3;
    if (is_insufficient_material(&g_board)) return 4;
    int rep = 0;
    for (int i = 0; i < g_state.history_len; i++) if (g_state.history[i] == g_board.hash) rep++;
    if (rep >= 3) return 5;
    return 0;
}

// V3 Full Human & GM Search (Elo 1000..3000 + Platform Calibration + Depth-Adaptive + TT Cache + Multi-PV Insight)
VIATO_EXPORT int viato_search_v3_json(
    int   elo,
    int   style,
    int   max_nodes,
    int   use_book,
    float temp_override,
    int   time_left_ms,
    int   inc_ms,
    int   tc_class,
    int   enable_strategy,
    int   enable_mood,
    int   platform,
    int   enable_adaptive,
    int   multi_pv
) {
    ensure_init();
    SearchConfig cfg;
    cfg.elo = (float)elo;
    cfg.style = style;
    cfg.max_nodes = max_nodes;
    cfg.use_book = use_book;
    cfg.temp_override = temp_override;
    cfg.time_left_ms = time_left_ms;
    cfg.inc_ms = inc_ms;
    cfg.tc_class = tc_class;
    cfg.enable_strategy = enable_strategy;
    cfg.enable_mood = enable_mood;
    cfg.platform = platform;
    cfg.enable_adaptive = enable_adaptive;
    cfg.multi_pv = multi_pv;
    cfg.seed = 0;

    SearchResult res;
    viato_search(&g_state, &g_board, &cfg, &res);

    StrBuf sb;
    sb_init(&sb, g_out_buf, IO_BUF_SIZE);
    sb_ch(&sb, '{');

    char uci[8] = "", san[16] = "";
    if (res.best_move) {
        move_to_uci(res.best_move, uci);
        move_to_san(&g_board, res.best_move, san);
    }

    sb_str(&sb, "\"uci\":\""); sb_str(&sb, uci);
    sb_str(&sb, "\",\"san\":\""); sb_str(&sb, san);
    sb_str(&sb, "\",\"elo\":"); sb_int(&sb, elo);
    sb_str(&sb, ",\"platform\":\""); sb_str(&sb, platform_name(res.platform));
    sb_str(&sb, "\",\"internalElo\":"); sb_int(&sb, (int)(res.internal_elo + 0.5f));
    sb_str(&sb, ",\"evalCp\":"); sb_int(&sb, (int)(res.eval_cp >= 0.0f ? res.eval_cp + 0.5f : res.eval_cp - 0.5f));
    sb_str(&sb, ",\"wdl\":[");
    sb_float(&sb, res.win_prob, 4); sb_ch(&sb, ',');
    sb_float(&sb, res.draw_prob, 4); sb_ch(&sb, ',');
    sb_float(&sb, res.loss_prob, 4);
    sb_str(&sb, "],\"entropy\":"); sb_float(&sb, res.entropy, 3);
    sb_str(&sb, ",\"thinkTimeMs\":"); sb_int(&sb, res.think_time_ms);
    sb_str(&sb, ",\"nodes\":"); sb_int(&sb, res.nodes);
    sb_str(&sb, ",\"depth\":"); sb_int(&sb, res.max_depth);
    sb_str(&sb, ",\"fromBook\":"); sb_str(&sb, res.from_book ? "true" : "false");

    // Depth-Adaptive Analysis telemetry
    sb_str(&sb, ",\"complexity\":{\"score\":"); sb_float(&sb, res.complexity_score, 3);
    sb_str(&sb, ",\"tier\":\""); sb_str(&sb, complexity_tier_name(res.complexity_tier));
    sb_str(&sb, "\",\"budgetMultiplier\":"); sb_float(&sb, res.budget_mult, 2);
    sb_str(&sb, ",\"baseNodes\":"); sb_int(&sb, res.base_nodes);
    sb_str(&sb, ",\"extended\":"); sb_str(&sb, res.adaptive_extended ? "true" : "false");
    sb_str(&sb, ",\"reason\":\""); sb_str(&sb, complexity_tier_reason(res.complexity_tier, res.adaptive_extended));
    sb_str(&sb, "\"}");

    // Transposition Table / NN Cache telemetry
    float hit_rate = (res.tt_probes > 0) ? ((float)res.tt_hits / (float)res.tt_probes) : 0.0f;
    sb_str(&sb, ",\"cache\":{\"ttProbes\":"); sb_int(&sb, (int)res.tt_probes);
    sb_str(&sb, ",\"ttHits\":"); sb_int(&sb, (int)res.tt_hits);
    sb_str(&sb, ",\"hitRate\":"); sb_float(&sb, hit_rate, 3);
    sb_str(&sb, ",\"nnEvals\":"); sb_int(&sb, (int)res.nn_evals);
    sb_ch(&sb, '}');

    // Strategy Layer object
    char prom_san[16] = "", dem_san[16] = "";
    if (res.strat_promoted) move_to_san(&g_board, res.strat_promoted, prom_san);
    if (res.strat_demoted)  move_to_san(&g_board, res.strat_demoted, dem_san);
    sb_str(&sb, ",\"strategy\":{\"mode\":\""); sb_str(&sb, strategy_mode_name(res.strat_mode));
    sb_str(&sb, "\",\"reason\":\""); sb_str(&sb, strategy_mode_reason(res.strat_mode));
    sb_str(&sb, "\",\"phase\":"); sb_float(&sb, res.strat_phase, 3);
    sb_str(&sb, ",\"materialCp\":"); sb_int(&sb, res.strat_material_cp);
    sb_str(&sb, ",\"promoted\":\""); sb_str(&sb, prom_san);
    sb_str(&sb, "\",\"demoted\":\""); sb_str(&sb, dem_san);
    sb_str(&sb, "\"}");

    // Psychology & Time Pressure object
    sb_str(&sb, ",\"psychology\":{\"sessionMood\":"); sb_float(&sb, res.session_mood, 3);
    sb_str(&sb, ",\"mood\":"); sb_float(&sb, res.current_mood, 3);
    sb_str(&sb, ",\"state\":\""); sb_str(&sb, mood_state_name(res.mood_state));
    sb_str(&sb, "\",\"shift\":"); sb_float(&sb, res.mood_shift, 3);
    sb_str(&sb, ",\"timePressure\":\""); sb_str(&sb, time_pressure_name(res.time_pressure));
    sb_str(&sb, "\",\"panicMode\":"); sb_str(&sb, res.time_pressure == TP_PANIC ? "true" : "false");
    sb_ch(&sb, '}');

    // Primary PV array
    sb_str(&sb, ",\"pv\":[");
    for (int i = 0; i < res.pv_len; i++) {
        if (i > 0) sb_ch(&sb, ',');
        char pu[8]; move_to_uci(res.pv[i], pu);
        sb_ch(&sb, '"'); sb_str(&sb, pu); sb_ch(&sb, '"');
    }

    // Candidates array
    sb_str(&sb, "],\"candidates\":[");
    for (int i = 0; i < res.num_candidates; i++) {
        if (i > 0) sb_ch(&sb, ',');
        char cu[8], cs[16];
        move_to_uci(res.cand_moves[i], cu);
        move_to_san(&g_board, res.cand_moves[i], cs);
        const char *tag = "unchanged";
        if (res.cand_rank_after[i] < res.cand_rank_before[i] || res.cand_strat_delta[i] > 0.25f) tag = "promoted";
        else if (res.cand_rank_after[i] > res.cand_rank_before[i] || res.cand_strat_delta[i] < -0.25f) tag = "demoted";
        sb_str(&sb, "{\"uci\":\""); sb_str(&sb, cu);
        sb_str(&sb, "\",\"san\":\""); sb_str(&sb, cs);
        sb_str(&sb, "\",\"prob\":"); sb_float(&sb, res.cand_probs[i], 4);
        sb_str(&sb, ",\"prior\":"); sb_float(&sb, res.cand_priors[i], 4);
        sb_str(&sb, ",\"q\":"); sb_float(&sb, res.cand_q[i], 4);
        sb_str(&sb, ",\"visits\":"); sb_int(&sb, (int)res.cand_visits[i]);
        sb_str(&sb, ",\"strategyDelta\":"); sb_float(&sb, res.cand_strat_delta[i], 3);
        sb_str(&sb, ",\"rankBefore\":"); sb_int(&sb, res.cand_rank_before[i]);
        sb_str(&sb, ",\"rankAfter\":"); sb_int(&sb, res.cand_rank_after[i]);
        sb_str(&sb, ",\"tag\":\""); sb_str(&sb, tag);
        sb_str(&sb, "\"}");
    }

    // Grandmaster Multi-PV Insight lines (with full SAN + UCI PVs, WDL & motifs)
    sb_str(&sb, "],\"insights\":{\"lines\":[");
    for (int i = 0; i < res.num_insights; i++) {
        if (i > 0) sb_ch(&sb, ',');
        const InsightLine *il = &res.insights[i];
        char iu[8], is[16];
        move_to_uci(il->move, iu);
        move_to_san(&g_board, il->move, is);
        sb_str(&sb, "{\"rank\":"); sb_int(&sb, i + 1);
        sb_str(&sb, ",\"uci\":\""); sb_str(&sb, iu);
        sb_str(&sb, "\",\"san\":\""); sb_str(&sb, is);
        sb_str(&sb, "\",\"evalCp\":"); sb_int(&sb, (int)(il->eval_cp >= 0.0f ? il->eval_cp + 0.5f : il->eval_cp - 0.5f));
        sb_str(&sb, ",\"wdl\":[");
        sb_float(&sb, il->win_prob, 4); sb_ch(&sb, ',');
        sb_float(&sb, il->draw_prob, 4); sb_ch(&sb, ',');
        sb_float(&sb, il->loss_prob, 4);
        sb_str(&sb, "],\"q\":"); sb_float(&sb, il->q, 4);
        sb_str(&sb, ",\"humanProb\":"); sb_float(&sb, il->human_prob, 4);
        sb_str(&sb, ",\"prior\":"); sb_float(&sb, il->prior, 4);
        sb_str(&sb, ",\"visits\":"); sb_int(&sb, (int)il->visits);
        sb_str(&sb, ",\"motifs\":"); sb_motifs_json(&sb, il->motif_mask);

        sb_str(&sb, ",\"pvUci\":[");
        for (int k = 0; k < il->pv_len; k++) {
            if (k > 0) sb_ch(&sb, ',');
            char pu[8]; move_to_uci(il->pv[k], pu);
            sb_ch(&sb, '"'); sb_str(&sb, pu); sb_ch(&sb, '"');
        }
        sb_str(&sb, "],\"pvSan\":[");
        Board pb = g_board;
        for (int k = 0; k < il->pv_len; k++) {
            if (k > 0) sb_ch(&sb, ',');
            char ps[16]; move_to_san(&pb, il->pv[k], ps);
            sb_ch(&sb, '"'); sb_str(&sb, ps); sb_ch(&sb, '"');
            board_make_move(&pb, il->pv[k]);
        }
        sb_str(&sb, "]}");
    }
    sb_str(&sb, "]}}");
    return sb.pos;
}

// Backwards-compatible V2 entry point
VIATO_EXPORT int viato_search_v2_json(
    int   elo,
    int   style,
    int   max_nodes,
    int   use_book,
    float temp_override,
    int   time_left_ms,
    int   inc_ms,
    int   tc_class,
    int   enable_strategy,
    int   enable_mood
) {
    return viato_search_v3_json(elo, style, max_nodes, use_book, temp_override, time_left_ms, inc_ms, tc_class, enable_strategy, enable_mood, PLAT_LICHESS, 1, 3);
}

// Backwards-compatible V1 entry point
VIATO_EXPORT int viato_search_json(
    int   elo,
    int   style,
    int   max_nodes,
    int   use_book,
    float temp_override,
    int   time_left_ms,
    int   inc_ms
) {
    return viato_search_v3_json(elo, style, max_nodes, use_book, temp_override, time_left_ms, inc_ms, TC_BLITZ, 1, 1, PLAT_LICHESS, 1, 3);
}

VIATO_EXPORT int viato_inspect_policy_json(int elo, float temperature) {
    ensure_init();
    Move legal[256];
    int n = gen_legal_moves(&g_board, legal);
    NetEval ev;
    net_evaluate_ex(&g_state.net, &g_board, legal, n, (float)elo, TC_BLITZ, 0, temperature > 0.05f ? temperature : 1.0f, &ev);

    int order[256];
    for (int i = 0; i < n; i++) order[i] = i;
    int top_k = n < 12 ? n : 12;
    for (int i = 0; i < top_k; i++) {
        int bj = i;
        for (int j = i + 1; j < n; j++) if (ev.probs[order[j]] > ev.probs[order[bj]]) bj = j;
        int t = order[i]; order[i] = order[bj]; order[bj] = t;
    }

    StrBuf sb;
    sb_init(&sb, g_out_buf, IO_BUF_SIZE);
    sb_str(&sb, "{\"elo\":"); sb_int(&sb, elo);
    sb_str(&sb, ",\"wdl\":[");
    sb_float(&sb, ev.wdl[0], 4); sb_ch(&sb, ',');
    sb_float(&sb, ev.wdl[1], 4); sb_ch(&sb, ',');
    sb_float(&sb, ev.wdl[2], 4);
    sb_str(&sb, "],\"evalCp\":"); sb_int(&sb, (int)winprob_to_cp(ev.value));
    sb_str(&sb, ",\"entropy\":"); sb_float(&sb, ev.entropy, 3);
    sb_str(&sb, ",\"moves\":[");
    for (int i = 0; i < top_k; i++) {
        if (i > 0) sb_ch(&sb, ',');
        int idx = order[i];
        char cu[8], cs[16];
        move_to_uci(legal[idx], cu);
        move_to_san(&g_board, legal[idx], cs);
        sb_str(&sb, "{\"uci\":\""); sb_str(&sb, cu);
        sb_str(&sb, "\",\"san\":\""); sb_str(&sb, cs);
        sb_str(&sb, "\",\"prob\":"); sb_float(&sb, ev.probs[idx], 4);
        sb_ch(&sb, '}');
    }
    sb_str(&sb, "]}");
    return sb.pos;
}
