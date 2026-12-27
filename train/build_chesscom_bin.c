#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "../src/chess.h"

// Binary record shared with tests/benchmark_chesscom_100k.c (52 bytes)
// Supports 10 Elo brackets (0..9: 1000-1200 .. 2800-3000+) & Bullet/Blitz/Rapid
typedef struct {
    uint8_t  packed_board[32];
    uint8_t  side;
    uint8_t  castle;
    int8_t   ep_sq;
    uint8_t  halfmove;
    int8_t   last_from;
    int8_t   last_to;
    uint8_t  last_cap;
    uint8_t  outcome_stm;      // 0=win, 1=draw, 2=loss
    uint32_t move;
    uint16_t mover_elo;
    uint16_t clk_sec;
    uint8_t  bracket;          // 0..9
    uint8_t  tc_class;         // 0=Bullet, 1=Blitz, 2=Rapid
    uint8_t  ply;
    uint8_t  platform;         // 1=Chess.com
} SampleRecV3;

static void pack_board(const Board *b, uint8_t out[32]) {
    for (int i = 0; i < 32; i++) {
        uint8_t a = b->piece[2 * i] & 15;
        uint8_t c = b->piece[2 * i + 1] & 15;
        out[i] = (uint8_t)(a | (c << 4));
    }
}

static int parse_clks(char *csv, uint16_t out[256], uint16_t fallback) {
    int n = 0;
    char *p = csv;
    while (p && *p && n < 256) {
        int v = atoi(p);
        out[n++] = (uint16_t)(v >= 0 ? (v > 65000 ? 65000 : v) : fallback);
        char *comma = strchr(p, ',');
        if (!comma) break;
        p = comma + 1;
    }
    return n;
}

int main(int argc, char **argv) {
    chess_init();
    const char *in_path  = (argc > 1) ? argv[1] : "data/chesscom_unseen_100k.tsv";
    const char *out_path = (argc > 2) ? argv[2] : "data/chesscom_unseen_100k.bin";
    uint32_t max_turns   = (argc > 3) ? (uint32_t)atoi(argv[3]) : 250000;

    FILE *fp = fopen(in_path, "r");
    if (!fp) { fprintf(stderr, "Failed to open %s\n", in_path); return 1; }

    SampleRecV3 *buf = (SampleRecV3 *)malloc((size_t)max_turns * sizeof(SampleRecV3));
    if (!buf) { fprintf(stderr, "OOM allocating %u records\n", max_turns); fclose(fp); return 1; }

    static char line[65536];
    uint32_t n_out = 0, ok_games = 0, err_games = 0;
    uint64_t total_plies = 0;
    uint32_t b_cnt[10] = {0}, tc_cnt[3] = {0};

    while (fgets(line, sizeof(line), fp)) {
        char *p = line;
        char *t1 = strchr(p, '\t'); if (!t1) continue; *t1 = 0; int bi = atoi(p); p = t1 + 1;
        char *t2 = strchr(p, '\t'); if (!t2) continue; *t2 = 0; int tc_cls = atoi(p); p = t2 + 1;
        char *t3 = strchr(p, '\t'); if (!t3) continue; *t3 = 0; int welo = atoi(p); p = t3 + 1;
        char *t4 = strchr(p, '\t'); if (!t4) continue; *t4 = 0; int belo = atoi(p); p = t4 + 1;
        char *t5 = strchr(p, '\t'); if (!t5) continue; *t5 = 0; int res = atoi(p); p = t5 + 1;
        char *t6 = strchr(p, '\t'); if (!t6) continue; *t6 = 0; int base_t = atoi(p); p = t6 + 1;
        char *t7 = strchr(p, '\t'); if (!t7) continue; *t7 = 0; int inc_t = atoi(p); p = t7 + 1;
        char *t8 = strchr(p, '\t'); if (!t8) continue; *t8 = 0;
        char *moves_str = p;
        char *clks_str  = t8 + 1;
        (void)inc_t;

        if (bi < 0 || bi >= 10 || tc_cls < 0 || tc_cls >= 3) continue;

        uint16_t clks[256];
        int nclks = parse_clks(clks_str, clks, (uint16_t)(base_t > 0 ? base_t : 180));

        Board b;
        board_startpos(&b);
        int ply = 0, ok = 1;
        uint32_t game_start_out = n_out;

        char *tok = strtok(moves_str, " \t\r\n");
        while (tok && ply < 220) {
            Move legal[256];
            int nlegal = gen_legal_moves(&b, legal);
            if (nlegal <= 0) { ok = 0; break; }
            Move m = parse_san_move(&b, tok, legal, nlegal);
            if (!m) { ok = 0; break; }

            int outcome_stm = (res == 1) ? 1 : (((res == 2 && b.side == WHITE) || (res == 0 && b.side == BLACK)) ? 0 : 2);
            int mover_elo = (b.side == WHITE) ? welo : belo;
            uint16_t clk_before = (ply >= 2 && ply - 2 < nclks) ? clks[ply - 2] : (uint16_t)base_t;

            if (nlegal >= 2 && ply >= 2 && ply < 160 && n_out < max_turns) {
                SampleRecV3 *rec = &buf[n_out++];
                pack_board(&b, rec->packed_board);
                rec->side = b.side;
                rec->castle = b.castle;
                rec->ep_sq = b.ep_sq;
                rec->halfmove = b.halfmove;
                rec->last_from = b.last_from;
                rec->last_to = b.last_to;
                rec->last_cap = b.last_cap;
                rec->outcome_stm = (uint8_t)outcome_stm;
                rec->move = m;
                rec->mover_elo = (uint16_t)mover_elo;
                rec->clk_sec = clk_before;
                rec->bracket = (uint8_t)bi;
                rec->tc_class = (uint8_t)tc_cls;
                rec->ply = (uint8_t)ply;
                rec->platform = 1; // Chess.com
            }

            board_make_move(&b, m);
            ply++;
            total_plies++;
            tok = strtok(NULL, " \t\r\n");
        }

        if (ok) {
            ok_games++;
            for (uint32_t k = game_start_out; k < n_out; k++) {
                b_cnt[buf[k].bracket]++;
                tc_cnt[buf[k].tc_class]++;
            }
        } else {
            err_games++;
            n_out = game_start_out; // Roll back invalid game cleanly
        }
    }
    fclose(fp);

    FILE *fo = fopen(out_path, "wb");
    if (!fo) { fprintf(stderr, "Failed to write %s\n", out_path); free(buf); return 1; }
    fwrite(&n_out, sizeof(uint32_t), 1, fo);
    fwrite(buf, sizeof(SampleRecV3), n_out, fo);
    fclose(fo);

    printf("[CHESSCOM_BIN] games ok=%u err=%u | plies=%llu | saved_turns=%u\n",
           ok_games, err_games, (unsigned long long)total_plies, n_out);
    printf("TimeControl turns (Bullet/Blitz/Rapid): [%u, %u, %u]\n", tc_cnt[0], tc_cnt[1], tc_cnt[2]);
    printf("Bracket turns (1000..3000+): [");
    for (int i = 0; i < 10; i++) printf("%u%s", b_cnt[i], i < 9 ? ", " : "]\n");

    free(buf);
    return 0;
}
