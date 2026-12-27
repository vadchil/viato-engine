#include <stdio.h>
#include <stdint.h>
#include <time.h>
#include "../src/chess.h"

static uint64_t perft(const Board *b, int depth) {
    Move moves[256];
    int n = gen_legal_moves(b, moves);
    if (depth == 1) return (uint64_t)n;
    uint64_t nodes = 0;
    for (int i = 0; i < n; i++) {
        Board nb = *b;
        board_make_move(&nb, moves[i]);
        nodes += perft(&nb, depth - 1);
    }
    return nodes;
}

int main(void) {
    chess_init();
    struct { const char *name; const char *fen; int depth; uint64_t expected; } tests[] = {
        {"Startpos d5", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5, 4865609ULL},
        {"Kiwipete d4", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4085603ULL},
        {"Pos3 EP  d5", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624ULL},
        {"Pos4     d4", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422333ULL},
        {"Pos5     d4", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2103487ULL},
        {"Pos6     d4", "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4, 3894594ULL},
    };
    int fail = 0;
    clock_t t0 = clock();
    uint64_t total = 0;
    for (int i = 0; i < 6; i++) {
        Board b;
        board_from_fen(&b, tests[i].fen);
        uint64_t got = perft(&b, tests[i].depth);
        total += got;
        int ok = (got == tests[i].expected);
        if (!ok) fail++;
        printf("[%s] %-12s got=%llu expected=%llu\n", ok ? "PASS" : "FAIL",
               tests[i].name, (unsigned long long)got, (unsigned long long)tests[i].expected);
    }
    double sec = (double)(clock() - t0) / CLOCKS_PER_SEC;
    printf("Total nodes=%llu in %.3fs (%.2f Mnodes/s) | Failures=%d\n",
           (unsigned long long)total, sec, (total / 1e6) / (sec > 0 ? sec : 0.001), fail);
    return fail ? 1 : 0;
}
