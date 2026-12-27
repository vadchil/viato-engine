import json
import os
import re
import time
import threading
import urllib.request
from compression import zstd

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
TRAIN_OUT = os.path.join(DATA_DIR, "v2_train_games.tsv")
TEST_OUT  = os.path.join(DATA_DIR, "v2_unseen_test.tsv")
CLK_OUT   = os.path.join(DATA_DIR, "v2_clk_stats.json")

# 8 Elo brackets: centers 1050, 1250, 1450, 1650, 1850, 2050, 2250, 2500
BRACKETS = [
    (950, 1150),
    (1150, 1350),
    (1350, 1550),
    (1550, 1750),
    (1750, 1950),
    (1950, 2150),
    (2150, 2350),
    (2350, 2850),
]

# Train months (strictly disjoint from unseen test months!)
TRAIN_URLS = [
    "https://database.lichess.org/standard/lichess_db_standard_rated_2026-11.pgn.zst",
    "https://database.lichess.org/standard/lichess_db_standard_rated_2026-09.pgn.zst",
    "https://database.lichess.org/standard/lichess_db_standard_rated_2026-07.pgn.zst",
    "https://database.lichess.org/standard/lichess_db_standard_rated_2026-05.pgn.zst",
]

# Strictly unseen test months (0% overlap with train or opening book)
TEST_URLS = [
    "https://database.lichess.org/standard/lichess_db_standard_rated_2026-03.pgn.zst",
    "https://database.lichess.org/standard/lichess_db_standard_rated_2026-01.pgn.zst",
]

CLK_RE = re.compile(r"\[%clk (\d+):(\d+):(\d+)\]")
MOVE_NUM_RE = re.compile(r"^\d+\.+$")
SAN_CLEAN_RE = re.compile(r"[!?]+$")


def elo_to_bracket(elo: int) -> int:
    for i, (lo, hi) in enumerate(BRACKETS):
        if lo <= elo < hi:
            return i
    return -1


def tc_to_class(event: str, base_t: int) -> int:
    # 0=Bullet, 1=Blitz, 2=Rapid/Classical
    if "UltraBullet" in event or "Correspondence" in event:
        return -1
    if "Bullet" in event or base_t < 180:
        return 0 if base_t >= 60 else -1
    if "Blitz" in event or base_t < 480:
        return 1
    return 2


def parse_movetext(text: str):
    moves = []
    clks = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
            continue
        if c == "{":
            end = text.find("}", i)
            if end == -1:
                break
            comment = text[i + 1 : end]
            m = CLK_RE.search(comment)
            if m and len(clks) == len(moves) - 1:
                sec = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
                clks.append(sec)
            i = end + 1
            continue
        if c == "(":
            depth = 1
            i += 1
            while i < n and depth > 0:
                if text[i] == "(":
                    depth += 1
                elif text[i] == ")":
                    depth -= 1
                i += 1
            continue
        j = i
        while j < n and not text[j].isspace() and text[j] not in "{()":
            j += 1
        tok = text[i:j]
        i = j
        if tok in ("1-0", "0-1", "1/2-1/2", "*"):
            break
        if MOVE_NUM_RE.match(tok) or tok.startswith("$"):
            continue
        if "." in tok:
            tok = tok.split(".")[-1]
            if not tok:
                continue
        tok = SAN_CLEAN_RE.sub("", tok)
        if not tok:
            continue
        while len(clks) < len(moves):
            clks.append(-1)
        moves.append(tok)
    while len(clks) < len(moves):
        clks.append(-1)
    return moves, clks


def collect_split(name: str, urls: list, out_path: str, quota_matrix: list, max_sec: float, track_clk: bool):
    """
    quota_matrix: [8 brackets][3 tc classes (0=Bullet,1=Blitz,2=Rapid)]
    """
    lock = threading.Lock()
    counts = [[0, 0, 0] for _ in range(8)]
    scanned = 0
    stop_flag = False
    t0 = time.time()
    clk_acc = [[[0.0, 0.0, 0] for _ in range(3)] for _ in range(8)]
    out_file = open(out_path, "w", encoding="utf-8", buffering=1 << 20)

    def all_done():
        for b in range(8):
            for tc in range(3):
                if counts[b][tc] < quota_matrix[b][tc]:
                    return False
        return True

    def process_game(headers: dict, movetext: str):
        nonlocal scanned, stop_flag
        with lock:
            scanned += 1
            if stop_flag:
                return

        res_s = headers.get("Result", "*")
        if res_s == "1-0":
            res = 2
        elif res_s == "1/2-1/2":
            res = 1
        elif res_s == "0-1":
            res = 0
        else:
            return

        term = headers.get("Termination", "Normal")
        if term not in ("Normal", "Time forfeit"):
            return

        tc_s = headers.get("TimeControl", "-")
        if "+" not in tc_s:
            return
        try:
            base_s, inc_s = tc_s.split("+")
            base_t = int(base_s)
            inc_t = int(inc_s)
        except ValueError:
            return

        tc_cls = tc_to_class(headers.get("Event", ""), base_t)
        if tc_cls < 0:
            return

        try:
            welo = int(headers.get("WhiteElo", "0"))
            belo = int(headers.get("BlackElo", "0"))
        except ValueError:
            return

        avg_elo = (welo + belo) // 2
        bi = elo_to_bracket(avg_elo)
        if bi < 0:
            return
        if abs(welo - belo) > (200 if bi == 7 else 150):
            return

        if counts[bi][tc_cls] >= quota_matrix[bi][tc_cls]:
            return

        moves, clks = parse_movetext(movetext)
        if len(moves) < 20 or len(moves) > 220:
            return

        # Fill missing clocks conservatively with base_t for initial plies
        clean_clks = [c if c >= 0 else base_t for c in clks]

        dt_samples = []
        if track_clk and tc_cls >= 1:
            for ply in range(2, len(moves)):
                if clks[ply - 2] >= 0 and clks[ply] >= 0:
                    dt = (clks[ply - 2] - clks[ply]) + inc_t
                    if 0.0 <= dt <= 180.0:
                        phase = 0 if ply < 16 else (1 if ply < 56 else 2)
                        dt_samples.append((phase, dt))

        # Format: bi \t tc_cls \t welo \t belo \t res \t base_t \t inc_t \t moves_sp \t clks_csv
        line = (
            f"{bi}\t{tc_cls}\t{welo}\t{belo}\t{res}\t{base_t}\t{inc_t}\t"
            f"{' '.join(moves)}\t{','.join(str(c) for c in clean_clks)}\n"
        )
        with lock:
            if counts[bi][tc_cls] >= quota_matrix[bi][tc_cls]:
                return
            out_file.write(line)
            counts[bi][tc_cls] += 1
            for ph, dt in dt_samples:
                clk_acc[bi][ph][0] += dt
                clk_acc[bi][ph][1] += dt * dt
                clk_acc[bi][ph][2] += 1
            tot = sum(sum(r) for r in counts)
            if tot % 1500 == 0 or all_done():
                bt = [sum(counts[b][c] for b in range(8)) for c in range(3)]
                br = [sum(counts[b]) for b in range(8)]
                print(
                    f"[{name} {time.time()-t0:5.1f}s] scanned={scanned} saved={tot} tc(Bu/Bl/Ra)={bt} brackets={br}",
                    flush=True,
                )
            if all_done():
                stop_flag = True

    def worker(url: str, idx: int):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": f"ViatoEngineV2/2.0-w{idx}"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                with zstd.open(resp, "rt", encoding="utf-8", errors="replace") as f:
                    headers = {}
                    movelines = []
                    in_moves = False
                    for line in f:
                        if stop_flag:
                            break
                        s = line.strip()
                        if not s:
                            if in_moves and movelines:
                                process_game(headers, " ".join(movelines))
                                headers = {}
                                movelines = []
                                in_moves = False
                            continue
                        if s.startswith("[") and not in_moves:
                            sp = s.find(" ")
                            if sp > 1 and s.endswith('"]'):
                                headers[s[1:sp]] = s[sp + 2 : -2]
                        else:
                            in_moves = True
                            movelines.append(s)
        except Exception as e:
            print(f"[{name} w{idx}] {e}", flush=True)

    threads = [threading.Thread(target=worker, args=(u, i), daemon=True) for i, u in enumerate(urls)]
    for t in threads:
        t.start()

    deadline = time.time() + max_sec
    while any(t.is_alive() for t in threads):
        if stop_flag or time.time() > deadline:
            stop_flag = True
            break
        time.sleep(0.3)

    for t in threads:
        t.join(timeout=3.0)
    out_file.close()

    bt = [sum(counts[b][c] for b in range(8)) for c in range(3)]
    br = [sum(counts[b]) for b in range(8)]
    print(f"DONE [{name}] in {time.time()-t0:.1f}s | scanned={scanned} saved={sum(br)} tc(Bu/Bl/Ra)={bt} brackets={br}", flush=True)
    return clk_acc


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    # Training quotas: 8 brackets x [Bullet, Blitz, Rapid] -> 30,400 games total
    train_q = [
        [1000, 1400, 1400], # 1050
        [1000, 1400, 1400], # 1250
        [1000, 1400, 1400], # 1450
        [1000, 1400, 1400], # 1650
        [1000, 1400, 1400], # 1850
        [1000, 1400, 1400], # 2050
        [1000, 1400, 1400], # 2250
        [1000, 1400, 1000], # 2500+
    ]
    clk_acc = collect_split("TRAIN", TRAIN_URLS, TRAIN_OUT, train_q, max_sec=45.0, track_clk=True)

    stats = []
    for bi in range(8):
        row = []
        for ph in range(3):
            s1, s2, n = clk_acc[bi][ph]
            mean = (s1 / n) if n > 0 else 4.0
            var = max(0.5, (s2 / n - mean * mean)) if n > 1 else 4.0
            row.append({"mean": round(mean, 3), "std": round(var ** 0.5, 3), "n": n})
        stats.append({"bracket": bi, "elo_range": list(BRACKETS[bi]), "phases": row})
    with open(CLK_OUT, "w", encoding="utf-8") as cf:
        json.dump(stats, cf, indent=2)

    # Strictly Unseen Test Set from 2026-03 & 2026-01: ~2,880 games (~115,000+ unseen human turns!)
    # 120 Bullet + 120 Blitz + 120 Rapid per bracket x 8 brackets = 2,880 games
    test_q = [[120, 120, 120] for _ in range(7)] + [[120, 120, 90]]
    collect_split("UNSEEN_TEST", TEST_URLS, TEST_OUT, test_q, max_sec=35.0, track_clk=False)


if __name__ == "__main__":
    main()
