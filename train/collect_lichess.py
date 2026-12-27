import os
import re
import sys
import time
import threading
import urllib.request
from compression import zstd

OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "lichess_games.tsv")
CLK_STATS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "clk_stats.json")

# 8 Elo brackets covering 950..2750 (centers: 1050, 1250, 1450, 1650, 1850, 2050, 2250, 2500)
BRACKETS = [
    (950, 1150, 3500),
    (1150, 1350, 3500),
    (1350, 1550, 3500),
    (1550, 1750, 3500),
    (1750, 1950, 3500),
    (1950, 2150, 3500),
    (2150, 2350, 3500),
    (2350, 2750, 2500),
]

URLS = [
    "https://database.lichess.org/standard/lichess_db_standard_rated_2026-11.pgn.zst",
    "https://database.lichess.org/standard/lichess_db_standard_rated_2026-09.pgn.zst",
    "https://database.lichess.org/standard/lichess_db_standard_rated_2026-07.pgn.zst",
    "https://database.lichess.org/standard/lichess_db_standard_rated_2026-05.pgn.zst",
]

CLK_RE = re.compile(r"\[%clk (\d+):(\d+):(\d+)\]")
MOVE_NUM_RE = re.compile(r"^\d+\.+$")
SAN_CLEAN_RE = re.compile(r"[!?]+$")

lock = threading.Lock()
counts = [0] * len(BRACKETS)
scanned_games = 0
stop_flag = False
start_time = time.time()
out_file = None

# Think time accumulators: [bracket][phase 0=open,1=mid,2=end] -> [sum_dt, sum_dt2, n]
clk_acc = [[[0.0, 0.0, 0] for _ in range(3)] for _ in range(len(BRACKETS))]


def elo_to_bracket(elo: int) -> int:
    for i, (lo, hi, _) in enumerate(BRACKETS):
        if lo <= elo < hi:
            return i
    return -1


def all_done() -> bool:
    return all(counts[i] >= BRACKETS[i][2] for i in range(len(BRACKETS)))


def parse_movetext(text: str):
    # Extract SAN moves and optional clk seconds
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
            # skip variations
            depth = 1
            i += 1
            while i < n and depth > 0:
                if text[i] == "(":
                    depth += 1
                elif text[i] == ")":
                    depth -= 1
                i += 1
            continue
        # token
        j = i
        while j < n and not text[j].isspace() and text[j] not in "{()":
            j += 1
        tok = text[i:j]
        i = j
        if tok in ("1-0", "0-1", "1/2-1/2", "*"):
            break
        if MOVE_NUM_RE.match(tok) or tok.startswith("$"):
            continue
        # Strip inline move number like "1.e4"
        if "." in tok:
            tok = tok.split(".")[-1]
            if not tok:
                continue
        tok = SAN_CLEAN_RE.sub("", tok)
        if not tok:
            continue
        # pad previous missing clk
        while len(clks) < len(moves):
            clks.append(-1)
        moves.append(tok)
    while len(clks) < len(moves):
        clks.append(-1)
    return moves, clks


def process_game(headers: dict, movetext: str):
    global scanned_games, stop_flag
    with lock:
        scanned_games += 1
        if stop_flag:
            return

    event = headers.get("Event", "")
    if "Bullet" in event or "UltraBullet" in event or "Correspondence" in event:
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

    tc = headers.get("TimeControl", "-")
    if "+" not in tc:
        return
    try:
        base_s, inc_s = tc.split("+")
        base_t = int(base_s)
        inc_t = int(inc_s)
    except ValueError:
        return
    # Require >= 180s base time (Blitz 3+0/3+2/5+0, Rapid 10+0/15+10, Classical)
    if base_t < 180:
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
    max_diff = 180 if bi == 7 else 140
    if abs(welo - belo) > max_diff:
        return

    # Quick quota check before heavy movetext parsing
    if counts[bi] >= BRACKETS[bi][2]:
        return

    moves, clks = parse_movetext(movetext)
    if len(moves) < 18 or len(moves) > 220:
        return

    # If time forfeit, trim final time-scramble plies (< 10s on clock)
    valid_len = len(moves)
    if term == "Time forfeit":
        while valid_len > 16 and clks[valid_len - 1] >= 0 and clks[valid_len - 1] < 10:
            valid_len -= 1
        if valid_len < 16:
            return
        moves = moves[:valid_len]
        clks = clks[:valid_len]

    # Collect clock think-time stats per bracket & phase
    dt_samples = []
    for ply in range(2, len(moves)):
        c_prev = clks[ply - 2]
        c_now = clks[ply]
        if c_prev >= 0 and c_now >= 0:
            dt = (c_prev - c_now) + inc_t
            if 0.0 <= dt <= 180.0:
                phase = 0 if ply < 16 else (1 if ply < 56 else 2)
                dt_samples.append((phase, dt))

    line = f"{bi}\t{welo}\t{belo}\t{res}\t{base_t}\t{inc_t}\t{' '.join(moves)}\n"
    with lock:
        if counts[bi] >= BRACKETS[bi][2]:
            return
        out_file.write(line)
        counts[bi] += 1
        for ph, dt in dt_samples:
            clk_acc[bi][ph][0] += dt
            clk_acc[bi][ph][1] += dt * dt
            clk_acc[bi][ph][2] += 1
        tot = sum(counts)
        if tot % 500 == 0 or all_done():
            elapsed = time.time() - start_time
            print(
                f"[{elapsed:5.1f}s] scanned={scanned_games} saved={tot} brackets={counts}",
                flush=True,
            )
        if all_done():
            stop_flag = True


def worker(url: str, idx: int):
    global stop_flag
    try:
        req = urllib.request.Request(url, headers={"User-Agent": f"ViatoEngine/1.0-w{idx}"})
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
                        # Parse [Key "Value"]
                        sp = s.find(" ")
                        if sp > 1 and s.endswith('"]'):
                            k = s[1:sp]
                            v = s[sp + 2 : -2]
                            headers[k] = v
                    else:
                        in_moves = True
                        movelines.append(s)
    except Exception as e:
        print(f"[worker {idx}] stopped/err: {e}", flush=True)


def main():
    global out_file, stop_flag
    import json

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out_file = open(OUT_PATH, "w", encoding="utf-8", buffering=1 << 20)
    threads = [threading.Thread(target=worker, args=(u, i), daemon=True) for i, u in enumerate(URLS)]
    for t in threads:
        t.start()

    # Cap total streaming at 110 seconds so we always have massive data without stalling
    deadline = time.time() + 110.0
    while any(t.is_alive() for t in threads):
        if stop_flag or time.time() > deadline:
            stop_flag = True
            break
        time.sleep(0.5)

    for t in threads:
        t.join(timeout=3.0)
    out_file.close()

    stats = []
    for bi in range(len(BRACKETS)):
        row = []
        for ph in range(3):
            s1, s2, n = clk_acc[bi][ph]
            mean = (s1 / n) if n > 0 else 4.0
            var = max(0.5, (s2 / n - mean * mean)) if n > 1 else 4.0
            row.append({"mean": round(mean, 3), "std": round(var ** 0.5, 3), "n": n})
        stats.append({"bracket": bi, "elo_range": [BRACKETS[bi][0], BRACKETS[bi][1]], "phases": row})

    with open(CLK_STATS_PATH, "w", encoding="utf-8") as cf:
        json.dump(stats, cf, indent=2)

    elapsed = time.time() - start_time
    print(f"DONE in {elapsed:.1f}s | scanned={scanned_games} | saved={sum(counts)} | brackets={counts}")


if __name__ == "__main__":
    main()
