"""
ViatoEngine V3 — Chess.com Public API Collector (Bullet / Blitz / Rapid, 1000-3000+ Elo, 0% Stockfish)

Collects strictly real human Chess.com rated games with [%clk] timestamps across 10 Elo brackets:
  0: 1000-1200  1: 1200-1400  2: 1400-1600  3: 1600-1800  4: 1800-2000
  5: 2000-2200  6: 2200-2400  7: 2400-2600  8: 2600-2800  9: 2800-3000+

Usage:
  # Collect 100K+ unseen benchmark set (records holdout usernames in data/chesscom_unseen_players.json)
  python train/collect_chesscom.py --mode unseen --months 2026/11,2026/10 --out data/chesscom_unseen_100k.tsv

  # Collect disjoint training set for Stage 2 GPU training (skips all holdout usernames & months)
  python train/collect_chesscom.py --mode train --months 2026/09,2026/08,2026/07 --out data/chesscom_train.tsv
"""

import argparse
import concurrent.futures
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data")
HOLDOUT_PLAYERS_PATH = os.path.join(DATA_DIR, "chesscom_unseen_players.json")

UA = {"User-Agent": "ViatoEngineV3-Research/3.0 (contact: college.satriafm@gmail.com)"}

BRACKETS = [
    (1000, 1200),
    (1200, 1400),
    (1400, 1600),
    (1600, 1800),
    (1800, 2000),
    (2000, 2200),
    (2200, 2400),
    (2400, 2600),
    (2600, 2800),
    (2800, 3600),
]

TC_MAP = {"bullet": 0, "blitz": 1, "rapid": 2}
CLK_RE = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")
MOVE_NUM_RE = re.compile(r"^\d+\.+$")
SAN_CLEAN_RE = re.compile(r"[!?]+$")


def fetch_json(url: str, retries: int = 3, timeout: float = 15.0):
    delay = 0.6
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(delay * (attempt + 1) + random.uniform(0.0, 0.35))
                continue
            return None
        except Exception:
            if attempt + 1 < retries:
                time.sleep(delay * (attempt + 1))
    return None


def elo_to_bracket(elo: int) -> int:
    for i, (lo, hi) in enumerate(BRACKETS):
        if lo <= elo < hi:
            return i
    return -1


def parse_time_control(tc_str: str):
    if not tc_str or "/" in tc_str or tc_str == "-":
        return None
    parts = tc_str.split("+")
    try:
        base_t = int(parts[0])
        inc_t = int(parts[1]) if len(parts) > 1 else 0
        return base_t, inc_t
    except ValueError:
        return None


def parse_pgn_movetext(pgn: str):
    # Separate headers from movetext
    idx = pgn.find("\n\n")
    movetext = pgn[idx + 2 :] if idx != -1 else pgn
    moves = []
    clks = []
    i = 0
    n = len(movetext)
    while i < n:
        c = movetext[i]
        if c.isspace():
            i += 1
            continue
        if c == "{":
            end = movetext.find("}", i)
            if end == -1:
                break
            comment = movetext[i + 1 : end]
            m = CLK_RE.search(comment)
            if m and len(clks) == len(moves) - 1:
                sec = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
                clks.append(max(0, int(round(sec))))
            i = end + 1
            continue
        if c == "(":
            depth = 1
            i += 1
            while i < n and depth > 0:
                if movetext[i] == "(":
                    depth += 1
                elif movetext[i] == ")":
                    depth -= 1
                i += 1
            continue
        j = i
        while j < n and not movetext[j].isspace() and movetext[j] not in "{()":
            j += 1
        tok = movetext[i:j]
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


def result_code(white_res: str, black_res: str):
    if white_res == "win":
        return 2
    if black_res == "win":
        return 0
    draws = {"agreed", "repetition", "stalemate", "insufficient", "50move", "timevsinsufficient"}
    if white_res in draws or black_res in draws:
        return 1
    return -1


def discover_seed_players(rng: random.Random, exclude: set, high_only: bool = False):
    """Discover real active Chess.com players spanning 1000-3000+ Elo via Public API."""
    tiers = {"super_gm": [], "titled": [], "club": []}

    lb = fetch_json("https://api.chess.com/pub/leaderboards")
    if lb:
        for k in ("live_bullet", "live_blitz", "live_rapid"):
            for p in lb.get(k, []):
                u = p.get("username", "").lower()
                if u and u not in exclude:
                    tiers["super_gm"].append(u)

    for title in ("GM", "IM", "FM", "CM", "NM"):
        d = fetch_json(f"https://api.chess.com/pub/titled/{title}")
        if d:
            plist = [u.lower() for u in d.get("players", []) if u.lower() not in exclude]
            rng.shuffle(plist)
            cap = 160 if title in ("GM", "IM") else 120
            tiers["titled"].extend(plist[:cap])

    if not high_only:
        for club in ("chess-com-developer-community", "team-usa", "chess-com-indonesia", "india-chess"):
            cm = fetch_json(f"https://api.chess.com/pub/club/{club}/members")
            if not cm:
                continue
            pool = []
            for bucket in ("weekly", "monthly"):
                for item in cm.get(bucket, []):
                    u = item.get("username", "").lower() if isinstance(item, dict) else str(item).lower()
                    if u and u not in exclude:
                        pool.append(u)
            all_t = cm.get("all_time", [])
            rng.shuffle(all_t)
            for item in all_t[:450]:
                u = item.get("username", "").lower() if isinstance(item, dict) else str(item).lower()
                if u and u not in exclude:
                    pool.append(u)
            tiers["club"].extend(pool)

    for k in tiers:
        seen = set()
        dedup = []
        for u in tiers[k]:
            if u not in seen:
                seen.add(u)
                dedup.append(u)
        rng.shuffle(dedup)
        tiers[k] = dedup

    print(
        f"[DISCOVER] super_gm={len(tiers['super_gm'])} titled={len(tiers['titled'])} club={len(tiers['club'])}",
        flush=True,
    )
    return tiers


def main():
    parser = argparse.ArgumentParser(description="Collect Chess.com human rated games (1000-3000 Elo, Bullet/Blitz/Rapid)")
    parser.add_argument("--mode", choices=("unseen", "train"), default="unseen")
    parser.add_argument("--months", default="2026/11,2026/10")
    parser.add_argument("--out", default=os.path.join(DATA_DIR, "chesscom_unseen_100k.tsv"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-sec", type=float, default=160.0)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--scale", type=float, default=1.0, help="Quota scale factor (1.0 = ~2,510 games / ~125K+ turns)")
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    rng = random.Random(args.seed)
    months = [m.strip() for m in args.months.split(",") if m.strip()]

    exclude_players = set()
    if args.mode == "train" and os.path.exists(HOLDOUT_PLAYERS_PATH):
        with open(HOLDOUT_PLAYERS_PATH, "r", encoding="utf-8") as hf:
            holdout = json.load(hf)
        exclude_players = set(holdout.get("players", []))
        holdout_months = set(holdout.get("months", []))
        months = [m for m in months if m not in holdout_months]
        if not months:
            raise ValueError(f"All requested --months overlap holdout months: {sorted(holdout_months)}")
        print(
            f"[HOLDOUT] Excluding {len(exclude_players)} unseen-test usernames and months {sorted(holdout_months)} from training collection",
            flush=True,
        )

    # 10 brackets x [Bullet, Blitz, Rapid]
    base_quotas = [
        [90, 90, 75],  # 0: 1000-1200
        [90, 90, 75],  # 1: 1200-1400
        [90, 90, 75],  # 2: 1400-1600
        [90, 90, 75],  # 3: 1600-1800
        [90, 90, 75],  # 4: 1800-2000
        [90, 90, 75],  # 5: 2000-2200
        [90, 90, 75],  # 6: 2200-2400
        [90, 90, 75],  # 7: 2400-2600
        [90, 90, 60],  # 8: 2600-2800
        [90, 90, 50],  # 9: 2800-3000+
    ]
    quotas = [[max(1, int(round(v * args.scale))) for v in row] for row in base_quotas]
    counts = [[0, 0, 0] for _ in range(len(BRACKETS))]
    total_target = sum(sum(r) for r in quotas)

    tiers = discover_seed_players(rng, exclude_players)
    # Interleave seed queue so we hit every rating tier quickly
    queue = []
    max_len = max(len(tiers["super_gm"]), len(tiers["titled"]), len(tiers["club"]))
    for i in range(max_len):
        if i < len(tiers["super_gm"]):
            queue.append(tiers["super_gm"][i])
        if i < len(tiers["titled"]):
            queue.append(tiers["titled"][i])
        if i < len(tiers["club"]):
            queue.append(tiers["club"][i])
            if i + max_len < len(tiers["club"]):
                queue.append(tiers["club"][i + max_len])

    lock = threading.Lock()
    visited_players = set()
    used_players = set()
    seen_game_urls = set()
    est_turns = 0
    stop_flag = False
    t0 = time.time()
    snowball_by_bracket = [[] for _ in range(len(BRACKETS))]

    def all_done():
        for b in range(len(BRACKETS)):
            for tc in range(3):
                if counts[b][tc] < quotas[b][tc]:
                    return False
        return True

    def next_player():
        with lock:
            # Prioritize underrepresented brackets from snowball pool
            need_b = [b for b in range(len(BRACKETS)) if any(counts[b][tc] < quotas[b][tc] for tc in range(3))]
            rng.shuffle(need_b)
            for b in need_b:
                while snowball_by_bracket[b]:
                    cand = snowball_by_bracket[b].pop()
                    if cand not in visited_players and cand not in exclude_players:
                        visited_players.add(cand)
                        return cand
            while queue:
                cand = queue.pop(0)
                if cand not in visited_players and cand not in exclude_players:
                    visited_players.add(cand)
                    return cand
        return None

    out_f = open(args.out, "w", encoding="utf-8", buffering=1 << 20)
    last_log = [0.0]

    def process_player(username: str):
        nonlocal est_turns, stop_flag
        local_saved = []
        local_snowball = []
        # Cap games saved per player per bracket-tc to maintain high player diversity
        per_player_cap = 3 if args.mode == "unseen" else 12
        pp_counts = {}

        for ym in months:
            if stop_flag:
                break
            data = fetch_json(f"https://api.chess.com/pub/player/{username}/games/{ym}")
            if not data or "games" not in data:
                continue
            games = data["games"]
            rng.shuffle(games)
            for g in games:
                if stop_flag:
                    break
                if g.get("rules") != "chess" or not g.get("rated", False):
                    continue
                tc_name = g.get("time_class", "")
                if tc_name not in TC_MAP:
                    continue
                tc_cls = TC_MAP[tc_name]
                pgn = g.get("pgn")
                if not pgn or "SetUp" in pgn or "FEN" in pgn:
                    continue
                gurl = g.get("url", "")
                if not gurl:
                    continue

                w_info = g.get("white", {})
                b_info = g.get("black", {})
                wu = w_info.get("username", "").lower()
                bu = b_info.get("username", "").lower()
                if wu in exclude_players or bu in exclude_players:
                    continue
                try:
                    welo = int(w_info.get("rating", 0))
                    belo = int(b_info.get("rating", 0))
                except (TypeError, ValueError):
                    continue

                avg_elo = (welo + belo) // 2
                bi = elo_to_bracket(avg_elo)
                if bi < 0:
                    continue
                if abs(welo - belo) > (300 if bi >= 8 else 180):
                    continue

                # Queue opponent for snowball diversity even if we skip this game
                opp = b_info.get("username", "").lower() if w_info.get("username", "").lower() == username else w_info.get("username", "").lower()
                if opp and len(local_snowball) < 12:
                    local_snowball.append((bi, opp))

                with lock:
                    if counts[bi][tc_cls] >= quotas[bi][tc_cls]:
                        continue
                    if gurl in seen_game_urls:
                        continue

                key = (bi, tc_cls)
                if pp_counts.get(key, 0) >= per_player_cap:
                    continue

                res = result_code(w_info.get("result", ""), b_info.get("result", ""))
                if res < 0:
                    continue
                tc_parsed = parse_time_control(g.get("time_control", ""))
                if not tc_parsed:
                    continue
                base_t, inc_t = tc_parsed
                if base_t < 60:
                    continue

                moves, clks = parse_pgn_movetext(pgn)
                if len(moves) < 22 or len(moves) > 220:
                    continue
                clean_clks = [c if c >= 0 else base_t for c in clks]
                line = (
                    f"{bi}\t{tc_cls}\t{welo}\t{belo}\t{res}\t{base_t}\t{inc_t}\t"
                    f"{' '.join(moves)}\t{','.join(str(c) for c in clean_clks)}\n"
                )
                local_saved.append((bi, tc_cls, gurl, len(moves), w_info.get("username", "").lower(), b_info.get("username", "").lower(), line))
                pp_counts[key] = pp_counts.get(key, 0) + 1

        with lock:
            for bi_s, opp_u in local_snowball:
                if len(snowball_by_bracket[bi_s]) < 240 and opp_u not in visited_players and opp_u not in exclude_players:
                    snowball_by_bracket[bi_s].append(opp_u)

            for bi, tc_cls, gurl, nmoves, wu, bu, line in local_saved:
                if counts[bi][tc_cls] >= quotas[bi][tc_cls] or gurl in seen_game_urls:
                    continue
                seen_game_urls.add(gurl)
                out_f.write(line)
                counts[bi][tc_cls] += 1
                est_turns += max(0, nmoves - 2)
                if wu:
                    used_players.add(wu)
                if bu:
                    used_players.add(bu)

            now = time.time()
            tot = sum(sum(r) for r in counts)
            if (now - last_log[0] >= 5.0) or all_done():
                last_log[0] = now
                bt = [sum(counts[b][c] for b in range(len(BRACKETS))) for c in range(3)]
                br = [sum(counts[b]) for b in range(len(BRACKETS))]
                print(
                    f"[{args.mode.upper()} {now-t0:5.1f}s] saved={tot}/{total_target} estTurns={est_turns} "
                    f"players={len(visited_players)} tc(Bu/Bl/Ra)={bt} br={br}",
                    flush=True,
                )
            if all_done():
                stop_flag = True

    def worker_loop():
        while not stop_flag:
            if time.time() - t0 >= args.max_sec:
                return
            u = next_player()
            if u is None:
                time.sleep(0.15)
                if next_player() is None:
                    return
                continue
            process_player(u)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(worker_loop) for _ in range(args.workers)]
        for f in futs:
            f.result()

    out_f.close()

    tot = sum(sum(r) for r in counts)
    bt = [sum(counts[b][c] for b in range(len(BRACKETS))) for c in range(3)]
    br = [sum(counts[b]) for b in range(len(BRACKETS))]
    print(
        f"DONE [{args.mode.upper()}] in {time.time()-t0:.1f}s | saved={tot}/{total_target} "
        f"estTurns={est_turns} uniquePlayers={len(used_players)} tc(Bu/Bl/Ra)={bt} br={br}",
        flush=True,
    )

    if args.mode == "unseen":
        with open(HOLDOUT_PLAYERS_PATH, "w", encoding="utf-8") as hf:
            json.dump(
                {
                    "months": months,
                    "games": tot,
                    "estTurns": est_turns,
                    "byTimeControl": {"bullet": bt[0], "blitz": bt[1], "rapid": bt[2]},
                    "byBracket": br,
                    "players": sorted(used_players),
                },
                hf,
                indent=2,
            )
        print(f"Saved holdout manifest -> {HOLDOUT_PLAYERS_PATH}", flush=True)


if __name__ == "__main__":
    main()
