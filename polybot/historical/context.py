"""Read-only NBA context imports, stored alongside the v4 experiment."""

import argparse
import csv
import io
import json
import math
import os
import tempfile
import zipfile
from pathlib import Path

import requests

from ..stats import team
from .__main__ import open_dataset
from .games import game_line

ROOT = Path(".cache/gbdt_v4")
LINES = "https://www.kaggle.com/api/v1/datasets/download/cviaxmiwnptr/nba-betting-data-october-2007-to-june-2024"
INJURIES = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/nba_stats_injury_report"
ODDS_API = "https://raw.githubusercontent.com/sportsdataverse/hoopR-nba-data/main/nba/betting_lines/closing_lines_odds_api.parquet"
NBA_REPORT = "NBA official injury report / SportsDataverse"
KAGGLE = "Kaggle / cviaxmiwnptr"
SEASONS = tuple(range(2017, 2028))


def download(path, url):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(url, timeout=(10, 60))
        response.raise_for_status()
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(response.content)
        os.replace(tmp.name, path)
    return path


def code(name):
    return {"UTAH": "UTA", "WSH": "WAS"}.get(name.upper(), team(name))


def closing_line(row, index):
    """Require an ordered matchup. Never infer timing or a favorite from the score."""
    key = (int(row["season"]), row["date"], code(row["home"]), code(row["away"]))
    game_id = index.get(key)
    if game_id is None or row["whos_favored"] not in ("home", "away"):
        return None
    try:
        spread, total = float(row["spread"]), float(row["total"])
    except (ValueError, TypeError):
        return None
    if not math.isfinite(spread) or not 0 <= spread < 60 or not 100 < total < 400:
        return None
    home_spread = -spread if row["whos_favored"] == "home" else spread
    return game_line(key[0], game_id, KAGGLE, "nba_2008-2026.csv", "close", home_spread, total)


def load_lines(db, raw, seasons):
    index = {(year, str(day), home, away): gid for year, day, home, away, gid in
             db.execute("SELECT season, game_date, home, away, game_id FROM games").fetchall()}
    candidates = {}
    duplicates = set()
    with zipfile.ZipFile(download(raw / "odds.zip", LINES)) as archive:
        with archive.open("nba_2008-2026.csv") as stream:
            for row in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")):
                if int(row["season"]) not in seasons:
                    continue
                line = closing_line(row, index)
                if line:
                    if line[1] in candidates and candidates[line[1]] != line:
                        duplicates.add(line[1])
                    candidates[line[1]] = line
    with tempfile.TemporaryDirectory(dir=raw) as directory:
        path = Path(directory) / "lines.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows(line for gid, line in candidates.items() if gid not in duplicates)
        db.execute("COPY context_lines FROM ? (FORMAT CSV, HEADER FALSE)", [str(path)])
    # This source supplies both a timestamp and the ESPN event ID. Do not
    # silently equate a closing label with a 60-minute observation.
    path = download(raw / "closing.parquet", ODDS_API)
    db.execute("""
        INSERT INTO context_lines
        SELECT g.season, g.game_id, 'SportsDataverse / The Odds API', 'consensus',
               'close', o.home_point, o.over_under,
               (o.over_under - o.home_point)/2, (o.over_under + o.home_point)/2,
               o.snapshot::TIMESTAMPTZ
        FROM read_parquet(?) o JOIN games g ON g.espn_game_id=o.game_id::VARCHAR
        WHERE g.season IN (SELECT unnest(?::INTEGER[])) AND o.match_method='exact'
          AND o.home_point IS NOT NULL AND o.over_under IS NOT NULL
          AND o.snapshot::TIMESTAMPTZ < g.tipoff_utc
          AND (o.commence_time::TIMESTAMPTZ AT TIME ZONE 'America/New_York')::DATE=g.game_date
    """, [str(path), list(seasons)])
    return len(duplicates)


def load_reports(db, raw, seasons):
    """The source records PDF publication times as Eastern wall-clock timestamps."""
    files = [str(download(raw / f"injury_report_{year}.parquet",
                          f"{INJURIES}/injury_report_{year}.parquet"))
             for year in seasons if 2019 <= year <= 2027]
    if not files:
        return
    db.execute("""
        CREATE TEMP TABLE raw_reports AS
        SELECT g.season, g.game_id, a.person_id::VARCHAR AS player_id,
               CASE WHEN a.team_id::VARCHAR=g.home_id THEN g.home ELSE g.away END AS team,
               a.current_status AS status, a.reason, a.report_player_name AS player_name,
               a.report_datetime AT TIME ZONE 'America/New_York' AS published,
               g.tipoff_utc - INTERVAL '60 minutes' AS cutoff
        FROM read_parquet(?) a JOIN games g ON a.game_id=g.game_id AND a.season=g.season
        WHERE a.game_date=g.game_date AND a.team_id::VARCHAR IN (g.home_id,g.away_id)
          AND a.report_datetime IS NOT NULL
          AND (a.report_datetime AT TIME ZONE 'America/New_York') AT TIME ZONE 'America/New_York'
              = a.report_datetime
    """, [files])
    db.execute("""
        INSERT INTO context_availability
        SELECT DISTINCT season,game_id,player_id,team,
               CASE WHEN reason='NOT YET SUBMITTED' THEN 'NOT SUBMITTED' ELSE status END,
               reason, ?, published, published, FALSE, player_name
        FROM raw_reports WHERE published < cutoff
          AND (reason='NOT YET SUBMITTED' OR status IN ('Available','Probable','Questionable','Doubtful','Out'))
    """, [NBA_REPORT])


def coverage(db, seasons):
    report = {}
    for year in seasons:
        games, lines, timed, reports, available = db.execute("""
            SELECT count(*), count(*) FILTER (WHERE g.game_id IN
                (SELECT game_id FROM context_lines WHERE source=?)),
                count(*) FILTER (WHERE g.game_id IN
                (SELECT game_id FROM context_lines WHERE observed_at < g.tipoff_utc - INTERVAL '60 minutes')),
                count(*) FILTER (WHERE g.game_id IN
                (SELECT game_id FROM context_availability WHERE status <> 'NOT SUBMITTED')),
                count(*) FILTER (WHERE g.game_id IN
                (SELECT game_id FROM context_availability WHERE player_id IS NOT NULL))
            FROM games g WHERE g.season=?
        """, [KAGGLE, year]).fetchone()
        report[year] = {"games": games, "closing_lines": lines, "line_match_rate": lines / games if games and year <= 2026 else None,
                        "timed_lines": timed, "injury_reports": reports, "matched_player_reports": available}
    return report


def build(db, root=ROOT, seasons=SEASONS):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    db.execute("CREATE TEMP TABLE context_lines AS SELECT season, * EXCLUDE (season) FROM game_lines WHERE FALSE")
    db.execute("CREATE TEMP TABLE context_availability AS SELECT season, * EXCLUDE (season), NULL::VARCHAR AS player_name FROM availability WHERE FALSE")
    conflicts = load_lines(db, root / "raw", seasons)
    load_reports(db, root / "raw", seasons)
    report = {"seasons": coverage(db, seasons), "conflicting_lines": conflicts}
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        for name, table in (("game_lines", "context_lines"), ("availability", "context_availability")):
            db.table(table).write_parquet(str(stage / (name + ".parquet")), compression="zstd")
        (stage / "coverage.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        for file in stage.iterdir():
            file.replace(root / file.name)
    return report


def open_context(root=ROOT):
    """Expose the base and additional records together in the canonical historical views."""
    db = open_dataset()
    for name in ("game_lines", "availability"):
        db.execute(f"ALTER VIEW {name} RENAME TO original_{name}")
        db.read_parquet(str(Path(root) / (name + ".parquet"))).create_view("imported_" + name)
        db.execute(f"CREATE VIEW {name} AS SELECT * FROM original_{name} UNION ALL BY NAME SELECT * FROM imported_{name}")
    return db


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seasons", nargs="+", type=int, default=SEASONS)
    args = parser.parse_args()
    with open_dataset() as db:
        print(json.dumps(build(db, args.root, args.seasons), indent=2))


if __name__ == "__main__":
    main()
