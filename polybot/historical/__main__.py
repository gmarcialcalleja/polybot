"""Build the offline historical dataset, optionally refreshing public source files."""

import argparse
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from . import exchanges, games, nba
from .sources import Archive, ROOT

TABLES = ("games", "player_games", "availability", "game_lines", "exchange_markets", "exchange_prices")
LOG = logging.getLogger(__name__)


def database():
    db = duckdb.connect()
    db.execute("SET TimeZone='UTC'")
    db.execute(Path(__file__).with_name("schema.sql").read_text(encoding="utf-8"))
    return db


def coverage(db, issues):
    columns = db.execute("""
        SELECT season, count(*) FILTER (WHERE season_type='regular') AS regular,
               count(*) FILTER (WHERE season_type='playoffs') AS playoffs,
               max(game_date) AS through, count(*) FILTER (WHERE NOT score_reconciled) AS mismatches,
               count(espn_game_id) AS espn_matches, count(completed_at) AS completion_times,
               count(*) FILTER (WHERE season_type='playoffs' AND playoff_round IS NULL) AS missing_rounds
        FROM games GROUP BY season ORDER BY season
    """)
    names = [col[0] for col in columns.description]
    seasons = {year: dict(zip(names[1:], row)) for year, *row in columns.fetchall()}
    for query in (
        """SELECT season, count(*) AS player_rows, count(*) FILTER (WHERE played) AS played,
           count(*) FILTER (WHERE played IS FALSE) AS dnp,
           count(*) FILTER (WHERE played IS NULL) AS unknown,
           count(*) FILTER (WHERE pts=0) AS played_zero,
           count(*) FILTER (WHERE played AND minutes IS NULL) AS missing_minutes
           FROM player_games GROUP BY season""",
        """SELECT season, count(DISTINCT game_id) AS line_games,
           count(DISTINCT game_id) FILTER (WHERE observed_at IS NOT NULL) AS timed_line_games
           FROM game_lines GROUP BY season""",
        """SELECT season, count(*) FILTER (WHERE NOT postgame) AS pregame_availability
           FROM availability GROUP BY season""",
        """SELECT season, count(*) AS markets, count(player_id) AS matched_players,
           count(yes_payout) AS settled, count(*) FILTER (WHERE opened_at < tipoff_utc) AS pregame_markets
           FROM exchange_markets JOIN games USING (season, game_id) GROUP BY season""",
        """SELECT season, count(*) AS price_rows, count(DISTINCT market_id) AS priced_markets
           FROM exchange_prices GROUP BY season""",
    ):
        result = db.execute(query)
        names = [col[0] for col in result.description]
        for year, *row in result.fetchall():
            seasons[year].update(zip(names[1:], row))
    return {"seasons": seasons, "issues": issues,
            "unreconciled_games": [g[0] for g in db.execute(
                "SELECT game_id FROM games WHERE NOT score_reconciled").fetchall()]}


def export(db, root, report):
    """Stage complete compressed partitions before replacing the requested seasons."""
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        staging = Path(tmp)
        for table in TABLES:
            for season in report["seasons"]:
                path = staging / table / f"season={season}" / "data.parquet"
                path.parent.mkdir(parents=True, exist_ok=True)
                partition = db.sql(f"SELECT * EXCLUDE (season) FROM {table} WHERE season={int(season)}")
                partition.write_parquet(str(path), compression="zstd")
        for path in staging.rglob("*.parquet"):
            target = root / path.relative_to(staging)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, target)
        (staging / "coverage.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        os.replace(staging / "coverage.json", root / "coverage.json")


def open_dataset(root=ROOT):
    db = duckdb.connect()
    db.execute("SET TimeZone='UTC'")
    for table in TABLES:
        path = (Path(root) / table / "season=*" / "data.parquet").as_posix().replace("'", "''")
        db.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{path}', hive_partitioning=true)")
    return db


def build(args):
    archive = Archive(args.root)
    seasons = args.seasons or range(2017, datetime.now(games.ET).year + 2)
    directory = nba.download(args.root, args.refresh)
    db = database()
    nba.load(db, directory, seasons)
    index = games.game_index(db)
    issues = {}
    if args.espn:
        for year in seasons:
            ids = [g for kind in (2, 3) for g in archive.schedule(year, kind, refresh=args.refresh)]
            issues.update(archive.download(ids))
    if not args.skip_espn:
        games.enrich(db, archive, seasons, index)
    if args.quotes or args.markets:
        players = games.players_by_game(db)
        if args.markets:
            issues.update(exchanges.load(db, archive, index, players, refresh=args.refresh,
                                         prices=args.prices, confirm=args.confirm_settlements))
        if args.quotes:
            games.snapshots(db, args.quotes, index, players)
    report = coverage(db, issues)
    if not report["seasons"]:
        raise ValueError("No games found for the requested seasons")
    export(db, args.root, report)
    LOG.info("Saved %d seasons to %s", len(report["seasons"]), args.root)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seasons", type=int, nargs="+", help="Season ending years, e.g. 2017 2026")
    parser.add_argument("--refresh", action="store_true", help="Refresh the source CSVs and selected indexes")
    parser.add_argument("--espn", action="store_true", help="Download missing ESPN summaries before building")
    parser.add_argument("--skip-espn", action="store_true", help="Skip optional ESPN enrichment")
    parser.add_argument("--markets", action="store_true", help="Import historical exchange contracts")
    parser.add_argument("--prices", choices=("none", "pilot", "all"), default="none")
    parser.add_argument("--quotes", type=Path, help="Local directory with live recorder JSONL files")
    parser.add_argument("--confirm-settlements", action="store_true", help="Check missing UMA results against CLOB winners")
    args = parser.parse_args()
    if args.prices != "none" or args.confirm_settlements:
        args.markets = True
    if args.espn and args.skip_espn:
        parser.error("--espn and --skip-espn are mutually exclusive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    report = build(args)
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
