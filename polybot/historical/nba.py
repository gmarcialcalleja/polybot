"""NBA game IDs and player totals from Eoin Moore's public historical CSVs."""

import os
import tempfile
from pathlib import Path

import requests

BASE = "https://www.kaggle.com/api/v1/datasets/download/eoinamoore/historical-nba-data-and-player-box-scores"
FILES = ("Games.csv", "PlayerStatistics.csv")
# NBA franchise IDs 1610612737 through 1610612766 in ID order.
TEAMS = ("ATL BOS CLE NOP CHI DAL DEN GSW HOU LAC LAL MIA MIL MIN BKN NYK ORL IND "
         "PHI PHX POR SAC SAS OKC TOR UTA MEM WAS DET CHA").split()


def download(root, refresh=False):
    directory = Path(root) / "raw" / "nba"
    directory.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = directory / name
        if path.exists() and not refresh:
            continue
        with requests.get(f"{BASE}/{name}", stream=True, timeout=(10, 90)) as response:
            response.raise_for_status()
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as out:
                for chunk in response.iter_content(1024 * 1024):
                    out.write(chunk)
            os.replace(out.name, path)
    return directory


def load(db, directory, seasons):
    """Use the NBA season code, including the 2020 restart and 2024 Cup group games."""
    db.execute("CREATE TEMP TABLE teams(id VARCHAR PRIMARY KEY, code VARCHAR)")
    db.executemany("INSERT INTO teams VALUES (?, ?)", list(enumerate(TEAMS, 1610612737)))
    db.execute("""
        CREATE TEMP TABLE schedule AS
        SELECT *, 2001 + substr(gameId, 2, 2)::INT AS season
        FROM read_csv(?, all_varchar=true, header=true)
        WHERE length(gameId)=8 AND substr(gameId, 1, 1) IN ('2','4')
          AND gameType IN ('Regular Season', 'NBA Emirates Cup', 'Playoffs')
          AND season IN (SELECT unnest(?::INTEGER[]))
          AND gameDateTimeEst >= '2016-10-01'
    """, [str(directory / FILES[0]), list(seasons)])
    db.execute("""
        INSERT INTO games (season, game_id, game_date, tipoff_utc, season_type,
                           home_id, away_id, home, away, home_pts, away_pts,
                           venue, playoff_round, series_game)
        SELECT season, lpad(gameId, 10, '0'), gameDateTimeEst::DATE,
               gameDateTimeEst::TIMESTAMP AT TIME ZONE 'America/New_York',
               CASE WHEN gameType='Playoffs' THEN 'playoffs' ELSE 'regular' END,
               hometeamId, awayteamId, h.code, a.code, homeScore::INT, awayScore::INT,
               arenaName, CASE WHEN gameType='Playoffs' THEN gameLabel END,
               CASE WHEN gameType='Playoffs' THEN regexp_extract(seriesGameNumber, '[0-9]+')::INT END
        FROM schedule s
        LEFT JOIN teams h ON h.id=s.hometeamId LEFT JOIN teams a ON a.id=s.awayteamId
    """)
    db.execute("""
        CREATE TEMP TABLE box AS
        SELECT g.season, g.game_id, p.personId AS player_id,
               concat_ws(' ', p.firstName, p.lastName) AS player,
               CASE WHEN p.playerteamName=s.hometeamName THEN g.home_id
                    WHEN p.playerteamName=s.awayteamName THEN g.away_id END AS team_id,
               p.playerteamId AS reported_team_id, p.home::BOOLEAN AS reported_home,
               p.numMinutes::DOUBLE AS minutes, p.comment AS reason,
               p.points::INT AS pts, p.fieldGoalsAttempted::INT AS fga,
               p.threePointersAttempted::INT AS three_pa, p.freeThrowsAttempted::INT AS fta,
               p.turnovers::INT AS turnovers, p.reboundsTotal::INT AS reb,
               p.assists::INT AS ast, p.steals::INT AS stl, p.blocks::INT AS blk,
               p.foulsPersonal::INT AS pf
        FROM read_csv(?, all_varchar=true, header=true) p
        JOIN schedule s ON s.gameId=p.gameId
        JOIN games g ON g.game_id=lpad(s.gameId, 10, '0')
    """, [str(directory / FILES[1])])
    bad = db.execute("""
        SELECT b.game_id, b.player_id FROM box b JOIN games g USING (game_id)
        WHERE b.team_id IS NULL OR b.reported_team_id <> b.team_id
           OR b.reported_home <> (b.team_id=g.home_id)
           OR b.minutes < 0 OR b.pts < 0 OR b.three_pa > b.fga
        LIMIT 1
    """).fetchone()
    if bad:
        raise ValueError(f"Inconsistent box score: {bad}")
    db.execute("""
        CREATE TEMP TABLE classified AS
        SELECT b.*, CASE
            WHEN minutes > 0 OR pts+fga+fta+turnovers+reb+ast+stl+blk+pf > 0 THEN TRUE
            WHEN reason IS NOT NULL THEN FALSE
            ELSE NULL END AS played
        FROM box b
    """)
    db.execute("""
        INSERT INTO player_games
        SELECT b.season, b.game_id, b.player_id, b.player, b.team_id,
               CASE WHEN b.team_id=g.home_id THEN g.home ELSE g.away END,
               CASE WHEN b.team_id=g.home_id THEN g.away ELSE g.home END,
               b.team_id=g.home_id, b.played,
               CASE WHEN b.played THEN b.minutes END, CASE WHEN b.played THEN b.pts END,
               CASE WHEN b.played THEN b.fga END, CASE WHEN b.played THEN b.three_pa END,
               CASE WHEN b.played THEN b.fta END, CASE WHEN b.played THEN b.turnovers END,
               CASE WHEN b.played THEN b.reb END, CASE WHEN b.played THEN b.ast END,
               CASE WHEN b.played THEN b.stl END, CASE WHEN b.played THEN b.blk END,
               CASE WHEN b.played THEN b.pf END, NULL
        FROM classified b JOIN games g USING (game_id)
    """)
    db.execute("""
        INSERT INTO availability
        SELECT p.season, p.game_id, p.player_id, p.team,
               CASE WHEN p.played IS FALSE THEN 'DNP' ELSE 'unknown' END,
               b.reason, 'NBA box score', NULL, NULL, TRUE
        FROM player_games p JOIN classified b USING (game_id, player_id)
        WHERE p.played IS NOT TRUE
    """)
    db.execute("""
        UPDATE games g SET score_reconciled=coalesce(
            s.home_pts=g.home_pts AND s.away_pts=g.away_pts, FALSE)
        FROM (
            SELECT game_id, sum(pts) FILTER (WHERE home) AS home_pts,
                   sum(pts) FILTER (WHERE NOT home) AS away_pts
            FROM player_games GROUP BY game_id
        ) s WHERE g.game_id=s.game_id
    """)
    missing = db.execute("""
        SELECT game_id FROM games WHERE game_id NOT IN (SELECT game_id FROM player_games)
        LIMIT 1
    """).fetchone()
    if missing:
        raise ValueError(f"Missing box score for {missing[0]}")
