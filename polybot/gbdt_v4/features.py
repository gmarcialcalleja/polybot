"""Point-in-time team availability and game context, independent of v3 artifacts."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import timedelta
from statistics import fmean

from ..gbdt.features import History, fixtures
from ..historical.context import KAGGLE, ROOT

LINES = ("spread", "abs_spread", "total", "team_implied_pts", "opponent_implied_pts")
INJURY = ("teammates_out", "out_minutes", "out_points", "out_usage", "out_unknown_history")
MISSING = float("nan")


def environment(line, home):
    if line is None:
        return (MISSING,) * len(LINES)
    spread, total, home_total, away_total = line
    if any(x is None for x in line):
        return (MISSING,) * len(LINES)
    if home:
        return spread, abs(spread), total, home_total, away_total
    return -spread, abs(spread), total, away_total, home_total


def latest_team_report(records, cutoff):
    """Replace the complete team report at each publication, including non-submissions."""
    eligible = [r for r in records if r[0] is not None and r[0].tzinfo is not None and r[0] < cutoff]
    if not eligible:
        return None
    latest = max(r[0] for r in eligible)
    snapshot = [r for r in eligible if r[0] == latest]
    if any(r[2] == "NOT SUBMITTED" for r in snapshot):
        return None
    return tuple((pid, name) for _, pid, status, name in snapshot if status == "Out")


def teammate_features(report, history, team, player_id):
    """Sum the last ten appearances of each absent teammate, excluding the subject."""
    if report is None:
        return (MISSING,) * len(INJURY)
    missing = 0
    minutes, points, usage = [], [], []
    teammates = {(pid, name if not pid else None) for pid, name in report if pid != player_id}
    for pid, _ in teammates:
        past = history.players.get(pid) if pid else None
        if not past or not past.appearances or past.appearances[-1][1].team != team:
            missing += 1
            continue
        recent = [row for _, row, _ in list(past.appearances)[-10:]]
        if any(r.minutes is None for r in recent):
            missing += 1
            continue
        minutes.append(fmean(r.minutes for r in recent))
        points.append(fmean(r.points for r in recent))
        usage.append(fmean(r.fga + .44 * r.fta + r.turnovers for r in recent))
    if teammates and not minutes:
        return len(teammates), MISSING, MISSING, MISSING, missing
    return len(teammates), sum(minutes), sum(points), sum(usage), missing


@dataclass
class Context:
    closing: dict
    timed: dict
    reports: dict

    @classmethod
    def load(cls, db, root=ROOT):
        # Keep the historical refresh's base tables independent of this experiment.
        db.read_parquet(str(root / "game_lines.parquet")).create_view("v4_lines")
        db.read_parquet(str(root / "availability.parquet")).create_view("v4_reports")
        closing = {gid: values for gid, *values in db.execute("""
            SELECT game_id, home_spread, total, home_implied, away_implied
            FROM v4_lines WHERE source=?
        """, [KAGGLE]).fetchall()}
        timed = {gid: values for gid, *values in db.execute("""
            SELECT game_id, home_spread, total, home_implied, away_implied
            FROM (SELECT * FROM v4_lines UNION ALL BY NAME SELECT * FROM game_lines) l
            JOIN games g USING(game_id)
            WHERE l.observed_at < g.tipoff_utc - INTERVAL '60 minutes'
              AND l.home_spread IS NOT NULL AND l.total IS NOT NULL
            QUALIFY row_number() OVER (PARTITION BY game_id ORDER BY l.observed_at DESC, l.source)=1
        """).fetchall()}
        reports = defaultdict(list)
        for gid, team, at, pid, status, name in db.execute("""
            SELECT a.game_id,a.team,a.source_at,a.player_id,a.status,a.player_name
            FROM v4_reports a JOIN games g USING(game_id)
            WHERE NOT postgame AND source_at < g.tipoff_utc - INTERVAL '60 minutes'
              AND observed_at < g.tipoff_utc - INTERVAL '60 minutes'
              AND source_at <= observed_at
            QUALIFY source_at=max(source_at) OVER (PARTITION BY a.game_id,a.team)
        """).fetchall():
            reports[gid, team].append((at, pid, status, name))
        return cls(closing, timed, reports)

    def for_game(self, game, history, player_id, team):
        reports = self.reports.get((game.game_id, team), ())
        latest = latest_team_report(reports, game.cutoff)
        return (environment(self.closing.get(game.game_id), team == game.home),
                environment(self.timed.get(game.game_id), team == game.home),
                teammate_features(latest, history, team, player_id))


def chronological(db, end):
    """Share the v3 availability clock and never release current-game statistics."""
    schedule = fixtures(db, end + timedelta(days=1))
    finals = iter(sorted(schedule, key=lambda item: item[0].available_at))
    next_final = next(finals, None)
    history = History()
    for game, _ in schedule:
        while next_final and next_final[0].available_at < game.cutoff:
            history.add(*next_final)
            next_final = next(finals, None)
        yield game, history
