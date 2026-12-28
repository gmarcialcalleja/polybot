"""Chronological features for a nominated player and matchup, before scheduled tipoff."""

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from statistics import mean, pstdev

from .. import challenger
from ..historical.games import ET
from ..http import SourceError
from ..stats import GameLog, PlayerStats

TRAIN_END = date(2021, 8, 1)
VALIDATION_START = date(2022, 8, 1)
HOLDOUT_START = date(2025, 8, 1)
LEAD = timedelta(minutes=60)
COLUMNS = (
    "appearances", "season_games", "rest_days", "back_to_back", "home", "playoffs",
    "team_changed", "games_in_7d", "pts_3", "pts_10", "pts_20", "pts_82",
    "pts_sd_20", "pts_ewma", "minutes_3", "minutes_10", "minutes_20", "minutes_sd_20",
    "minutes_change", "points_per_minute", "fga_10", "three_pa_10", "fta_10",
    "turnovers_10", "usage_per_minute", "opponent_games", "opponent_pts_adjustment",
    "opponent_allowed_10", "opponent_volume_10", "recent_play_rate", "missed_in_10",
    "days_since_team_game",
)
WEIGHTS = tuple(0.5 ** (i / 10) for i in range(20))


@dataclass(frozen=True)
class Fixture:
    game_id: str
    day: date
    tip: datetime
    season: int
    playoffs: bool
    home: str
    away: str
    end: datetime | None = None

    @property
    def cutoff(self):
        return self.tip - LEAD

    @property
    def available_at(self):
        # Date-only finals become eligible on the next Eastern calendar day.
        return self.end or datetime.combine(self.day + timedelta(days=1), time.min, ET)


@dataclass(frozen=True)
class Result:
    player_id: str
    team: str
    played: bool | None
    points: int | None
    minutes: float | None
    fga: int | None
    three_pa: int | None
    fta: int | None
    turnovers: int | None


@dataclass
class PlayerHistory:
    appearances: deque = field(default_factory=lambda: deque(maxlen=82))
    participation: deque = field(default_factory=lambda: deque(maxlen=10))


@dataclass(frozen=True)
class Example:
    game: Fixture
    player_id: str
    features: tuple
    played: bool | None
    points: int | None
    challenger_dist: dict | None = None


def benchmark(history, day):
    """Run the frozen challenger on prior regular-season games with its original eligibility checks."""
    logs = [GameLog(g.day, opponent, r.points, r.minutes) for g, r, opponent in history
            if not g.playoffs and r.minutes and r.minutes > 0]
    stats = PlayerStats("", 0, None, logs, "")
    # The published no-defense probability does not depend on the rank.
    try:
        return challenger.distribution(stats, day, 15.5)
    except SourceError:
        return None


class History:
    def __init__(self):
        self.players = defaultdict(PlayerHistory)
        self.teams = defaultdict(lambda: deque(maxlen=10))

    def add(self, game, roster):
        """Called only after the final is observable. Unknown participation never becomes a DNP."""
        scores = defaultdict(int)
        volume = defaultdict(float)
        for row in roster:
            if row.played is None:
                continue
            history = self.players[row.player_id]
            if game.season != 2022:
                history.participation.append(row.played)
            if row.played:
                opponent = game.away if row.team == game.home else game.home
                history.appearances.append((game, row, opponent))
                scores[row.team] += row.points
                volume[row.team] += row.fga + 0.44 * row.fta + row.turnovers
        for side, opponent in ((game.home, game.away), (game.away, game.home)):
            self.teams[side].append((game.day, scores[opponent], (volume[side] + volume[opponent]) / 2))

    def features(self, game, player_id, team):
        if team not in (game.home, game.away):
            raise ValueError("Player team is outside the matchup")
        opponent = game.away if team == game.home else game.home
        history = self.players[player_id]
        recent = history.appearances
        if len(recent) < 5:
            return None
        last = recent[-1]
        rest = (game.day - last[0].day).days
        points = [row.points for _, row, _ in recent]
        minutes = [row.minutes for _, row, _ in recent if row.minutes is not None]
        last_ten = [row for _, row, _ in list(recent)[-10:]]
        last_twenty = points[-20:]
        weighted = sum(p * w for p, w in zip(reversed(last_twenty), WEIGHTS)) / sum(WEIGHTS[:len(last_twenty)])
        avg = mean(last_twenty)
        m3, m10, m20 = (mean(minutes[-n:]) if minutes else float("nan") for n in (3, 10, 20))
        played = [row for _, row, _ in list(recent)[-20:] if row.minutes]
        total_minutes = sum(r.minutes for r in played)
        usage = sum(r.fga + .44 * r.fta + r.turnovers for r in played)
        matchups = [r.points for _, r, other in recent if other == opponent]
        defense = self.teams[opponent]
        team_games = self.teams[team]
        known = history.participation
        features = (
            len(recent), sum(g.season == game.season for g, _, _ in recent),
            min(rest, 30), rest == 1, team == game.home, game.playoffs, last[1].team != team,
            sum((game.day - g.day).days <= 7 for g, _, _ in recent),
            mean(points[-3:]), mean(points[-10:]), avg, mean(points),
            pstdev(last_twenty), weighted, m3, m10, m20, pstdev(minutes[-20:]) if minutes else float("nan"),
            m3 - m10, sum(r.points for r in played) / total_minutes if total_minutes else float("nan"),
            mean(r.fga for r in last_ten), mean(r.three_pa for r in last_ten),
            mean(r.fta for r in last_ten), mean(r.turnovers for r in last_ten),
            usage / total_minutes if total_minutes else float("nan"),
            len(matchups), (sum(matchups) - len(matchups) * avg) / (len(matchups) + 10),
            mean(x[1] for x in defense) if defense else float("nan"),
            mean(x[2] for x in defense) if defense else float("nan"),
            sum(known) / len(known) if known else float("nan"), len(known) - sum(known),
            min(30, (game.day - team_games[-1][0]).days) if team_games else float("nan"),
        )
        return features


def fixtures(db, before, cutoff=None):
    """Restrict both labels and historical inputs before reading the held-out season."""
    rows = db.execute("""
        SELECT g.game_id, g.game_date, g.tipoff_utc, g.season, g.season_type, g.home, g.away,
               g.completed_at, p.player_id, p.team, p.played, p.pts, p.minutes, p.fga, p.three_pa,
               p.fta, p.turnovers
        FROM games g JOIN player_games p USING (game_id)
        WHERE g.score_reconciled AND g.game_date < ? AND (? IS NULL OR g.tipoff_utc < ?)
        ORDER BY g.tipoff_utc, g.game_id, p.player_id
    """, [before, cutoff, cutoff]).fetchall()
    games = {}
    for game_id, day, start, year, kind, home, away, end, *player in rows:
        if game_id not in games:
            games[game_id] = (Fixture(game_id, day, start, year, kind == "playoffs", home, away, end), [])
        games[game_id][1].append(Result(*player))
    return list(games.values())


def examples(db, before=HOLDOUT_START):
    """Evaluate all nominated players before releasing the target game's box score."""
    if before > HOLDOUT_START:
        raise ValueError("Exchange-era labels are reserved for final evaluation")
    schedule = fixtures(db, before)
    finals = iter(sorted(schedule, key=lambda batch: batch[0].available_at))
    next_final = next(finals, None)
    history = History()
    for game, roster in schedule:
        while next_final and next_final[0].available_at < game.cutoff:
            history.add(*next_final)
            next_final = next(finals, None)
        for row in roster:
            values = history.features(game, row.player_id, row.team)
            if values is None or row.played is None:
                continue
            dist = None
            if row.played and game.day >= VALIDATION_START:
                dist = benchmark(history.players[row.player_id].appearances, game.day)
            yield Example(game, row.player_id, values, row.played, row.points, dist)
