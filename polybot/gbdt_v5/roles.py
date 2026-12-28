"""Features from completed games and the last eligible NBA team submission."""

from collections import Counter
from statistics import fmean

from ..gbdt.features import History
from ..gbdt_v4.features import MISSING

BUCKETS = ("same_position", "high_minutes", "bench")
STATUS = ("Probable", "Questionable", "Available", "Doubtful", "Out")
COLUMNS = (
    "games_since_appearance", "missed_streak", "return_game_1_or_2",
    "position_known", "out_unknown_position", "out_unknown_minutes",
    *(f"own_{name.lower()}" for name in ("Probable", "Questionable", "Active", "Doubtful", "Out", "Unknown")),
    *(f"{bucket}_out_{stat}" for bucket in BUCKETS for stat in ("count", "minutes", "points", "usage")),
)


def snapshot(records, cutoff):
    """A later submission replaces the entire earlier list, including explicit non-submissions."""
    eligible = [r for r in records if r[0] is not None and r[0].tzinfo is not None and r[0] < cutoff]
    if not eligible:
        return None
    last = max(r[0] for r in eligible)
    rows = [r for r in eligible if r[0] == last]
    if any(r[2] == "NOT SUBMITTED" for r in rows):
        return None
    return rows


def rust(current, appearances):
    """Use team-game ordinals within one team and season. Do not count offseasons or trades."""
    if not appearances:
        return (MISSING,) * 3
    elapsed = current - appearances[-1]
    missed = elapsed - 1
    second = len(appearances) >= 2 and appearances[-1] - appearances[-2] >= 4
    return elapsed, missed, int(missed >= 3 or (missed == 0 and second))


class Roles(History):
    def __init__(self, starts):
        super().__init__()
        self.starts = starts
        self.position = {}
        self.team_games = Counter()
        self.last_games = {}

    def add(self, game, roster):
        super().add(game, roster)
        for team in (game.home, game.away):
            self.team_games[game.season, team] += 1
        for row in roster:
            if not row.played:
                continue
            pid = row.player_id
            pos = self.starts.get((game.game_id, pid))
            if pos:
                self.position[pid] = pos
            key = game.season, row.team
            previous = self.last_games.get(pid)
            games = previous[1][-1:] if previous and previous[0] == key else []
            self.last_games[pid] = key, games + [self.team_games[key]]

    def features_at(self, game, player, team, reports):
        key = game.season, team
        prior = self.last_games.get(player)
        games = prior[1] if prior and prior[0] == key else []
        flags = rust(self.team_games[key] + 1, games)
        pos = self.position.get(player)
        rows = snapshot(reports, game.cutoff)
        own = {status for _, pid, status, _ in rows or () if pid == player}
        status = next(iter(own)) if len(own) == 1 else None
        indicators = tuple(int(status == name) for name in STATUS) + (int(status not in STATUS),)
        if rows is None:
            return (*flags, int(bool(pos)), MISSING, MISSING, *indicators, *((MISSING,) * 12))

        absent = {(pid, None if pid else name) for _, pid, status, name in rows
                  if status == "Out" and pid != player}
        buckets = {name: [0, 0., 0., 0.] for name in BUCKETS}
        unknown_pos = unknown_minutes = 0
        for pid, _ in sorted(absent, key=lambda item: (item[0] or "", item[1] or "")):
            past = self.players.get(pid)
            recent = list(past.appearances)[-10:] if past else []
            if recent and recent[-1][1].team != team:
                recent = []
            other = self.position.get(pid) if recent else None
            unknown_pos += int(other is None)
            matched = pos is not None and other == pos
            if matched:
                buckets["same_position"][0] += 1
            if not recent or any(r.minutes is None for _, r, _ in recent):
                unknown_minutes += 1
                continue
            stats = [r for _, r, _ in recent]
            minutes = fmean(r.minutes for r in stats)
            points = fmean(r.points for r in stats)
            usage = fmean(r.fga + .44 * r.fta + r.turnovers for r in stats)
            role = "high_minutes" if minutes >= 28 else "bench"
            buckets[role][0] += 1
            for bucket in ([role, "same_position"] if matched else [role]):
                for index, value in enumerate((minutes, points, usage), 1):
                    buckets[bucket][index] += value
        if not pos:
            buckets["same_position"] = [MISSING] * 4
        return (*flags, int(bool(pos)), unknown_pos, unknown_minutes, *indicators,
                *(value for name in BUCKETS for value in buckets[name]))
