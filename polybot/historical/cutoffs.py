"""As-of queries for training. Keep labels and retrospective data out of inputs."""

from datetime import timedelta

from .games import ET


def cutoff(db, game_id, minutes=60):
    if minutes < 0:
        raise ValueError("negative forecast lead")
    record = db.execute("SELECT tipoff_utc FROM games WHERE game_id=?", [game_id]).fetchone()
    if record is None:
        raise KeyError(game_id)
    return record[0] - timedelta(minutes=minutes)


def history(db, game_id, player_id, minutes=60):
    """Use final buzzer timestamps if known, otherwise only earlier Eastern dates."""
    at = cutoff(db, game_id, minutes)
    return db.execute("""
        SELECT p.game_id, p.team, p.opponent, g.season_type, p.minutes, p.pts, p.fga,
               p.three_pa, p.fta, p.turnovers, p.reb, p.ast, p.stl, p.blk, p.pf
        FROM player_games p JOIN games g USING (game_id)
        WHERE p.player_id=? AND p.played AND g.score_reconciled
          AND g.tipoff_utc < ?
          AND (g.completed_at < ? OR (g.completed_at IS NULL AND g.game_date < ?))
        ORDER BY g.tipoff_utc, p.game_id
    """, [player_id, at, at, at.astimezone(ET).date()]).fetchall()


def context(db, game_id, minutes=60):
    """Use the observation time, not a retrospective label or a later injury update."""
    at = cutoff(db, game_id, minutes)
    return {
        "lines": db.execute("""
            SELECT home_spread, total, home_implied, away_implied, observed_at
            FROM game_lines WHERE game_id=? AND observed_at < ?
            ORDER BY observed_at DESC
        """, [game_id, at]).fetchall(),
        "availability": db.execute("""
            SELECT player_id, status, source_at, observed_at
            FROM availability WHERE game_id=? AND NOT postgame
              AND observed_at < ? AND (source_at IS NULL OR source_at <= observed_at)
            ORDER BY observed_at DESC
        """, [game_id, at]).fetchall(),
        "prices": db.execute("""
            SELECT m.venue, m.market_id, m.player_id, m.threshold, p.side, p.bid, p.ask,
                   p.price, p.depth_usd, p.observed_at
            FROM exchange_prices p JOIN exchange_markets m USING (venue, market_id)
            WHERE m.game_id=? AND m.opened_at < ? AND p.observed_at < ?
            ORDER BY p.observed_at DESC
        """, [game_id, at, at]).fetchall(),
    }


def date_splits(db, train_end, validation_end):
    """Whole Eastern game days, including all lines of every game."""
    if validation_end <= train_end:
        raise ValueError("validation must follow training")
    return db.execute("""
        SELECT game_id, CASE WHEN game_date < ? THEN 'train'
                             WHEN game_date < ? THEN 'validation'
                             ELSE 'test' END AS split
        FROM games WHERE score_reconciled ORDER BY game_date, game_id
    """, [train_end, validation_end]).fetchall()
