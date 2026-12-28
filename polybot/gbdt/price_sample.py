"""Fetch a deterministic pregame sample before inspecting outcomes or quoted prices."""

import logging
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from .. import kalshi
from ..historical.__main__ import open_dataset
from ..historical.exchanges import POLY_HISTORY
from ..historical.sources import Archive
from ..http import SourceError

LOG = logging.getLogger(__name__)


def plan(db):
    # One contract per venue/day in the older archive, one Kalshi batch per recent day.
    # The sample is independent of player results, market prices and model forecasts.
    groups = defaultdict(list)
    for venue, mid, token, day, start in db.execute("""
        SELECT m.venue, market_id, over_token, game_date, tipoff_utc
        FROM exchange_markets m JOIN games g USING (game_id)
        WHERE opened_at < tipoff_utc - INTERVAL '60 minutes' AND player_id IS NOT NULL
          AND g.score_reconciled
        ORDER BY game_date, m.venue, hash(market_id)
    """).fetchall():
        groups[day, venue].append((mid, token, int(start.timestamp())))
    for (day, venue), rows in groups.items():
        if venue == "Polymarket":
            mid, token, start = rows[0]
            yield f"poly/{mid}", POLY_HISTORY, {"token_id": token, "start": start - 86400,
                                                 "end": start - 1}
        elif day.isoformat() < "2026-11-17":
            mid, _, start = rows[0]
            yield f"kalshi/{mid}", f"{kalshi.BASE}/historical/markets/{mid}/candlesticks", {
                "start_ts": start - 90 * 60, "end_ts": start - 1, "period_interval": 1}
        else:
            first = rows[0][2]
            same_tip = [mid for mid, _, start in rows if start == first][:40]
            yield f"batch/{day}", f"{kalshi.BASE}/markets/candlesticks", {
                "market_tickers": ",".join(same_tip), "start_ts": first - 90 * 60,
                "end_ts": first - 1, "period_interval": 1}


def fetch(archive, requests):
    def get(request):
        key, url, params = request
        try:
            archive.fetch("evaluation/" + key, url, params)
            return key.split("/")[0]
        except (SourceError, ValueError, OSError) as exc:
            if key.startswith("kalshi/") and "HTTP 404" in str(exc):
                try:
                    archive.fetch("evaluation/" + key, url.replace("/historical/markets/", "/markets/"), params)
                    return "kalshi"
                except (SourceError, ValueError, OSError) as fallback:
                    exc = fallback
            LOG.warning("%s: %s", key, exc)
            return "error"

    with ThreadPoolExecutor(max_workers=4) as pool:
        counts = Counter()
        for number, result in enumerate(pool.map(get, requests), 1):
            counts[result] += 1
            if number % 50 == 0:
                LOG.info("Fetched %d/%d price requests", number, len(requests))
    return counts


def main():
    logging.basicConfig(level=logging.INFO)
    with open_dataset() as db:
        requests = list(plan(db))
    print(fetch(Archive(), requests))


if __name__ == "__main__":
    main()
