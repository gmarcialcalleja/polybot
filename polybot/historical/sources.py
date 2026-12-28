"""Public historical sources and a resumable, compressed local response cache."""

import gzip
import json
import logging
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock, local
from urllib.parse import urlsplit

import requests

from ..espn import CORE, SITE
from ..http import SourceError

LOG = logging.getLogger(__name__)
ROOT = Path(".cache/historical")


class Archive:
    """Cache final responses, refresh mutable indexes, and pace requests across workers."""

    def __init__(self, root=ROOT, interval=0.4):
        self.root = Path(root)
        self.interval = interval
        self.lock = Lock()
        self.next_request = 0.0
        self.sessions = local()

    def fetch(self, key, url, params=None, *, refresh=False):
        path = self.root / "raw" / (key + ".json.gz")
        if path.exists() and not refresh:
            return json.loads(gzip.decompress(path.read_bytes()))
        if not hasattr(self.sessions, "http"):
            self.sessions.http = requests.Session()
        for attempt in range(4):
            with self.lock:
                time.sleep(max(0, self.next_request - time.monotonic()))
                self.next_request = time.monotonic() + self.interval
            try:
                response = self.sessions.http.get(url, params=params, timeout=(8, 40))
                if response.status_code == 200:
                    data = response.json()
                    break
                if response.status_code not in (429, 500, 502, 503, 504):
                    raise SourceError(f"{key}: HTTP {response.status_code}")
                message = f"HTTP {response.status_code}"
                if response.status_code == 429:
                    wait = int(response.headers.get("Retry-After", "30"))
                    with self.lock:
                        self.next_request = max(self.next_request, time.monotonic() + wait)
            except (requests.RequestException, ValueError) as exc:
                message = str(exc)
            time.sleep(2 ** attempt)
        else:
            raise SourceError(f"{key}: {message}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(gzip.compress(response.content, compresslevel=3))
        os.replace(tmp.name, path)
        return data

    def schedule(self, season, kind, *, refresh=False):
        """ESPN uses the ending year, e.g. 2017 for 2016–17."""
        ids = []
        page = 1
        while True:
            data = self.fetch(f"schedule/{season}-{kind}-{page}",
                              f"{CORE}/seasons/{season}/types/{kind}/events",
                              {"limit": 1000, "page": page}, refresh=refresh)
            if not data["count"] and not data["items"]:
                return []
            if data["pageIndex"] != page:
                raise SourceError(f"Wrong schedule page for {season}/{kind}")
            ids.extend(urlsplit(item["$ref"]).path.rsplit("/", 1)[-1] for item in data["items"])
            if page == data["pageCount"]:
                break
            page += 1
        if len(ids) != data["count"] or len(set(ids)) != len(ids) or not all(i.isdigit() for i in ids):
            raise SourceError(f"Invalid schedule for {season}/{kind}")
        return ids

    def summary(self, game_id):
        key = f"espn/{game_id}"
        data = self.fetch(key, SITE + "/summary", {"event": game_id})
        status = data["header"]["competitions"][0]["status"]["type"]
        if not status["completed"]:
            # A future/postponed game must be fetched again when it finishes.
            (self.root / "raw" / (key + ".json.gz")).unlink(missing_ok=True)
        return data

    def download(self, game_ids):
        """Record independent failures; reruns reuse all successfully cached games."""
        errors = {}

        def get(game_id):
            try:
                self.summary(game_id)
            except (SourceError, OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                errors[game_id] = str(exc)
                LOG.warning("%s", exc)

        with ThreadPoolExecutor(max_workers=4) as pool:
            for number, _ in enumerate(pool.map(get, game_ids), 1):
                if number % 100 == 0:
                    LOG.info("Processed %s/%s summaries, %s errors", number, len(game_ids), len(errors))
        return errors
