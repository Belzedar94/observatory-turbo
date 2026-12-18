"""Local archive cache. A connection per thread, atomic multi-key commits, no pickle."""

from __future__ import annotations

import hashlib
import io
import json
import os
import sqlite3
import threading
import time
import uuid
import zlib
from contextlib import contextmanager
from pathlib import Path

DEFAULT_ROOT = Path(
    os.getenv("OBSERVATORY_TURBO_CACHE", str(Path.home() / ".cache" / "observatory_turbo"))
)


def key(*parts) -> str:
    """SHA-256 of a canonical request. Preserve order within ADQL and URL strings."""
    raw = json.dumps(parts, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


class Cache:
    """A shared WAL store and *per instance* counters, including failed attempts.

    TTL is in seconds. None means no expiry. max_age on reads can only shorten it.
    Reopen in each spawned process. Never put tokens or private URLs in receipts.
    """

    def __init__(self, root=DEFAULT_ROOT, *, enabled=True):
        self.root = Path(root)
        self.enabled = enabled
        self._local = threading.local()
        self._mutex = threading.Lock()
        self.reset_stats()
        self.root.mkdir(parents=True, exist_ok=True)
        for attempt in range(5):
            try:
                self.db.executescript("""
                    PRAGMA journal_mode=WAL;
                    CREATE TABLE IF NOT EXISTS blobs(
                        sha TEXT PRIMARY KEY, payload BLOB NOT NULL);
                    CREATE TABLE IF NOT EXISTS entries(
                        k TEXT PRIMARY KEY, sha TEXT NOT NULL, created REAL NOT NULL, expires REAL);
                    CREATE INDEX IF NOT EXISTS by_sha ON entries(sha);
                    CREATE TABLE IF NOT EXISTS leases(k TEXT PRIMARY KEY, owner TEXT, deadline REAL);
                    CREATE TABLE IF NOT EXISTS cooldowns(host TEXT PRIMARY KEY, deadline REAL);
                """)
                break
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc) or attempt == 4:
                    raise
                time.sleep(0.1 * (attempt + 1))

    @property
    def db(self):
        if getattr(self._local, "pid", None) != os.getpid():
            conn = sqlite3.connect(self.root / "archive.sqlite3", timeout=30, isolation_level=None)
            conn.execute("PRAGMA synchronous=NORMAL")
            self._local.db, self._local.pid = conn, os.getpid()
        return self._local.db

    def close(self):
        if getattr(self._local, "pid", None) == os.getpid():
            self.db.close()
            del self._local.pid

    def in_worker(self, fn, *args, **kwargs):
        """Release SQLite in its owning thread before a Windows pool exits."""
        try:
            return fn(*args, **kwargs)
        finally:
            self.close()

    def reset_stats(self):
        with self._mutex:
            self._counts = {
                "hits": 0,
                "misses": 0,
                "writes": 0,
                "http_calls": 0,
                "retries": 0,
                "calls_avoided": 0,
            }
            self._events = []

    def count(self, **increments):
        with self._mutex:
            for name, value in increments.items():
                self._counts[name] += value

    def record_request(self, request):
        with self._mutex:
            self._counts["http_calls"] += 1
            self._events.append((request.method, request.url.host))

    def stats(self):
        with self._mutex:
            d = dict(self._counts)
            d["requests"] = list(self._events)
        d["hit_rate"] = d["hits"] / max(1, d["hits"] + d["misses"])
        return d

    def get_many(self, keys, *, max_age=None):
        keys = list(dict.fromkeys(keys))
        now, found = time.time(), {}
        if self.enabled:
            for start in range(0, len(keys), 500):
                chunk = keys[start : start + 500]
                sql = f"""SELECT k,sha,payload,created,expires FROM entries JOIN blobs USING(sha)
                          WHERE k IN ({",".join("?" for _ in chunk)})"""
                for k, sha, buf, made, expires in self.db.execute(sql, chunk):
                    if (expires is not None and expires <= now) or (
                        max_age is not None and now - made >= max_age
                    ):
                        continue
                    data = zlib.decompress(buf)
                    if hashlib.sha256(data).hexdigest() != sha:
                        raise OSError(f"Cache integrity failure for {k}")
                    found[k] = data
        self.count(hits=len(found), misses=len(keys) - len(found))
        return found

    def get(self, k, *, max_age=None):
        return self.get_many([k], max_age=max_age).get(k)

    def put_many(self, values, ttl=86400):
        if not self.enabled or not values:
            return
        now = time.time()
        expires = None if ttl is None else now + ttl
        blobs, rows = {}, []
        for k, data in values.items():
            sha = hashlib.sha256(data).hexdigest()
            if sha not in blobs:
                blobs[sha] = zlib.compress(data, level=1)
            rows.append((k, sha, now, expires))
        db = self.db
        db.execute("BEGIN IMMEDIATE")
        try:
            db.executemany("INSERT OR IGNORE INTO blobs VALUES(?,?)", blobs.items())
            db.executemany("INSERT OR REPLACE INTO entries VALUES(?,?,?,?)", rows)
            db.commit()
        except BaseException:
            db.rollback()
            raise
        self.count(writes=len(rows))

    def put(self, k, data: bytes, ttl=86400):
        self.put_many({k: data}, ttl)

    def put_table(self, k, table, ttl=86400):
        import pyarrow as pa
        import pyarrow.parquet as pq

        buf = io.BytesIO()
        if not isinstance(table, pa.Table):
            table = pa.Table.from_pandas(table, preserve_index=False)
        pq.write_table(table, buf, compression="zstd")
        self.put(k, buf.getvalue(), ttl)

    def get_table(self, k, *, max_age=None):
        import pyarrow.parquet as pq

        data = self.get(k, max_age=max_age)
        return None if data is None else pq.read_table(io.BytesIO(data))

    def prune(self):
        """Explicit maintenance only on this cache's own tables."""
        self.db.execute("DELETE FROM entries WHERE expires<=?", (time.time(),))
        self.db.execute(
            "DELETE FROM blobs WHERE NOT EXISTS (SELECT 1 FROM entries WHERE entries.sha=blobs.sha)"
        )

    @contextmanager
    def lease(self, name, seconds=300):
        """Coalesce identical cold batches without keeping a write lock over HTTP."""
        owner = uuid.uuid4().hex
        end = time.monotonic() + seconds + 2
        while True:
            now = time.time()
            row = self.db.execute(
                """INSERT INTO leases VALUES(?,?,?) ON CONFLICT(k) DO UPDATE SET
                   owner=excluded.owner, deadline=excluded.deadline WHERE leases.deadline<=?""",
                (name, owner, now + seconds, now),
            )
            if row.rowcount:
                break
            if time.monotonic() > end:
                raise TimeoutError("Cache lease busy")
            time.sleep(0.06)
        try:
            yield
        finally:
            self.db.execute("DELETE FROM leases WHERE k=? AND owner=?", (name, owner))

    def cooldown(self, host, delay=None):
        if delay is not None:
            self.db.execute(
                """INSERT INTO cooldowns VALUES(?,?) ON CONFLICT(host) DO UPDATE SET
                deadline=max(deadline,excluded.deadline)""",
                (host, time.time() + delay),
            )
        row = self.db.execute("SELECT deadline FROM cooldowns WHERE host=?", (host,)).fetchone()
        return max(0.0, row[0] - time.time()) if row else 0.0


def as_cache(cache):
    return cache if isinstance(cache, Cache) else Cache(enabled=bool(cache))
