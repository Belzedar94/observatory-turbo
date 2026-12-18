"""HTTP policy common to synchronous TAP, literature and async downloads."""

from __future__ import annotations

import asyncio
import os
import random
import time
from contextlib import nullcontext
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

import httpx

from .cache import as_cache, key

HEADERS = {
    "User-Agent": os.getenv(
        "OBSERVATORY_TURBO_USER_AGENT",
        "observatory-turbo/0.1.0 (https://github.com/Belzedar94/observatory-turbo)",
    )
}
TRANSIENT = {408, 425, 429, 500, 502, 503, 504}


def _delay(response, attempt):
    delay = 0.6 * 2**attempt + random.random() / 4
    if response is not None and (v := response.headers.get("retry-after")):
        try:
            delay = max(delay, float(v))
        except ValueError:
            try:
                delay = max(delay, parsedate_to_datetime(v).timestamp() - time.time())
            except (TypeError, ValueError, OverflowError):
                pass
    return delay


def _check(response):
    response.raise_for_status()
    if response.status_code != 200 or not response.content:
        raise ValueError(f"Empty or incomplete response (HTTP {response.status_code})")
    return response


def _defer(cache, host, response, attempt):
    delay = _delay(response, attempt)
    if response is not None and (response.status_code == 429 or "retry-after" in response.headers):
        delay = cache.cooldown(host, delay)
    return delay


def client(cache):
    return httpx.Client(
        http2=True,
        headers=HEADERS,
        follow_redirects=True,
        event_hooks={"request": [cache.record_request]},
    )


def request(session, cache, method, url, *, retries=2, timeout=45, **kwargs):
    host = urlsplit(url).hostname
    arxiv = host == "export.arxiv.org"
    with cache.lease("arxiv-api") if arxiv else nullcontext():
        for attempt in range(retries + 1):
            wait = cache.cooldown(host)
            if wait > timeout:
                raise TimeoutError(f"{host} in cooldown for {wait:.1f}s")
            time.sleep(wait)
            response = None
            try:
                response = session.request(method, url, timeout=timeout, **kwargs)
            except httpx.TransportError:
                if attempt >= retries:
                    raise
            finally:
                if arxiv:
                    cache.cooldown(host, 3.1)
            if response is not None and response.status_code not in TRANSIENT:
                return _check(response)
            delay = _defer(cache, host, response, attempt)
            if attempt >= retries or delay > timeout:
                return _check(response) if response is not None else _timeout(host)
            cache.count(retries=1)
            time.sleep(delay)
    raise ValueError("retries must be non-negative")


def _timeout(host):
    raise TimeoutError(f"{host} exceeds retry budget")


async def async_fetch_urls(
    urls, max_concurrency=16, cache=True, *, ttl=86400, per_host=4, retries=3, timeout=60, validate=None
):
    """Return bytes in input order. Public GETs only. validate(url, bytes) must raise on error.

    Deduplicate URLs within a batch. Throttle per origin and share Retry-After across workers.
    Large products should be streamed separately; this API returns all bytes in memory.
    """
    if min(max_concurrency, per_host) < 1 or retries < 0:
        raise ValueError("Invalid concurrency or retry count")
    urls = list(urls)
    c = as_cache(cache)
    unique = list(dict.fromkeys(urls))
    keys = {u: key("url-v1", u) for u in unique}
    c.count(calls_avoided=len(urls) - len(unique))
    cached = await asyncio.to_thread(c.in_worker, c.get_many, keys.values(), max_age=ttl)
    values = {u: cached[k] for u, k in keys.items() if k in cached}
    if validate:
        for u, data in values.items():
            validate(u, data)
    c.count(calls_avoided=len(values))
    pending = [u for u in unique if u not in values]
    if not pending:
        return [values[u] for u in urls]
    sem = asyncio.Semaphore(max_concurrency)
    gates = {}

    async def record(req):
        c.record_request(req)

    async def get(url):
        host = urlsplit(url).hostname
        if host == "export.arxiv.org":
            raise ValueError("Use batch_literature for rate-limited arXiv API searches")
        gate = gates.setdefault(host, asyncio.Semaphore(per_host))
        async with gate:
            k = keys[url]
            for attempt in range(retries + 1):
                response = None
                async with sem:
                    while (wait := c.cooldown(host)) > 0:
                        if wait > timeout:
                            _timeout(host)
                        await asyncio.sleep(wait)
                    try:
                        response = await session.get(url)
                    except httpx.TransportError:
                        if attempt >= retries:
                            raise
                    if response is not None and response.status_code not in TRANSIENT:
                        data = _check(response).content
                        if validate:
                            validate(url, data)
                        if "no-store" not in response.headers.get("cache-control", "").lower():
                            await asyncio.to_thread(c.in_worker, c.put, k, data, ttl)
                        return data
                    delay = _defer(c, host, response, attempt)
                if attempt >= retries or delay > timeout:
                    if response is not None:
                        _check(response)
                    _timeout(host)
                c.count(retries=1)
                await asyncio.sleep(delay)

    async with httpx.AsyncClient(
        http2=True,
        follow_redirects=True,
        headers=HEADERS,
        timeout=timeout,
        limits=httpx.Limits(max_connections=max_concurrency),
        event_hooks={"request": [record]},
    ) as session:
        tasks = [asyncio.create_task(get(url)) for url in pending]
        try:
            values.update(zip(pending, await asyncio.gather(*tasks), strict=True))
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    return [values[url] for url in urls]
