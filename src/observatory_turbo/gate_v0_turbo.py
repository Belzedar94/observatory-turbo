"""Batched prior-art triage across SIMBAD, Gaia DR4 NSS, arXiv/ADS, and local SkyDex FTS5.

Use this for fast initial screening; always perform full literature and archive inspection
before claiming priority on finalists.
"""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree as ET

import httpx
import pandas as pd

from ._http import client, request
from .archives import (
    GAIA,
    NSS,
    SIMBAD,
    batch_cds_xmatch,
    batch_gaia_nss,
    batch_simbad,
    coordinates,
    source_id,
)
from .cache import DEFAULT_ROOT, as_cache, key
from .skydex import _words, search_skydex

ARXIV = "https://export.arxiv.org/api/query"
ADS = "https://api.adsabs.harvard.edu/v1/search/query"


def _literature_page(names, provider, limit, token, c, ttl, timeout, retries):
    expr = " OR ".join(("all:" if provider == "arxiv" else "abs:") + f'"{s}"' for s in names)
    k = key("lit-v2", provider, expr, limit)
    with c.lease(k):
        data = c.get(k, max_age=ttl)
        if data is not None:
            c.count(calls_avoided=1)
            return json.loads(data)
        with client(c) as session:
            if provider == "arxiv":
                query = {"search_query": expr, "max_results": limit, "sortBy": "relevance"}
                use_post = len(names) > 50 or len(expr.encode()) > 1800
                r = request(
                    session,
                    c,
                    "POST" if use_post else "GET",
                    ARXIV,
                    timeout=timeout,
                    retries=retries,
                    **({"data": query} if use_post else {"params": query}),
                )
                root = ET.fromstring(r.content)
                total = int(root.findtext("{*}totalResults"))
                docs = []
                for item in root.findall("{*}entry"):
                    url = item.findtext("{*}id")
                    if not url or "/api/errors" in url or item.findtext("{*}title") == "Error":
                        raise ValueError("arXiv API error")
                    docs.append(
                        [url, item.findtext("{*}title") or "", item.findtext("{*}summary") or ""]
                    )
            else:
                r = request(
                    session,
                    c,
                    "GET",
                    ADS,
                    timeout=timeout,
                    retries=retries,
                    params={"q": expr, "rows": limit, "fl": "bibcode,title,abstract"},
                    headers={"Authorization": f"Bearer {token}"},
                )
                body = r.json()["response"]
                total = int(body["numFound"])
                docs = [
                    [x["bibcode"], " ".join(x.get("title", [])), x.get("abstract", "")]
                    for x in body["docs"]
                ]
        if total < len(docs) or (total and not docs):
            raise ValueError("Inconsistent literature response")
        result = {"total": total, "docs": docs, "retrieved": time.time()}
        c.put(k, json.dumps(result).encode(), ttl)
        return result


def batch_literature(
    names,
    *,
    provider="arxiv",
    cache=True,
    ttl=21600,
    chunk_size=None,
    limit=200,
    token=None,
    timeout=45,
    retries=1,
):
    """Match literal normalized phrases in titles and abstracts. Mark truncated OR searches."""
    if chunk_size is None:
        # A 500-name POST returned 500/503 on the Wave 7 host sample.
        chunk_size = 50
    if provider not in ("ads", "arxiv") or chunk_size < 1 or limit < 1:
        raise ValueError("Use arxiv or ads and positive chunk_size, limit")
    names = list(names)
    if any(not _words(s) or re.search(r'["\\\r\n]', s) for s in names):
        raise ValueError("Invalid literal name")
    token = token or os.getenv("ADS_DEV_KEY") or os.getenv("ADS_API_TOKEN")
    if provider == "ads" and not token:
        raise ValueError("ADS token unavailable")
    c = as_cache(cache)
    unique = sorted(set(names))
    results = {}
    for i in range(0, len(unique), chunk_size):
        batch = unique[i : i + chunk_size]
        try:
            page = _literature_page(batch, provider, limit, token, c, ttl, timeout, retries)
        except (httpx.HTTPError, TimeoutError, ValueError, ET.ParseError, KeyError, TypeError) as exc:
            for name in batch:
                results[name] = {"hits": None, "state": "unavailable: " + _error(exc)}
            continue
        docs = [(url, " " + _words(title + " " + summary) + " ") for url, title, summary in page["docs"]]
        for name in batch:
            phrase = " " + _words(name) + " "
            results[name] = {
                "hits": [url for url, body in docs if phrase in body],
                "state": "truncated" if page["total"] > len(docs) else "metadata",
                "batch_total": page["total"],
                "returned": len(docs),
                "retrieved": page["retrieved"],
            }
    return [results[name] for name in names]


def _snapshot(ids, root):
    """Scope limited to the Wave 7 host extract. Absence is never negative evidence."""
    root = Path(root)
    rows = {}
    for name in NSS:
        f = root / f"dr4_{name}_exact.csv"
        mtime = f.stat().st_mtime
        df = pd.read_csv(f, usecols=["source_id", "solution_type"], dtype=str)
        for sid, val in df.itertuples(index=False, name=None):
            rows.setdefault(source_id(sid), []).append(
                {"table": name, "solution_type": val, "mtime": mtime}
            )
    return [rows.get(sid) for sid in ids]


def _aligned(frame, n):
    result = [[] for _ in range(n)]
    for row in frame.to_dict("records"):
        result[row.pop("target_idx")].append(row)
    return result


def _error(exc):
    if hasattr(exc, "response"):
        return "HTTP " + str(exc.response.status_code)
    return f"{type(exc).__name__}: {str(exc)[:150]}"


def gate_v0(
    targets_df,
    radius_arcsec=5,
    *,
    cache=True,
    ttl=21600,
    sky_root=DEFAULT_ROOT,
    sky_max_age=3600,
    simbad_endpoint=SIMBAD,
    gaia_endpoint=GAIA,
    catalog=None,
    nss_snapshot=None,
    literature="arxiv",
    literature_chunk_size=None,
    literature_limit=200,
    timeout=45,
    retries=1,
):
    """Triage 1..500 candidates. name,ra,dec plus optional source_id (DR4) and aliases.

    Without exact DR4 IDs supply a CDS catalog. With IDs, nss_snapshot is an optional,
    explicitly flagged fallback directory on remote failure. A source outage yields None.
    """
    df = targets_df.reset_index(drop=True)
    n = len(df)
    if (
        not 1 <= n <= 500
        or df.name.isna().any()
        or not all(isinstance(s, str) and _words(s) for s in df.name)
    ):
        raise ValueError("Expected 1..500 named targets")
    points = coordinates(df)
    names = df.name.tolist()
    ids = [source_id(s) for s in df.source_id] if "source_id" in df else []
    if not ids and not catalog:
        raise ValueError("Provide exact Gaia DR4 source_id or a CDS catalog")
    c = as_cache(cache)
    aliases = []
    for i, name in enumerate(names):
        extra = df.aliases.iloc[i] if "aliases" in df else []
        if isinstance(extra, str):
            extra = [extra]
        aliases.append([name, *(extra if isinstance(extra, (list, tuple)) else []), *ids[i : i + 1]])
    opts = {"cache": c, "ttl": ttl, "timeout": timeout, "retries": retries}
    kind = "cds" if catalog else "dr4_nss"
    jobs = {
        "simbad": lambda: _aligned(
            batch_simbad(points, radius_arcsec, endpoint=simbad_endpoint, **opts), n
        ),
        kind: (lambda: _aligned(batch_cds_xmatch(points, catalog, radius_arcsec, **opts), n))
        if catalog
        else (lambda: _aligned(batch_gaia_nss(ids, endpoint=gaia_endpoint, **opts), n)),
        "skydex": lambda: search_skydex(aliases, root=sky_root),
    }
    for p in ("arxiv", "ads") if literature == "both" else (literature,):
        if p not in ("ads", "arxiv"):
            raise ValueError("literature must be arxiv, ads or both")
        jobs[p] = lambda provider=p: batch_literature(
            names, provider=provider, limit=literature_limit, chunk_size=literature_chunk_size, **opts
        )
    result = df.copy()
    provenance = {"simbad": simbad_endpoint, kind: catalog or gaia_endpoint}
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = {k: pool.submit(c.in_worker, job) for k, job in jobs.items()}
        for name, future in futures.items():
            try:
                values = future.result()
                states = ["ok"] * n
                if name == "skydex":
                    values, info = values
                    provenance["skydex"] = info
                    if info["missing"] or time.time() - info["updated"] > sky_max_age:
                        states = ["incomplete" if info["missing"] else "stale"] * n
                elif name in ("ads", "arxiv"):
                    states = [v["state"] for v in values]
                elif name == "dr4_nss":
                    states = ["ok" if val else "source_unresolved" for val in values]
            except Exception as exc:  # noqa: BLE001 - isolate each external service, report failed state
                values = [None] * n
                states = ["unavailable: " + _error(exc)] * n
                if name == "dr4_nss" and nss_snapshot is not None:
                    try:
                        values = _snapshot(ids, nss_snapshot)
                        states = ["snapshot_only: " + _error(exc)] * n
                        provenance["snapshot"] = str(nss_snapshot)
                    except (OSError, KeyError, ValueError) as fallback:
                        states = [v + " / " + _error(fallback) for v in states]
            result[name] = values
            result[name + "_state"] = states
    result["manual_review_required"] = True
    result.attrs["sources"] = provenance
    return result
