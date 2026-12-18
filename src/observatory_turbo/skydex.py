"""Build a local, generation-consistent FTS5 index without checking out or editing SkyDex."""

from __future__ import annotations

import io
import json
import os
import re
import sqlite3
import subprocess
import time
import unicodedata
from pathlib import Path

from .cache import DEFAULT_ROOT, Cache, key

SPARSE = Path(
    os.getenv("OBSERVATORY_TURBO_SKYDEX_REPO", str(DEFAULT_ROOT / "skydex_sparse"))
)
REPO = "macrogrants/skydex"
REPO_URL = "https://github.com/macrogrants/skydex.git"


def _words(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    # TOI-1408, TOI 1408 and TOI1408 share a phrase. Retain the original path.
    return " ".join(re.findall(r"[^\W\d_]+|\d+", text))


def _kind(path):
    if re.fullmatch(r"findings/[^/]+\.md", path):
        return "finding"
    if re.fullmatch(r"findings/followups/.+\.md", path):
        return "followup"
    return None


def _git(sparse, *args, data=None):
    return subprocess.run(
        ["git", "--no-lazy-fetch", "-C", str(sparse), *args],
        input=data,
        capture_output=True,
        check=True,
        timeout=120,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0"},
    ).stdout


def _ensure_sparse(sparse):
    sparse = Path(sparse)
    if not (sparse / ".git").is_dir():
        sparse.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:limit=200k",
                "--no-checkout",
                REPO_URL,
                str(sparse),
            ],
            check=True,
            capture_output=True,
            timeout=180,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        )


def _local(sparse):
    _ensure_sparse(sparse)
    sha = _git(sparse, "rev-parse", "origin/main").decode().strip()
    lines = _git(sparse, "-c", "core.quotepath=false", "ls-tree", "-r", sha, "--", "findings")
    paths = {}
    for line in lines.decode().splitlines():
        meta, path = line.split("\t", 1)
        if _kind(path):
            paths[path] = meta.split()[2]
    return sha, paths


def _blobs(sparse, oids):
    stdin = "".join(f"{oid}\n" for oid in sorted(set(oids))).encode()
    stream = io.BytesIO(_git(sparse, "cat-file", "--batch", data=stdin))
    blobs = {}
    while header := stream.readline():
        parts = header.split()
        if len(parts) == 2 and parts[1] == b"missing":
            continue
        oid, kind, size = parts
        buf = stream.read(int(size))
        if kind != b"blob" or len(buf) != int(size) or stream.read(1) != b"\n":
            raise ValueError("Invalid git batch response")
        blobs[oid.decode()] = buf.decode("utf-8", errors="replace")
    return blobs


def _github(query, **variables):
    # gh handles credentials. Never write the token to the database or stdout.
    p = subprocess.run(
        ["gh", "api", "graphql", "--input", "-"],
        input=json.dumps({"query": query, "variables": variables}).encode(),
        capture_output=True,
        timeout=90,
        check=False,
    )
    if p.returncode:
        raise RuntimeError(f"GitHub snapshot failed: {p.stderr.decode(errors='replace')[:250]}")
    result = json.loads(p.stdout)
    if result.get("errors"):
        raise RuntimeError("GitHub returned an incomplete snapshot")
    return result["data"]["repository"]


def _open_prs():
    cursor, prs, pages = None, {}, 0
    while True:
        repo = _github(
            """query($after:String){repository(owner:"macrogrants",name:"skydex"){
          defaultBranchRef{target{oid}}
          pullRequests(states:OPEN,first:100,after:$after,orderBy:{field:CREATED_AT,direction:ASC}){
            totalCount pageInfo{hasNextPage endCursor}
            nodes{number title body headRefOid changedFiles files(first:100){nodes{path changeType}}}
          }}}""",
            after=cursor,
        )
        pages += 1
        if not cursor:
            sha = repo["defaultBranchRef"]["target"]["oid"]
            total = repo["pullRequests"]["totalCount"]
        page = repo["pullRequests"]
        if sha != repo["defaultBranchRef"]["target"]["oid"] or total != page["totalCount"]:
            raise RuntimeError("SkyDex changed while paging. Refresh again.")
        for pr in page["nodes"]:
            if len(pr["files"]["nodes"]) < pr["changedFiles"]:
                files = subprocess.check_output(
                    [
                        "gh",
                        "api",
                        "--paginate",
                        f"repos/{REPO}/pulls/{pr['number']}/files?per_page=100",
                        "--jq",
                        ".[] | {path:.filename,changeType:(.status|ascii_upcase)}",
                    ],
                    timeout=90,
                )
                pr["files"]["nodes"] = [json.loads(line) for line in files.splitlines()]
                pages += (pr["changedFiles"] + 99) // 100
                if len(pr["files"]["nodes"]) != pr["changedFiles"]:
                    raise RuntimeError("Incomplete PR file list")
            prs[pr["number"]] = pr
        if not page["pageInfo"]["hasNextPage"]:
            break
        cursor = page["pageInfo"]["endCursor"]
    if len(prs) != total:
        raise RuntimeError("Incomplete open PR list")
    return sha, prs, pages


def _remote_paths(sha):
    # Only needed when origin/main in the shared sparse clone has fallen behind.
    def tree(oid, suffix=""):
        obj = json.loads(
            subprocess.check_output(["gh", "api", f"repos/{REPO}/git/trees/{oid}{suffix}"], timeout=90)
        )
        if obj["truncated"]:
            raise RuntimeError("GitHub tree truncated")
        return obj["tree"]

    sub = next(x["sha"] for x in tree(sha) if x["path"] == "findings")
    return {
        "findings/" + x["path"]: x["sha"]
        for x in tree(sub, "?recursive=1")
        if _kind("findings/" + x["path"])
    }


def _remote_text(expressions, cache):
    keys = {expr: key("github-md", REPO, expr) for expr in sorted(set(expressions))}
    hits = cache.get_many(keys.values())
    result = {expr: hits[k].decode() for expr, k in keys.items() if k in hits}
    missing = [expr for expr in keys if expr not in result]
    pages = 0
    for start in range(0, len(missing), 25):
        chunk = missing[start : start + 25]
        fields = [
            f"f{i}:object(expression:{json.dumps(expr)}){{... on Blob{{text isTruncated}}}}"
            for i, expr in enumerate(chunk)
        ]
        obj = _github('query{repository(owner:"macrogrants",name:"skydex"){' + " ".join(fields) + "}}")
        pages += 1
        for i, expr in enumerate(chunk):
            row = obj[f"f{i}"]
            if row and row.get("text") is not None and not row["isTruncated"]:
                result[expr] = row["text"]
        cache.put_many({keys[e]: result[e].encode() for e in chunk if e in result}, ttl=None)
    return result, pages


def refresh_skydex(*, root=DEFAULT_ROOT, sparse=SPARSE):
    """Online, explicit, read-only GitHub refresh. No GitHub traffic on search."""
    c = Cache(root)
    with c.lease("skydex-refresh", seconds=900):
        local, paths = _local(sparse)
        sha, prs, calls = _open_prs()
        if sha != local:
            paths = _remote_paths(sha)
            calls += 2
        blobs = _blobs(sparse, paths.values())
        need = [sha + ":" + path for path, oid in paths.items() if oid not in blobs]
        for pr in prs.values():
            pr["md"] = [
                pr["headRefOid"] + ":" + f["path"]
                for f in pr["files"]["nodes"]
                if _kind(f["path"]) and f["changeType"] not in ("DELETED", "REMOVED")
            ]
            need.extend(pr["md"])
        extra, pages = _remote_text(need, c)
        missing = sorted(set(need) - extra.keys())
        docs = []
        for path, oid in paths.items():
            body = blobs.get(oid, extra.get(sha + ":" + path, ""))
            docs.append((_kind(path), path, _words(path + "\n" + body)))
        for number, pr in prs.items():
            text = "\n".join(
                [
                    pr["title"],
                    pr["body"] or "",
                    *[f["path"] for f in pr["files"]["nodes"]],
                    *[extra.get(e, "") for e in pr["md"]],
                ]
            )
            docs.append(("pr", f"PR#{number}", _words(text)))
        summary = {
            "main": sha,
            "sparse_main": local,
            "updated": time.time(),
            "findings": sum(d[0] == "finding" for d in docs),
            "followups": sum(d[0] == "followup" for d in docs),
            "open_prs": len(prs),
            "pr_markdown": sum(len(pr["md"]) for pr in prs.values()),
            "missing": missing,
            "github_queries": calls + pages,
        }
        if not docs or not paths:
            raise RuntimeError("No SkyDex findings")
        db = sqlite3.connect(Path(root) / "skydex.sqlite3", timeout=30)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            with db:
                db.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS docs USING fts5(kind UNINDEXED, path UNINDEXED, words)"
                )
                db.execute("CREATE TABLE IF NOT EXISTS info(snapshot TEXT)")
                db.execute("DELETE FROM docs")
                db.executemany("INSERT INTO docs VALUES(?,?,?)", docs)
                db.execute("DELETE FROM info")
                db.execute("INSERT INTO info VALUES(?)", (json.dumps(summary),))
        finally:
            db.close()
        return summary


def search_skydex(names, *, root=DEFAULT_ROOT):
    """One iterable of strings or alias lists. Return aligned lists of paths plus provenance."""
    uri = (Path(root) / "skydex.sqlite3").resolve().as_uri() + "?mode=ro"
    db = sqlite3.connect(uri, uri=True, timeout=10)
    try:
        db.execute("BEGIN")
        info = json.loads(db.execute("SELECT snapshot FROM info").fetchone()[0])
        hits = []
        for nameset in names:
            if isinstance(nameset, str):
                nameset = [nameset]
            phrases = {_words(alias) for alias in nameset if alias}
            query = " OR ".join(f'"{p}"' for p in sorted(phrases) if p)
            if not query:
                raise ValueError("Empty SkyDex name")
            hits.append(
                sorted(r[0] for r in db.execute("SELECT path FROM docs WHERE docs MATCH ?", (query,)))
            )
        return hits, info
    finally:
        db.close()
