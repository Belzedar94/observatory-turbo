"""Batched TAP and CDS clients. Every returned match carries a zero-based target_idx."""

from __future__ import annotations

import io
import json
import math
import re
from contextlib import nullcontext
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

from ._http import async_fetch_urls, client, request
from .cache import as_cache, key

__all__ = [
    "async_fetch_urls",
    "batch_cds_xmatch",
    "batch_gaia_nss",
    "batch_gaia_tap",
    "batch_mast_conesearch",
    "batch_simbad",
]

SIMBAD = "https://simbad.idia.ac.za/simbad/sim-tap/sync"
GAIA = "https://gea.esac.esa.int/tap-server/tap/sync"
MAST = "https://mast.stsci.edu/vo-tap/api/v0.1/caom/sync"
XMATCH = "https://cdsxmatch.cds.unistra.fr/xmatch/api/v1/sync"
NSS = (
    "nss_two_body_orbit",
    "nss_two_body_orbit_supp",
    "nss_acceleration_astro",
    "nss_acceleration_astro_supp",
)


def coordinates(targets):
    if isinstance(targets, pd.DataFrame):
        targets = targets[["ra", "dec"]].to_numpy()
    a = np.asarray(targets, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 2 or not np.isfinite(a).all():
        raise ValueError("Expected finite (ra, dec) pairs in ICRS degrees")
    if np.any((a[:, 0] < 0) | (a[:, 0] >= 360) | (abs(a[:, 1]) > 90)):
        raise ValueError("Coordinates out of range")
    return [tuple(row) for row in a.tolist()]


def source_id(x):
    if not re.fullmatch(r"[1-9]\d{0,18}", str(x), re.ASCII) or int(x) > 2**63 - 1:
        raise ValueError("Expected exact Gaia integer/string ID, never float")
    return str(x)


def _radius(value, maximum=3600):
    r = float(value)
    if not 0 < r <= maximum:
        raise ValueError(f"Expected radius in (0,{maximum}] arcsec")
    return r


def _votable(data):
    from astropy.io.votable import parse_single_table

    root = ET.fromstring(data)
    if not root.tag.endswith("VOTABLE"):
        raise ValueError("Expected VOTable")
    for item in root.iter():
        if (
            item.tag.endswith("INFO")
            and item.get("name", "").upper() == "QUERY_STATUS"
            and item.get("value", "").upper() != "OK"
        ):
            raise ValueError(f"TAP {item.get('value')}: {(item.text or '')[:350]}")
    tab = parse_single_table(io.BytesIO(data), verify="ignore").to_table(use_names_over_ids=True)
    df = tab.to_pandas()
    df.columns = [x.lower() for x in df.columns]
    if df.columns.duplicated().any():
        raise ValueError("Ambiguous VOTable columns")
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].map(lambda v: v.decode() if isinstance(v, bytes) else v)
    if "source_id" in df:
        df["source_id"] = [source_id(x) for x in df["source_id"]]
    return df


def _upload(points):
    from astropy.table import Table

    buf = io.BytesIO()
    Table(
        {
            "ot_idx": np.arange(len(points), dtype=np.int32),
            "ot_ra": [a for a, _ in points],
            "ot_dec": [b for _, b in points],
        }
    ).write(buf, format="votable")
    return {"src": ("src.vot", buf.getvalue(), "application/x-votable+xml")}


def _tap(send, query, points=None):
    form = {
        "REQUEST": "doQuery",
        "LANG": "ADQL",
        "FORMAT": "votable",
        "QUERY": query,
        "MAXREC": "200000",
    }
    files = None
    if points is not None:
        form["UPLOAD"] = "src,param:src"
        files = _upload(points)
    result = _votable(send(data=form, files=files))
    if len(result) >= int(form["MAXREC"]):
        raise ValueError("TAP row limit reached. Use smaller chunks.")
    return result


def _cone(table, fields, r, *, catalog_center=False):
    def fetch(send, points):
        # A fixed angular radius is symmetric. Keep the large Gaia catalog
        # in the second coordinate pair for indexed positional joins.
        point, center = ("g.ra,g.dec", "u.ot_ra,u.ot_dec")
        if catalog_center:
            point, center = center, point
        q = f"""SELECT u.ot_idx, {fields},
          DISTANCE(POINT('ICRS',u.ot_ra,u.ot_dec),POINT('ICRS',g.ra,g.dec))*3600 AS sep_arcsec
          FROM TAP_UPLOAD.src AS u JOIN {table} AS g
          ON 1=CONTAINS(POINT('ICRS',{point}),CIRCLE('ICRS',{center},{r / 3600:.16f}))"""
        return _tap(send, q, points)

    return fetch


def _pack(df, n):
    if not {"ot_idx"} <= set(df) or "target_idx" in df:
        raise ValueError("Missing or ambiguous target identifiers")
    labels = df.pop("ot_idx")
    idx = pd.to_numeric(labels, errors="raise")
    if idx.isna().any() or not ((idx % 1 == 0) & (idx >= 0) & (idx < n)).all():
        raise ValueError("Out-of-range archive target")
    # Keep integer IDs exact even where other fields have missing values.
    rows = df.astype(object).where(df.notna(), None).values.tolist()
    groups = [[] for _ in range(n)]
    for k, row in zip(idx, rows, strict=True):
        groups[int(k)].append(row)
    return [
        json.dumps([list(df.columns), group], allow_nan=False, separators=(",", ":")).encode()
        for group in groups
    ]


def _batch(
    items,
    spec,
    endpoint,
    fetch,
    *,
    chunk_size,
    ttl=86400,
    cache=True,
    timeout=45,
    retries=2,
    session=None,
):
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    c = as_cache(cache)
    keys = [key("tap-v4", endpoint, spec, t) for t in items]
    targets = dict(zip(keys, items))
    with c.lease(key("batch", sorted(targets))) if c.enabled else nullcontext():
        found = c.get_many(targets, max_age=ttl)
        missing = [k for k in targets if k not in found]
        c.count(
            calls_avoided=math.ceil(len(targets) / chunk_size) - math.ceil(len(missing) / chunk_size)
        )
        if missing:
            with client(c) if session is None else nullcontext(session) as http:

                def send(**kwargs):
                    return request(
                        http, c, "POST", endpoint, retries=retries, timeout=timeout, **kwargs
                    ).content

                for pos in range(0, len(missing), chunk_size):
                    group = missing[pos : pos + chunk_size]
                    df = fetch(send, [targets[k] for k in group])
                    required = {
                        "simbad": ("main_id", "otype", "ra", "dec", "sep_arcsec"),
                        "gaia": spec[2] if spec[0] == "gaia" else (),
                        "dr4-nss": ("source_id", *NSS),
                        "cds": ("angdist",),
                        "mast": ("obs_id", "obs_collection", "s_ra", "s_dec", "access_url"),
                    }[spec[0]]
                    if absent := {s.lower() for s in required} - set(df):
                        raise ValueError(f"Missing archive columns: {sorted(absent)}")
                    part = dict(zip(group, _pack(df, len(group)), strict=True))
                    c.put_many(part, ttl)
                    found.update(part)
    cols, rows = None, []
    for i, k in enumerate(keys):
        fields, values = json.loads(found[k])
        if cols is not None and cols != fields:
            raise ValueError("Mixed archive schemas. Refresh the batch with ttl=0.")
        cols = fields
        rows.extend([i, *v] for v in values)
    return pd.DataFrame(rows, columns=["target_idx", *(cols or [])])


def batch_simbad(targets_df, radius_arcsec=3, *, endpoint=SIMBAD, chunk_size=500, **options):
    r = _radius(radius_arcsec)
    return _batch(
        coordinates(targets_df),
        ["simbad", r],
        endpoint,
        _cone("basic", "g.main_id, g.otype, g.ra, g.dec", r),
        chunk_size=chunk_size,
        **options,
    )


def _by_id(table, fields, joins=""):
    def fetch(send, ids):
        df = _tap(
            send, f"SELECT {fields} FROM {table} AS g {joins} WHERE g.source_id IN ({','.join(ids)})"
        )
        df["ot_idx"] = df["source_id"].map({sid: i for i, sid in enumerate(ids)})
        return df

    return fetch


def batch_gaia_tap(
    source_ids_or_coords,
    *,
    table="gaiadr4.gaia_source",
    columns=("source_id", "ra", "dec", "phot_g_mean_mag"),
    radius_arcsec=3,
    endpoint=GAIA,
    chunk_size=500,
    **options,
):
    """IDs in a list or source_id column. For a cone pass pairs or a frame with ra,dec only."""
    data = source_ids_or_coords
    if isinstance(data, pd.DataFrame):
        data = data["source_id"].tolist() if "source_id" in data else coordinates(data)
    data = list(data)
    by_coord = bool(data) and isinstance(data[0], (tuple, list, np.ndarray))
    if isinstance(columns, str):
        columns = [s.strip() for s in columns.split(",")]
    cols = list(dict.fromkeys(["source_id", *columns]))
    if not re.fullmatch(r"[a-zA-Z]\w*\.[a-zA-Z]\w*", table) or any(
        not re.fullmatch(r"[a-zA-Z]\w*", name) for name in cols
    ):
        raise ValueError("Use simple schema.table and column identifiers")
    fields = ", ".join(f"g.{col}" for col in cols)
    r = _radius(radius_arcsec) if by_coord else None
    items = coordinates(data) if by_coord else [source_id(s) for s in data]
    fetch = _cone(table, fields, r, catalog_center=True) if by_coord else _by_id(table, fields)
    return _batch(items, ["gaia", table, cols, r], endpoint, fetch, chunk_size=chunk_size, **options)


def batch_gaia_nss(ids, *, endpoint=GAIA, chunk_size=500, **options):
    """One DR4 left join. Include supplementary acceleration and two-body solutions."""
    fields = "g.source_id, " + ", ".join(f"t{i}.solution_type AS {name}" for i, name in enumerate(NSS))
    joins = " ".join(
        f"LEFT OUTER JOIN gaiadr4.{name} AS t{i} ON g.source_id=t{i}.source_id"
        for i, name in enumerate(NSS)
    )
    return _batch(
        [source_id(s) for s in ids],
        ["dr4-nss", NSS],
        endpoint,
        _by_id("gaiadr4.gaia_source", fields, joins),
        chunk_size=chunk_size,
        **options,
    )


def batch_cds_xmatch(
    targets_df, catalog, max_dist_arcsec=3, *, endpoint=XMATCH, chunk_size=10000, **options
):
    """Pass the CDS table name, e.g. 'vizier:II/246/out'. All matches are retained."""
    r = _radius(max_dist_arcsec, 180)
    if not catalog.startswith("vizier:") and catalog != "simbad":
        catalog = "vizier:" + catalog

    def fetch(send, points):
        csv = "ot_idx,ot_ra,ot_dec\n" + "".join(f"{i},{a},{b}\n" for i, (a, b) in enumerate(points))
        form = {
            "request": "xmatch",
            "distMaxArcsec": str(r),
            "RESPONSEFORMAT": "votable",
            "area": "allsky",
            "cat2": catalog,
            "colRA1": "ot_ra",
            "colDec1": "ot_dec",
        }
        return _votable(send(data=form, files={"cat1": ("points.csv", csv.encode(), "text/csv")}))

    return _batch(
        coordinates(targets_df), ["cds", catalog, r], endpoint, fetch, chunk_size=chunk_size, **options
    )


def batch_mast_conesearch(
    targets_df, radius_arcsec=5, *, collection=None, endpoint=MAST, chunk_size=25, **options
):
    """MAST ObsCore pointing centers, not footprint intersection. Rematch overlaps locally."""
    r = _radius(radius_arcsec)
    if collection is not None and not re.fullmatch(r"[A-Za-z0-9._ -]+", collection):
        raise ValueError("Invalid collection")

    def fetch(send, points):
        # CAOM rejects multiple CONTAINS predicates. Over-select spherical
        # bounding boxes (including the meridian and poles), then cut exactly.
        tests = []
        radius = r / 3600 + 1e-10
        for ra, dec in points:
            box = f"s_dec BETWEEN {dec - radius:.12f} AND {dec + radius:.12f}"
            if abs(dec) + radius < 90:
                w = math.degrees(math.asin(math.sin(math.radians(radius)) / math.cos(math.radians(dec))))
                lo, hi = (ra - w) % 360, (ra + w) % 360
                op = "AND" if lo <= hi else "OR"
                box += f" AND (s_ra >= {lo:.12f} {op} s_ra <= {hi:.12f})"
            tests.append(f"({box})")
        query = (
            "SELECT TOP 10000 obs_id,obs_collection,s_ra,s_dec,dataproduct_type,access_url "
            "FROM ivoa.obscore WHERE (" + " OR ".join(tests) + ")"
        )
        if collection:
            query += f" AND obs_collection='{collection}'"
        df = _tap(send, query)
        if len(df) >= 10000:
            raise ValueError("MAST TOP limit reached. Reduce the chunk size or radius.")
        a, b = np.radians(df[["s_ra", "s_dec"]].to_numpy(dtype=float)).T
        pieces = []
        for i, (ra, dec) in enumerate(np.radians(points)):
            h = np.sin((dec - b) / 2) ** 2 + np.cos(dec) * np.cos(b) * np.sin((ra - a) / 2) ** 2
            sep = np.degrees(2 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))) * 3600
            keep = sep <= r + 1e-8
            pieces.append(df.loc[keep].assign(ot_idx=i, sep_arcsec=sep[keep]))
        return pd.concat(pieces, ignore_index=True)

    return _batch(
        coordinates(targets_df),
        ["mast", collection, r],
        endpoint,
        fetch,
        chunk_size=chunk_size,
        **options,
    )
