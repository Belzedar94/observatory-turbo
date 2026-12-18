"""Offline unit tests for observatory_turbo (zero network traffic required)."""

from __future__ import annotations

import json
import sqlite3
import time

import numpy as np
import pandas as pd
import pytest

import observatory_turbo as ot
from observatory_turbo.skydex import _words


def test_import_has_version_and_no_side_effects():
    assert hasattr(ot, "__version__")
    assert ot.__version__ == "0.1.0"


def test_cache_roundtrip_ttl_dedup_and_stats(tmp_path):
    c = ot.Cache(tmp_path)
    try:
        k1 = ot.key("demo", 1)
        k2 = ot.key("demo", 2)
        payload = b"hello astronomy" * 50
        c.put_many({k1: payload, k2: payload}, ttl=60)
        assert c.get(k1) == payload
        assert c.get(k2) == payload
        assert c.get(ot.key("missing")) is None

        # Content deduplication: both keys share one blob row
        n_blobs = c.db.execute("SELECT COUNT(*) FROM blobs").fetchone()[0]
        assert n_blobs == 1

        # TTL expiry
        k_exp = ot.key("exp", 1)
        c.put_many({k_exp: b"soon gone"}, ttl=0.05)
        time.sleep(0.08)
        assert c.get(k_exp) is None
        c.prune()
        assert c.db.execute("SELECT COUNT(*) FROM entries WHERE k = ?", (k_exp,)).fetchone()[0] == 0
        assert c.db.execute("SELECT COUNT(*) FROM blobs").fetchone()[0] == 1
    finally:
        c.close()


def test_skydex_local_fts5_normalization_and_search(tmp_path):
    assert _words("TOI-1408") == _words("TOI 1408") == _words("TOI1408")
    db_path = tmp_path / "skydex.sqlite3"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE VIRTUAL TABLE docs USING fts5(kind UNINDEXED, path UNINDEXED, words)")
        conn.execute("CREATE TABLE info(snapshot TEXT)")
        conn.executemany(
            "INSERT INTO docs VALUES(?,?,?)",
            [
                ("finding", "findings/toi-1408.md", _words("TOI-1408 Gaia DR4 2275130045974715904")),
                ("pr", "PR#2201", _words("R136 runaway expansion VFTS 830")),
            ],
        )
        conn.execute(
            "INSERT INTO info VALUES(?)",
            (json.dumps({"main": "deadbeef", "updated": time.time(), "findings": 1, "open_prs": 1}),),
        )
        conn.commit()
    finally:
        conn.close()

    hits, info = ot.search_skydex([["TOI 1408"], ["VFTS-830"], ["Nonexistent-99999"]], root=tmp_path)
    assert hits == [["findings/toi-1408.md"], ["PR#2201"], []]
    assert info["main"] == "deadbeef"


def test_io_fast_parquet_and_parallel_sha256(tmp_path):
    csv_path = tmp_path / "sample.csv"
    df = pd.DataFrame(
        {
            "source_id": ["2275130045974715904", "2700378125204437760"],
            "ra": [313.511047, 320.123456],
            "dec": [72.580646, 5.678901],
        }
    )
    df.to_csv(csv_path, index=False)
    pq_path = tmp_path / "sample.parquet"
    ot.csv_to_parquet([csv_path], pq_path, string_columns=["source_id"])
    back = ot.read_parquet(pq_path, columns=["source_id", "ra"])
    assert back.column("source_id").to_pylist() == df["source_id"].tolist()
    assert np.allclose(back.column("ra").to_numpy(), df["ra"].to_numpy())

    hashes_1 = ot.sha256_manifest([csv_path, pq_path], root=tmp_path, workers=1)
    hashes_2 = ot.sha256_manifest([csv_path, pq_path], root=tmp_path, workers=2)
    assert hashes_1 == hashes_2
    assert set(hashes_1.keys()) == {"sample.csv", "sample.parquet"}


def test_gpu_kernels_cpu_accuracy():
    torch = pytest.importorskip("torch")
    _ = torch

    # Weighted floating-mean GLS recovers exact synthetic period
    t = np.linspace(0.0, 20.0, 200)
    freqs = np.linspace(0.2, 3.0, 600)
    y = np.sin(2 * np.pi * 1.25 * t)[None, :]
    dy = np.full_like(t, 0.05)
    power = ot.gpu_lomb_scargle_batch(t, y, dy, freqs, device="cpu")
    assert abs(freqs[int(np.argmax(power[0]))] - 1.25) < 0.01

    # Shift-and-stack recovers moving point without wraparound
    n_t, h, w = 16, 15, 15
    dt = np.linspace(-0.5, 0.5, n_t)
    yy, xx = np.mgrid[0:h, 0:w]
    cube = np.zeros((n_t, h, w), dtype=np.float32)
    for i, dti in enumerate(dt):
        cube[i] = np.exp(-0.5 * ((xx - (7.0 + 2.0 * dti)) ** 2 + (yy - (7.0 - 1.0 * dti)) ** 2))
    vx = np.array([0.0, 2.0, -2.0])
    vy = np.array([0.0, -1.0, 1.0])
    peaks = ot.gpu_shift_and_stack(cube, vx, vy, dt, min_weight=0.8 * n_t, peak_only=True, device="cpu")
    assert int(np.argmax(peaks)) == 1

    # Batched chi2 matches exact NumPy residual sum of squares
    rng = np.random.default_rng(7)
    templates = rng.normal(size=(10, 32))
    obs = templates[[2, 7]] + 0.01 * rng.normal(size=(2, 32))
    sigma = np.full(32, 0.1)
    got = ot.gpu_grid_chi2(obs, sigma, templates, device="cpu")
    expect = np.sum(((obs[:, None, :] - templates[None, :, :]) / sigma) ** 2, axis=-1)
    assert np.allclose(got, expect, rtol=1e-10, atol=1e-10)
