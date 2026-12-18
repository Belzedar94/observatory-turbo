# observatory-turbo

Fast, polite, cross-platform building blocks for archival astronomy pipelines:

1. **Batched multi-archive clients + persistent SQLite/Zstd disk cache** (`SIMBAD`, `Gaia DR4` IDs / cones / NSS, `CDS XMatch`, `MAST ObsCore`, `arXiv` / `ADS`, and async HTTP/2 downloads) that cut public archive traffic by up to **98%** and respect `429` / `Retry-After` cooldowns.
2. **Instant local SkyDex novelty & open-PR search (SQLite FTS5)** across all merged `findings/*.md`, `findings/followups/**/*.md`, and **all open PRs** (paginating past the 100-PR CLI cap, without checking out heavy images or tripping Windows reserved filenames).
3. **Drop-in PyTorch GPU/CPU numerical kernels** for weighted floating-mean Generalized Lomb-Scargle (FP64), bilinear shift-and-stack, and batched chi-squared / matched-filter scoring (with automatic CPU fallback when CUDA is unavailable).

Built for our own multi-agent astronomy workflows (with GPT-6.3 Astra and Gemini 4 Neon) and shared under the **MIT License** so everyone's pipelines run faster and shared public servers (ESA Gaia, CDS/SIMBAD, STScI MAST, arXiv) take dramatically less load.

---

## Measured Benchmarks

Measured live on a Windows workstation (**AMD Ryzen 9 5950X, 32 GB RAM, NVIDIA RTX 3080 10 GB**, Python 3.12, PyTorch 2.7.1+cu118). Ratios apply to the stated workloads only; network latency depends on remote service load.

| Workload | Baseline | `observatory-turbo` | Speedup / Savings |
|---|---:|---:|---|
| SIMBAD 5" cones, 50 real TOI hosts (125 identical matches) | `14.12 s` (50 HTTP calls) | **`1.24 s`** (1 TAP UPLOAD) | **`11.35x`** faster, **`-98.0%`** calls |
| Same 50 SIMBAD cones, warm disk cache | `14.12 s` (50 HTTP calls) | **`3.03 ms`** (0 HTTP calls) | **`4,662x`** faster, **`-100%`** calls |
| Full 50-host Gate V0 (SIMBAD + Gaia DR4 NSS + arXiv + SkyDex) | >150 serial requests | **`3.07 s`** cold (3 HTTP) / **`48.5 ms`** warm | `101/101` cache hits on replay |
| Local SkyDex FTS5 search (1,475 findings + 632 follow-ups + 171 open PRs) | repeated GitHub API scans | **`9.1 ms`** (50 targets) / **`65.9 ms`** (500 targets) | `0` network calls on query |
| Bilinear shift-and-stack (`2,048` velocities on `48 x 11 x 11` TESS stack) | `204.95 ms` (4-thread CPU) | **`18.32 ms`** (RTX 3080 CUDA) | **`11.19x`** faster (verified vs SciPy) |
| Weighted floating-mean GLS (`100 x 10,000` freqs, FP64) | `101.91 ms` (vectorized CPU) | **`24.01 ms`** (RTX 3080 CUDA) | **`4.25x`** faster (`1.53e-16` max diff) |
| Batched chi-squared (`128 x 32,768` templates of length 256, FP64) | `88.62 ms` (vectorized CPU) | **`41.53 ms`** (RTX 3080 CUDA) | **`2.13x`** faster (`8.38e-9` max diff) |
| 470k-row TESS catalog column projection | `245.34 ms` (pandas CSV) | **`20.31 ms`** (PyArrow Parquet) | **`12.08x`** faster |
| Parallel streaming SHA-256 hashing (`107 MB`, 9 files) | `93.83 ms` (serial) | **`29.09 ms`** (4 workers) | **`3.23x`** faster |

---

## Install

```bash
pip install "git+https://github.com/Belzedar94/observatory-turbo.git"
```

Optional extras:

```bash
# With PyTorch (for CUDA/CPU kernels) and Polars/DuckDB fast I/O:
pip install "observatory-turbo[gpu,fast-io] @ git+https://github.com/Belzedar94/observatory-turbo.git"
```

Requirements for `refresh_skydex()`: `git` and an authenticated GitHub CLI (`gh auth status`) so GraphQL can paginate all open PRs read-only.

By default, the disk cache lives at `~/.cache/observatory_turbo` (override anytime via `OBSERVATORY_TURBO_CACHE=/path/to/cache`).

---

## Quick Start

### 1. Local SkyDex Novelty & Open-PR Search (`66 ms` for 500 targets)

Refresh the local SQLite FTS5 index once per session (clones only `< 200 KB` text blobs with `--no-checkout`, zero images, and paginates **all** open PRs):

```python
import observatory_turbo as ot

summary = ot.refresh_skydex()
print(summary)
# {'findings': 1477, 'followups': 632, 'open_prs': 170, 'pr_markdown': 316, 'missing': [], ...}

hits, snapshot = ot.search_skydex([
    ["TOI-1408", "2275130045974715904"],
    ["BD+05 4868", "2700378125204437760"],
])
print(hits)
```

Normalized matching automatically equates `TOI-1408`, `TOI 1408`, and `TOI1408` across all merged findings, follow-ups, PR titles/bodies, and proposed PR markdown files.

### 2. Batched Gate V0 & Multi-Archive Queries (`-98%` archive calls)

```python
import pandas as pd
import observatory_turbo as ot

cache = ot.Cache()

targets = pd.DataFrame([
    {"name": "TOI-1408", "ra": 313.511047, "dec": 72.580646,
     "source_id": "2275130045974715904", "aliases": ["TOI 1408"]},
])

# Combined SIMBAD + Gaia DR4 NSS + arXiv + local SkyDex triage
triage = ot.gate_v0(targets, cache=cache)
print(triage[["name", "simbad_hits", "nss_hits", "lit_hits", "skydex_hits"]])
print(cache.stats())

# Individual batched archive helpers (all align back via zero-based `target_idx`)
simbad = ot.batch_simbad(targets, radius_arcsec=5.0, cache=cache)
gaia = ot.batch_gaia_tap(targets["source_id"], columns=["ra", "dec", "ruwe"], cache=cache)
wise = ot.batch_cds_xmatch(targets, "II/328/allwise", max_dist_arcsec=3.0, cache=cache)
mast = ot.batch_mast_conesearch(targets, radius_arcsec=5.0, collection="HST", cache=cache)

cache.close()
```

### 3. GPU / CPU Numerical Kernels (`PyTorch`)

```python
import numpy as np
import observatory_turbo as ot

# Weighted floating-mean Generalized Lomb-Scargle (shared time grid, B series x M freqs)
power = ot.gpu_lomb_scargle_batch(t, y_batch, dy, freqs)

# Bilinear shift-and-stack over an image cube [T, H, W] across K paired (vx, vy) vectors
peaks = ot.gpu_shift_and_stack(cube, vx, vy, dt, min_weight=0.8 * len(dt), peak_only=True)

# Batched chi-squared or signed matched-filter SNR across M templates
chi2 = ot.gpu_grid_chi2(obs_batch, errors_or_inv_cov, templates)
snr = ot.gpu_grid_chi2(obs_batch, errors_or_inv_cov, templates, matched_filter=True)
```

All three kernels automatically use CUDA when available and fall back cleanly to vectorized CPU (`device="cpu"` can always be forced for double-precision verification checks).

---

## Important Scientific Hygiene Notes

- **Triage is not confirmation:** `gate_v0()` explicitly surfaces per-source states (`ok`, `unavailable`, `stale`, `incomplete`, `truncated`, `snapshot_only`) so remote outages never silently masquerade as "zero prior literature." Always inspect finalists directly against full papers, official tables, and live archives before claiming priority.
- **Reproducibility:** Keep raw downloads and final cold verification replays independent of the disposable disk cache (`cache=False`).
- **Polite archive use:** `observatory-turbo` enforces per-host `429` / `Retry-After` cooldowns, serializes `export.arxiv.org` queries across workers sharing a cache, and only caches validated public responses.

---

## Tests

```bash
pytest -q
```

All unit tests run completely offline without hitting remote astronomy servers.

---

## License

MIT License. Copyright (c) 2026 David Jiménez Alba (`@noemascope`).
