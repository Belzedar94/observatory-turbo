"""Batched astronomy archive clients, local SkyDex FTS5 index, and PyTorch GPU/CPU kernels.

Importing this package has no network, disk-cache, or GPU side effects.
"""

__version__ = "0.1.0"

from .archives import (
    async_fetch_urls,
    batch_cds_xmatch,
    batch_gaia_nss,
    batch_gaia_tap,
    batch_mast_conesearch,
    batch_simbad,
)
from .cache import DEFAULT_ROOT, Cache, key
from .gate_v0_turbo import batch_literature, gate_v0
from .gpu_kernels import gpu_grid_chi2, gpu_lomb_scargle_batch, gpu_shift_and_stack
from .io_fast import (
    csv_to_parquet,
    duckdb_scan,
    fits_columns,
    polars_scan,
    read_parquet,
    sha256_manifest,
)
from .skydex import refresh_skydex, search_skydex

__all__ = [
    "DEFAULT_ROOT",
    "Cache",
    "async_fetch_urls",
    "batch_cds_xmatch",
    "batch_gaia_nss",
    "batch_gaia_tap",
    "batch_literature",
    "batch_mast_conesearch",
    "batch_simbad",
    "csv_to_parquet",
    "duckdb_scan",
    "fits_columns",
    "gate_v0",
    "gpu_grid_chi2",
    "gpu_lomb_scargle_batch",
    "gpu_shift_and_stack",
    "key",
    "polars_scan",
    "read_parquet",
    "refresh_skydex",
    "search_skydex",
    "sha256_manifest",
]
