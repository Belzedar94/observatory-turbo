"""Column pruning, batch conversion and deterministic read-only file digests."""

from __future__ import annotations

import hashlib
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def csv_to_parquet(paths, dest, *, string_columns=(), columns=None):
    """Stream homogeneous CSVs to one new Zstd Parquet file. Refuse to overwrite."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pyarrow import csv

    if isinstance(paths, (str, Path)):
        paths = [paths]
    options = csv.ConvertOptions(
        column_types={k: pa.string() for k in string_columns}, include_columns=columns
    )
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    # Publish only a fully closed Parquet. Hardlink creation is atomic and
    # fails on an existing destination, including a concurrent writer.
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "table.parquet"
        writer = None
        try:
            for path in paths:
                reader = csv.open_csv(path, convert_options=options)
                if writer is None:
                    writer = pq.ParquetWriter(stage, reader.schema, compression="zstd")
                for batch in reader:
                    writer.write_batch(batch)
            if writer is None:
                raise ValueError("No inputs")
        finally:
            if writer is not None:
                writer.close()
        dest.hardlink_to(stage)
    return dest


def read_parquet(path, columns=None, *, filters=None):
    """Arrow projection, optional predicates in pyarrow.parquet filter notation."""
    import pyarrow.parquet as pq

    return pq.read_table(path, columns=columns, filters=filters, memory_map=True)


def duckdb_scan(path, columns, *, threads=2):
    """Return a projected Arrow table, leaving no global SQL connection behind."""
    import duckdb

    fields = ", ".join('"' + name.replace('"', '""') + '"' for name in columns)
    with duckdb.connect(config={"threads": threads}) as conn:
        return conn.sql(f"SELECT {fields} FROM read_parquet(?)", params=[str(path)]).to_arrow_table()


def polars_scan(path, columns):
    """Return a lazy frame. Apply predicates before collect()."""
    import polars as pl

    return pl.scan_parquet(path).select(columns)


def fits_columns(path, columns, *, ext=1, rows=None, engine="astropy"):
    """Read selected scalar columns into independent arrays. fitsio is optional."""
    if engine == "fitsio":
        import fitsio

        data = fitsio.read(str(path), ext=ext, columns=list(columns), rows=rows)
        return {name: data[name] for name in columns}
    if engine != "astropy":
        raise ValueError("Use astropy or fitsio")
    from astropy.io import fits

    with fits.open(path, mode="readonly", memmap=True) as hdus:
        data = hdus[ext].data
        part = slice(None) if rows is None else rows
        return {name: data[name][part].copy() for name in columns}


def _digest(path):
    before = path.stat()
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (
        after.st_size,
        after.st_mtime_ns,
        after.st_ino,
    ):
        raise OSError(f"File changed while hashing {path}")
    return digest


def sha256_manifest(paths, *, root=None, workers=4):
    """Return sorted POSIX paths and SHA-256 values. No manifest file is written."""
    base = Path(root).resolve() if root is not None else None
    paths = sorted({Path(p).resolve(strict=True) for p in paths})
    names = [(p.relative_to(base) if base else p).as_posix() for p in paths]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(sorted(zip(names, pool.map(_digest, paths), strict=True)))
