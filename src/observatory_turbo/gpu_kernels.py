"""Chunked shared-cadence periodograms, finite-support image stacks and grid scoring.

All functions return NumPy arrays. 'auto' selects CUDA when available. Specify
device='cpu' for reference runs and dtype='float64' for finalists.
"""

from __future__ import annotations

import math

import numpy as np


def _context(device, dtype, chunk_size):
    import torch

    if device in (None, "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if dtype not in ("float32", "float64") or chunk_size <= 0:
        raise ValueError("Use float32 or float64 and a positive chunk_size")
    dt = getattr(torch, dtype)

    def convert(x):
        if not torch.is_tensor(x):
            # FITS often stores big-endian arrays and views with non-native strides.
            x = np.ascontiguousarray(x, dtype=dtype)
        return torch.as_tensor(x, device=device, dtype=dt).detach()

    return torch, convert


def _check_finite(torch, *arrays):
    if any(not torch.isfinite(a).all() for a in arrays):
        raise ValueError("Mask nonfinite samples before scoring")


def gpu_lomb_scargle_batch(t, y, dy, freqs, *, device="auto", dtype="float64", chunk_size=1024):
    """Floating-mean, one-harmonic weighted GLS power with standard normalization.

    t[N] and frequencies[F] in reciprocal units, y[B,N] or y[N], positive dy
    broadcastable to y or None. Output [B,F], NaN for constant or singular cases.
    """
    torch, cast = _context(device, dtype, chunk_size)
    # Subtract a time origin in double before any float32 conversion.
    t = np.asarray(t, dtype=np.float64)
    if t.ndim != 1 or t.size < 3:
        raise ValueError("Expected at least 3 shared epochs")
    times, flux, f = cast(t - t[0]), cast(y), cast(freqs)
    if flux.ndim == 1:
        flux = flux[None, :]
    if flux.ndim != 2 or flux.shape[1] != t.size or f.ndim != 1 or not len(f):
        raise ValueError("Expected y[B,N] and freqs[F]")
    err = torch.ones_like(flux[:1]) if dy is None else cast(dy)
    if err.ndim == 1:
        err = err[None, :]
    if err.ndim != 2 or err.shape[0] not in (1, len(flux)) or err.shape[1] not in (1, t.size):
        raise ValueError("Bad uncertainty shape")
    _check_finite(torch, times, flux, f, err)
    if (err <= 0).any():
        raise ValueError("Uncertainties must be positive")
    w = err.expand(-1, t.size).reciprocal().square()
    w = w / w.sum(1, keepdim=True)
    flux = flux - flux[:, :1]
    centered = flux - (w * flux).sum(1, keepdim=True)
    wy = w * centered
    var = (wy * centered).sum(1, keepdim=True)
    out = np.empty((len(flux), len(f)), dtype=dtype)
    eps = 32 * torch.finfo(f.dtype).eps
    for start in range(0, len(f), chunk_size):
        phase = (2 * math.pi * f[start : start + chunk_size, None]) * times
        co, si = phase.cos(), phase.sin()
        c, s = w @ co.T, w @ si.T
        cc = w @ (co * co).T - c.square()
        ss = w @ (si * si).T - s.square()
        cs = w @ (co * si).T - c * s
        yc, ys = wy @ co.T, wy @ si.T
        det = cc * ss - cs.square()
        power = (ss * yc.square() + cc * ys.square() - 2 * cs * yc * ys) / (det * var)
        ok = (det > eps * (cc + ss).square()) & (var > 0) & (cc > 0) & (ss > 0)
        out[:, start : start + len(co)] = torch.where(ok, power, torch.nan).cpu().numpy()
    return out


def gpu_shift_and_stack(
    cube,
    vx_grid,
    vy_grid,
    dt,
    *,
    device="auto",
    dtype="float32",
    chunk_size=64,
    min_weight=1.0,
    peak_only=False,
    return_weight=False,
):
    """Bilinear, non-wrapping mean at (x+vx*dt,y+vy*dt). NaN/Inf pixels have zero weight.

    Use paired velocities (or flattened meshgrid) in pixels per time unit. Returns
    [V,H,W] or [V] peaks. Optionally also return the fractional exposure map.
    """
    torch, cast = _context(device, dtype, chunk_size)
    data, vx, vy, times = map(cast, (cube, vx_grid, vy_grid, dt))
    if data.ndim != 3 or times.ndim != 1 or len(times) != data.shape[0]:
        raise ValueError("Need cube[T,H,W] and offsets dt[T]")
    if vx.ndim != 1 or vx.shape != vy.shape or not len(vx) or min(data.shape) < 1:
        raise ValueError("Use nonempty paired velocity vectors")
    if min_weight <= 0 or (peak_only and return_weight):
        raise ValueError("Positive min_weight required. Return weights only with full images.")
    _check_finite(torch, vx, vy, times)
    nt, h, w = data.shape
    valid = torch.isfinite(data)
    planes = torch.stack((torch.where(valid, data, 0), valid.to(data.dtype)), dim=1)
    y, x = torch.meshgrid(
        torch.arange(h, device=data.device, dtype=data.dtype),
        torch.arange(w, device=data.device, dtype=data.dtype),
        indexing="ij",
    )
    xy = torch.stack((x, y), dim=-1)
    scale = cast([2.0 / w, 2.0 / h])
    velocities = torch.stack((vx, vy), dim=1)
    out = np.empty((len(vx),) if peak_only else (len(vx), h, w), dtype=dtype)
    weights = np.empty_like(out) if return_weight else None
    # Cap the largest sampling grids even when callers use full-size images.
    chunk_size = min(chunk_size, max(1, 4_000_000 // (nt * h * w)))
    for i in range(0, len(vx), chunk_size):
        v = velocities[i : i + chunk_size]
        # Batch on time, concatenate hypotheses along output rows. No cube replication.
        offsets = times[:, None, None, None, None] * v[None, :, None, None, :]
        grid = (xy + offsets + 0.5) * scale - 1
        images = torch.nn.functional.grid_sample(
            planes,
            grid.reshape(nt, -1, w, 2),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        ).reshape(nt, 2, len(v), h, w)
        sums, support = images.sum(0)
        tol = 8 * torch.finfo(data.dtype).eps * min_weight
        mean = torch.where(support >= min_weight - tol, sums / support, torch.nan)
        if peak_only:
            mean = torch.where(torch.isfinite(mean), mean, -torch.inf).amax((1, 2))
            mean = torch.where(mean == -torch.inf, torch.nan, mean)
        out[i : i + len(v)] = mean.cpu().numpy()
        if return_weight:
            weights[i : i + len(v)] = support.cpu().numpy()
    return (out, weights) if return_weight else out


def gpu_grid_chi2(
    obs,
    inv_cov_or_err,
    templates,
    *,
    device="auto",
    dtype="float64",
    chunk_size=4096,
    matched_filter=False,
):
    """Score observations [B,N] or [N] vs templates [M,N] -> [B,M].

    Supply positive standard errors [N] or a symmetric positive-definite precision
    matrix [N,N]. matched_filter=True returns signed whitened dot / template norm.
    """
    torch, cast = _context(device, dtype, chunk_size)
    y, metric = cast(obs), cast(inv_cov_or_err)
    if y.ndim == 1:
        y = y[None, :]
    if y.ndim != 2 or not len(y) or not y.shape[1]:
        raise ValueError("Expected observations [B,N]")
    n = y.shape[1]
    _check_finite(torch, y, metric)
    if metric.shape == (n,) and (metric > 0).all():

        def whiten(a):
            return a / metric
    elif metric.shape == (n, n) and torch.allclose(metric, metric.T):
        chol = torch.linalg.cholesky(metric)

        def whiten(a):
            return a @ chol
    else:
        raise ValueError("Need positive errors [N] or symmetric precision [N,N]")
    # A common offset reduces cancellation when observations share a large DC level.
    origin = 0 if matched_filter else y[:1]
    a = whiten(y - origin)
    aa = a.square().sum(1, keepdim=True)
    out = np.empty((len(y), len(templates)), dtype=dtype)
    for start in range(0, len(templates), chunk_size):
        models = cast(templates[start : start + chunk_size])
        if models.ndim != 2 or models.shape[1] != n:
            raise ValueError("Expected templates [M,N]")
        _check_finite(torch, models)
        b = whiten(models - origin)
        ab = a @ b.T
        bb = b.square().sum(1)
        if matched_filter:
            score = torch.where(bb > 0, ab / bb.sqrt(), torch.nan)
        else:
            score = aa + bb - 2 * ab
            # Re-evaluate near-cancellations directly in the original coordinates.
            close = (score <= 32 * torch.finfo(y.dtype).eps * (aa + bb)).nonzero()
            for pairs in close.split(4096):
                if len(pairs):
                    u, v = pairs.T
                    score[u, v] = whiten(y[u] - models[v]).square().sum(1)
        out[:, start : start + len(b)] = score.cpu().numpy()
    return out
