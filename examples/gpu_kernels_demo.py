"""Quickstart example: GPU/CPU GLS, shift-and-stack, and matched-filter chi2."""

from __future__ import annotations

import numpy as np

import observatory_turbo as ot


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. Weighted floating-mean Generalized Lomb-Scargle
    t = np.linspace(0.0, 27.0, 400)
    freqs = np.linspace(0.1, 5.0, 2000)
    y = np.vstack([np.sin(2 * np.pi * 1.37 * t) + 0.1 * rng.normal(size=t.size) for _ in range(8)])
    dy = np.full_like(t, 0.1)
    power = ot.gpu_lomb_scargle_batch(t, y, dy, freqs)
    print(f"GLS peak freq={freqs[int(np.argmax(power[0]))]:.4f} d^-1 (true=1.3700)")

    # 2. Bilinear shift-and-stack of a moving synthetic point source
    n_frames, h, w = 24, 21, 21
    dt = np.linspace(-0.5, 0.5, n_frames)
    vx_true, vy_true = 2.5, -1.5
    yy, xx = np.mgrid[0:h, 0:w]
    cube = rng.normal(0.0, 0.05, size=(n_frames, h, w)).astype(np.float32)
    for i, dti in enumerate(dt):
        cx, cy = 10.0 + vx_true * dti, 10.0 + vy_true * dti
        cube[i] += 3.0 * np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / 1.1**2)
    vx_grid, vy_grid = np.meshgrid(np.linspace(-4, 4, 33), np.linspace(-4, 4, 33))
    vx_flat, vy_flat = vx_grid.ravel(), vy_grid.ravel()
    peaks = ot.gpu_shift_and_stack(cube, vx_flat, vy_flat, dt, min_weight=0.8 * n_frames, peak_only=True)
    best = int(np.argmax(peaks))
    print(
        f"Shift-and-stack best (vx, vy)=({vx_flat[best]:.2f}, {vy_flat[best]:.2f}) "
        f"(true=({vx_true:.2f}, {vy_true:.2f}))"
    )

    # 3. Batched chi2 scoring
    templates = rng.normal(size=(64, 128))
    obs = templates[[3, 17]] + rng.normal(0.0, 0.05, size=(2, 128))
    chi2 = ot.gpu_grid_chi2(obs, np.full(128, 0.05), templates)
    print("Best template indices:", np.argmin(chi2, axis=1).tolist(), "(true=[3, 17])")


if __name__ == "__main__":
    main()
