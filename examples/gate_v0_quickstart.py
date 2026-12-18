"""Quickstart example: batched Gate V0 triage across SIMBAD, Gaia DR4 NSS, arXiv, and local SkyDex.

Run `ot.refresh_skydex()` once first if you want local SkyDex FTS5 matching included.
"""

from __future__ import annotations

import pandas as pd

import observatory_turbo as ot


def main() -> None:
    cache = ot.Cache()
    try:
        targets = pd.DataFrame(
            [
                {
                    "name": "TOI-1408",
                    "ra": 313.511047,
                    "dec": 72.580646,
                    "source_id": "2275130045974715904",
                    "aliases": ["TOI 1408"],
                },
                {
                    "name": "HD 59756",
                    "ra": 112.9001,
                    "dec": -20.1234,
                    "source_id": "2929998559786665600",
                    "aliases": ["TIC 125297018"],
                },
            ]
        )
        triage = ot.gate_v0(targets, cache=cache, retries=1, timeout=45)
        print(triage.to_string(index=False))
        print("Source states:", triage.attrs.get("sources"))
        print("Cache stats:", cache.stats())
    finally:
        cache.close()


if __name__ == "__main__":
    main()
