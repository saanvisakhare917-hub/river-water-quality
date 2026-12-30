"""Create a SYNTHETIC river water quality dataset. It is not real monitoring data."""

from pathlib import Path

import numpy as np
import pandas as pd

from rules import classify

SEED = 42
RIVERS = [
    "Ganga", "Yamuna", "Godavari", "Krishna", "Narmada",
    "Kaveri", "Mahanadi", "Tapi", "Sabarmati", "Brahmaputra",
]
STATIONS_PER_RIVER = 12
YEARS = range(2015, 2025)
OUTPUT = Path(__file__).resolve().parent.parent / "data" / "river_water_quality.csv"


def generate():
    rng = np.random.default_rng(SEED)
    # Pollution levels are handed out at random, so they say nothing about real rivers
    base_levels = rng.permutation(np.linspace(0.10, 0.80, len(RIVERS)))
    rows = []

    for river, base in zip(RIVERS, base_levels):
        trend = rng.uniform(-0.015, 0.015)  # yearly improvement or worsening

        for number in range(1, STATIONS_PER_RIVER + 1):
            # Downstream stations (higher numbers) tend to be dirtier
            offset = (number - 6.5) * 0.025 + rng.normal(0, 0.05)

            for year in YEARS:
                level = base + offset + trend * (year - 2019.5) + rng.normal(0, 0.03)
                level = float(np.clip(level, 0, 1))

                # "True" values that move together with the pollution level
                bod = 1.0 * np.exp(3.4 * level + rng.normal(0, 0.25))
                do = 8.6 - 1.6 * np.log(max(bod, 1)) + rng.normal(0, 0.4)
                nitrates = 2.5 * np.exp(2.6 * level + rng.normal(0, 0.4))
                ph = rng.normal(7.6, 0.3)
                if rng.random() < 0.03:  # occasional acidic or alkaline event
                    ph += rng.choice([-1.8, 1.6])

                # Label first ...
                label = classify(bod, do, ph, nitrates)

                # ... then add measurement noise
                bod *= rng.normal(1, 0.10)
                do += rng.normal(0, 0.25)
                ph += rng.normal(0, 0.10)
                nitrates *= rng.normal(1, 0.10)

                rows.append({
                    "river": river,
                    "station": f"{river.upper()}_S{number:02d}",
                    "year": year,
                    "bod": round(float(np.clip(bod, 0.5, 80)), 2),
                    "dissolved_oxygen": round(float(np.clip(do, 0, 12)), 2),
                    "ph": round(float(np.clip(ph, 4.5, 10.5)), 2),
                    "nitrates": round(float(np.clip(nitrates, 0, 100)), 2),
                    "quality_class": label,
                })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    data = generate()
    OUTPUT.parent.mkdir(exist_ok=True)
    data.to_csv(OUTPUT, index=False)
    print(f"Saved {len(data)} rows to data/{OUTPUT.name}")
    print(data["quality_class"].value_counts())
    print((data["quality_class"].value_counts(normalize=True) * 100).round(1))