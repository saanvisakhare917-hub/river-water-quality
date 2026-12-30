"""Explore the SYNTHETIC river water quality dataset."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from rules import CLASS_NAMES

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ["bod", "dissolved_oxygen", "ph", "nitrates"]

data = pd.read_csv(ROOT / "data" / "river_water_quality.csv")

print("Rows and columns:", data.shape)
print("\nMissing values:")
print(data.isna().sum())
print("\nMedian readings by class:")
print(data.groupby("quality_class")[FEATURES].median().reindex(CLASS_NAMES).round(2))
rank_corr = data["bod"].rank().corr(data["dissolved_oxygen"].rank())
print(f"\nRank correlation between BOD and DO: {rank_corr:.2f}")

fig, axes = plt.subplots(2, 3, figsize=(14, 8))

counts = data["quality_class"].value_counts().reindex(CLASS_NAMES)
axes[0, 0].bar(["Good", "Moderate", "Poor", "Critical"], counts)
axes[0, 0].set_title("Rows per class")

for ax, column in zip([axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]], FEATURES):
    ax.hist(data[column], bins=40)
    ax.set_title(column)

axes[1, 2].scatter(data["bod"], data["dissolved_oxygen"], s=8, alpha=0.4)
axes[1, 2].set_xscale("log")
axes[1, 2].set_xlabel("BOD (mg/L, log scale)")
axes[1, 2].set_ylabel("DO (mg/L)")
axes[1, 2].set_title("DO against BOD")

fig.suptitle("Synthetic data, not real river measurements")
fig.tight_layout()

output = ROOT / "reports" / "exploration.png"
output.parent.mkdir(exist_ok=True)
fig.savefig(output, dpi=120)
print("\nSaved chart to reports/exploration.png")