"""Rule-based baseline on the SYNTHETIC dataset."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit

from rules import CLASS_NAMES, classify

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ["bod", "dissolved_oxygen", "ph", "nitrates"]


def load_split():
    """Return train and test rows. No station appears in both."""
    data = pd.read_csv(ROOT / "data" / "river_water_quality.csv")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_index, test_index = next(splitter.split(data, groups=data["station"]))
    return data.iloc[train_index], data.iloc[test_index]


if __name__ == "__main__":
    train, test = load_split()
    predicted = [classify(*row) for row in test[FEATURES].itertuples(index=False)]
    actual = test["quality_class"]

    print(f"Train rows: {len(train)}, test rows: {len(test)}")
    print(f"Test stations: {test['station'].nunique()}")
    print(f"Baseline accuracy: {accuracy_score(actual, predicted):.3f}")
    print(f"Baseline macro F1: {f1_score(actual, predicted, average='macro'):.3f}")
    print()
    print(classification_report(actual, predicted, labels=CLASS_NAMES, digits=3))