"""Evaluate the chosen model (SYNTHETIC data) and save it."""

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score

from baseline import FEATURES, ROOT, load_split
from rules import CLASS_NAMES
from train_model import build_models

train, test = load_split()
x_test, y_test = test[FEATURES], test["quality_class"]

# Random Forest had the higher cross-validation score
model = build_models()["Random Forest"]
model.fit(train[FEATURES], train["quality_class"])
predicted = model.predict(x_test)

matrix = pd.DataFrame(
    confusion_matrix(y_test, predicted, labels=CLASS_NAMES),
    index=CLASS_NAMES, columns=["Good", "Moderate", "Poor", "Critical"],
)
print("Confusion matrix (rows = actual, columns = predicted):")
print(matrix.to_string())
print(f"\nTest macro F1: {f1_score(y_test, predicted, average='macro'):.3f}")

serious = ((y_test == "Critically Polluted")
           & pd.Series(predicted, index=y_test.index).isin(["Good", "Moderate"])).sum()
print(f"Critical rows predicted as Good or Moderate: {serious}")

result = permutation_importance(
    model, x_test, y_test, scoring="f1_macro", n_repeats=20, random_state=42
)
importance = pd.Series(result.importances_mean, index=FEATURES).sort_values(ascending=False)
print("\nFeature importance (drop in macro F1 when shuffled):")
print(importance.round(3).to_string())

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ConfusionMatrixDisplay.from_predictions(
    y_test, predicted, labels=CLASS_NAMES,
    display_labels=["Good", "Moderate", "Poor", "Critical"],
    ax=axes[0], colorbar=False,
)
axes[0].set_title("Confusion matrix")
importance.sort_values().plot.barh(ax=axes[1])
axes[1].set_title("Feature importance")
fig.suptitle("Random Forest on synthetic data")
fig.tight_layout()

(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "models").mkdir(exist_ok=True)
fig.savefig(ROOT / "reports" / "evaluation.png", dpi=120)
joblib.dump(model, ROOT / "models" / "model.joblib", compress=3)
print("\nSaved reports/evaluation.png and models/model.joblib")