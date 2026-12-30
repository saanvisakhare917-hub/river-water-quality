"""Train and compare two models on the SYNTHETIC dataset."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baseline import FEATURES, load_split


def build_models():
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "Random Forest": make_pipeline(
            RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=42)
        ),
    }


if __name__ == "__main__":
    train, test = load_split()
    x_train, y_train = train[FEATURES], train["quality_class"]
    x_test, y_test = test[FEATURES], test["quality_class"]

    for name, model in build_models().items():
        # Cross-validation: repeated practice tests inside the training data
        cv_scores = cross_val_score(
            model, x_train, y_train,
            groups=train["station"], cv=GroupKFold(n_splits=5), scoring="f1_macro",
        )
        model.fit(x_train, y_train)
        predicted = model.predict(x_test)

        print(f"\n{name}")
        print(f"  Cross-validation macro F1: {cv_scores.mean():.3f}")
        print(f"  Test accuracy: {accuracy_score(y_test, predicted):.3f}")
        print(f"  Test macro F1: {f1_score(y_test, predicted, average='macro'):.3f}")