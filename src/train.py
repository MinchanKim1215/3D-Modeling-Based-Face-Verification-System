"""Train the same-person classifier on the pair dataset and report its accuracy.

The scaler and the random forest are saved together as one sklearn Pipeline, so
inference can never apply a scaler the model was not trained with.

    python src/train.py
"""

import argparse
from pathlib import Path

import joblib
import matplotlib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURES

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def build_model(seed: int):
    return make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=100, random_state=seed))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=Path("data/face_comparison_dataset.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/face_verifier.joblib"))
    parser.add_argument("--figures", type=Path, default=Path("docs/figures"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    X, y = df[FEATURES], df["label"]
    print(f"{len(df)} pairs ({int(y.sum())} same, {int((1 - y).sum())} different)")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    scores = cross_validate(build_model(args.seed), X, y, cv=cv, scoring=["accuracy", "roc_auc"])
    print(f"5-fold CV  accuracy {scores['test_accuracy'].mean():.3f} ± {scores['test_accuracy'].std():.3f}"
          f"  ROC-AUC {scores['test_roc_auc'].mean():.3f} ± {scores['test_roc_auc'].std():.3f}")

    print("single-feature ROC-AUC:")
    for name in FEATURES:
        higher_is_same = name in ("cos_sim", "icp_fitness")
        print(f"  {name:14s} {roc_auc_score(y, X[name] if higher_is_same else -X[name]):.3f}")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=args.seed, stratify=y)
    model = build_model(args.seed).fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]
    print(f"hold-out   accuracy {accuracy_score(y_te, model.predict(X_te)):.3f}  ROC-AUC {roc_auc_score(y_te, proba):.3f}")

    args.figures.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ConfusionMatrixDisplay.from_estimator(model, X_te, y_te, display_labels=["different", "same"],
                                          cmap="Blues", colorbar=False, ax=axes[0])
    axes[0].set_title("Hold-out confusion matrix (20%)")
    importances = pd.Series(model[-1].feature_importances_, index=FEATURES).sort_values()
    importances.plot.barh(ax=axes[1], color="#378ADD")
    axes[1].set_title("Random forest feature importance")
    fig.tight_layout()
    fig.savefig(args.figures / "classifier_results.png", dpi=150)

    final = build_model(args.seed).fit(X, y)   # deploy on all pairs
    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, args.model)
    print(f"saved {args.model}")


if __name__ == "__main__":
    main()
