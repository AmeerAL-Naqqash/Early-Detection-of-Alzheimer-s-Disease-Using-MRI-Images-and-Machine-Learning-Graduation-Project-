"""
Early Alzheimer's disease / MCI detection from imaging-derived features.

Research use only: this is not a diagnostic tool.

The script runs nested cross-validation (inner loop tunes settings, outer loop
tests) with all preprocessing inside the pipeline, so nothing leaks from test
folds into training.

Examples
--------
    python ad_early_detection_ml.py --demo
    python ad_early_detection_ml.py --csv features.csv --negative CN --positive MCI,AD
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=UserWarning)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", help="Path to the feature table (CSV).")
    p.add_argument("--demo", action="store_true", help="Generate and use synthetic data.")
    p.add_argument("--out", default="ad_ml_output", help="Output folder.")
    p.add_argument("--id-col", default="subject_id")
    p.add_argument("--label-col", default="label")
    p.add_argument("--group-col", default=None, help="Column identifying the person (for repeated scans).")
    p.add_argument("--negative", default="CN", help="Comma-separated labels for the negative class.")
    p.add_argument("--positive", default="MCI,AD", help="Comma-separated labels for the positive class.")
    p.add_argument("--exclude-cols", default="age,sex,site,education",
                   help="Comma-separated non-feature columns to ignore.")
    p.add_argument("--model", choices=["logreg", "svm", "rf"], default="logreg")
    p.add_argument("--outer", type=int, default=5, help="Outer CV folds.")
    p.add_argument("--inner", type=int, default=5, help="Inner CV folds (tuning).")
    p.add_argument("--repeats", type=int, default=3, help="Repeats of the outer CV.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--shuffle-labels", action="store_true",
                   help="Permute labels as a sanity check (expect AUC near 0.5).")
    return p.parse_args()


def write_demo_csv(path, seed):
    """Create a synthetic dataset that mimics ROI-wise ALFF/fALFF/ReHo features."""
    rng = np.random.default_rng(seed)
    X, y = make_classification(
        n_samples=120, n_features=200, n_informative=12, n_redundant=10,
        weights=[0.55, 0.45], class_sep=0.9, flip_y=0.05, random_state=seed,
    )
    X[rng.random(X.shape) < 0.01] = np.nan  # a few missing values to test imputation
    cols = [f"ROI{i:03d}_{m}" for m in ("ALFF", "fALFF", "ReHo") for i in range(1, 68)][:200]
    df = pd.DataFrame(X, columns=cols)
    df.insert(0, "subject_id", [f"sub-{i:03d}" for i in range(len(df))])
    df.insert(1, "label", np.where(y == 1, "AD", "CN"))
    df["age"] = rng.integers(60, 85, len(df))
    df["sex"] = rng.integers(0, 2, len(df))
    df.to_csv(path, index=False)
    return path


def load_data(args):
    df = pd.read_csv(args.csv)
    for col in (args.id_col, args.label_col):
        if col not in df.columns:
            sys.exit(f"Column '{col}' not found. Available: {list(df.columns)[:10]} ...")

    neg = [s.strip() for s in args.negative.split(",") if s.strip()]
    pos = [s.strip() for s in args.positive.split(",") if s.strip()]
    labels = df[args.label_col].astype(str).str.strip()
    keep = labels.isin(neg + pos)
    if keep.sum() == 0:
        sys.exit(f"No rows match labels {neg + pos}. Labels present: {sorted(labels.unique())}")
    dropped = (~keep).sum()
    df, labels = df[keep].reset_index(drop=True), labels[keep].reset_index(drop=True)
    y = labels.isin(pos).astype(int).to_numpy()

    groups = df[args.group_col].astype(str).to_numpy() if args.group_col else None

    non_features = {args.id_col, args.label_col}
    if args.group_col:
        non_features.add(args.group_col)
    non_features |= {c.strip() for c in args.exclude_cols.split(",") if c.strip()}
    feats = df.drop(columns=[c for c in non_features if c in df.columns])
    feats = feats.select_dtypes(include=[np.number])
    # Unsupervised clean-up only (does not use labels, so no leakage):
    feats = feats.dropna(axis=1, how="all")
    feats = feats.loc[:, feats.std(skipna=True) > 0]

    print(f"Participants/rows used : {len(df)} (dropped {dropped} with other labels)")
    print(f"Negative class {neg}   : {(y == 0).sum()}")
    print(f"Positive class {pos}   : {(y == 1).sum()}")
    print(f"Features               : {feats.shape[1]}")
    if args.shuffle_labels:
        y = np.random.default_rng(args.seed).permutation(y)
        print("!! Labels shuffled for sanity check !!")
    return feats.to_numpy(dtype=float), y, groups, list(feats.columns), df[args.id_col].to_numpy()


def build_model(name, n_features, seed):
    if name == "logreg":
        clf = LogisticRegression(solver="liblinear", class_weight="balanced", max_iter=2000)
        grid = {"clf__C": [0.01, 0.1, 1, 10]}
    elif name == "svm":
        clf = SVC(kernel="linear", class_weight="balanced")
        grid = {"clf__C": [0.01, 0.1, 1, 10]}
    else:
        clf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                     random_state=seed, n_jobs=1)
        grid = {"clf__max_depth": [3, 5, None]}

    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("select", SelectKBest(score_func=f_classif)),
        ("clf", clf),
    ])
    ks = sorted({min(k, n_features) for k in (10, 25, 50, 100, 200)})
    grid["select__k"] = ks
    return pipe, grid


def make_splitter(n_splits, seed, groups):
    if groups is None:
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def get_scores(estimator, X):
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1]
    return estimator.decision_function(X)


def fold_metrics(y_true, y_pred, score):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "auc": roc_auc_score(y_true, score),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "sensitivity": tp / (tp + fn) if (tp + fn) else np.nan,
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
    }


def _plain(v):
    """Convert numpy scalars to plain Python values so they can be saved as JSON."""
    return v.item() if hasattr(v, "item") else v


def run_nested_cv(X, y, groups, args):
    pipe, grid = build_model(args.model, X.shape[1], args.seed)
    rows = []
    oof_scores = np.full(len(y), np.nan)  # out-of-fold scores from repeat 0 (for ROC plot)

    for rep in range(args.repeats):
        outer = make_splitter(args.outer, args.seed + rep, groups)
        for fold, (tr, te) in enumerate(outer.split(X, y, groups), start=1):
            inner = make_splitter(args.inner, args.seed + 1000 + rep, groups)
            gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner,
                              n_jobs=args.n_jobs, refit=True)
            gs.fit(X[tr], y[tr], groups=None if groups is None else groups[tr])

            score = get_scores(gs.best_estimator_, X[te])
            pred = gs.best_estimator_.predict(X[te])
            m = fold_metrics(y[te], pred, score)
            params = {k: _plain(v) for k, v in gs.best_params_.items()}
            m.update({"repeat": rep + 1, "fold": fold, "inner_auc": gs.best_score_,
                      "best_params": json.dumps(params)})
            rows.append(m)
            if rep == 0:
                oof_scores[te] = score
            print(f"  repeat {rep + 1} fold {fold}: AUC={m['auc']:.3f}  "
                  f"BalAcc={m['balanced_accuracy']:.3f}  Sens={m['sensitivity']:.3f}  Spec={m['specificity']:.3f}")
    return pd.DataFrame(rows), oof_scores


def fit_final_model(X, y, groups, feature_names, args):
    """Fit on all data for DESCRIPTIVE purposes (top features). Not a performance estimate."""
    pipe, grid = build_model(args.model, X.shape[1], args.seed)
    gs = GridSearchCV(pipe, grid, scoring="roc_auc",
                      cv=make_splitter(args.inner, args.seed, groups), n_jobs=args.n_jobs, refit=True)
    gs.fit(X, y, groups=groups)
    best = gs.best_estimator_
    names = np.asarray(feature_names)[best.named_steps["select"].get_support()]
    clf = best.named_steps["clf"]
    if hasattr(clf, "coef_"):
        w = np.ravel(clf.coef_)
    elif hasattr(clf, "feature_importances_"):
        w = clf.feature_importances_
    else:
        return best, None
    imp = pd.DataFrame({"feature": names, "weight": w})
    imp = imp.reindex(imp.weight.abs().sort_values(ascending=False).index)
    return best, imp


def save_roc(y, oof_scores, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mask = ~np.isnan(oof_scores)
    fpr, tpr, _ = roc_curve(y[mask], oof_scores[mask])
    auc = roc_auc_score(y[mask], oof_scores[mask])
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, lw=2, label=f"Out-of-fold ROC (AUC = {auc:.2f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    plt.xlabel("False positive rate (1 - specificity)")
    plt.ylabel("True positive rate (sensitivity)")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.demo:
        args.csv = str(write_demo_csv(out / "demo_features.csv", args.seed))
        args.negative, args.positive = "CN", "AD"
        print(f"Demo data written to {args.csv}")
    if not args.csv:
        sys.exit("Provide --csv <file> or use --demo.")

    print("\n*** RESEARCH USE ONLY: not a diagnostic tool ***\n")
    X, y, groups, feature_names, _ = load_data(args)

    min_class = np.bincount(y).min()
    if min_class < args.outer:
        sys.exit(f"Smallest class has {min_class} samples, fewer than --outer={args.outer}. Reduce --outer.")

    print(f"\nNested CV: model={args.model}, outer={args.outer}, inner={args.inner}, repeats={args.repeats}")
    results, oof = run_nested_cv(X, y, groups, args)

    metrics = ["auc", "balanced_accuracy", "sensitivity", "specificity"]
    summary = {m: {"mean": float(results[m].mean()), "sd": float(results[m].std(ddof=1))} for m in metrics}
    print("\nPerformance (mean ± SD across outer folds):")
    for m in metrics:
        print(f"  {m:<18}: {summary[m]['mean']:.3f} ± {summary[m]['sd']:.3f}")

    results.to_csv(out / "fold_results.csv", index=False)
    with open(out / "summary.json", "w") as f:
        json.dump({"args": vars(args), "n": int(len(y)), "n_features": int(X.shape[1]),
                   "performance": summary}, f, indent=2, default=str)
    save_roc(y, oof, out / "roc_curve.png", f"{args.model.upper()} (nested CV, repeat 1)")

    best, imp = fit_final_model(X, y, groups, feature_names, args)
    joblib.dump(best, out / "final_model.joblib")
    if imp is not None:
        imp.to_csv(out / "top_features.csv", index=False)
        print("\nTop features in the final model (descriptive only):")
        print(imp.head(10).to_string(index=False))

    print(f"\nOutputs saved in: {out.resolve()}")


if __name__ == "__main__":
    main()
