"""Analyze train-only PDE features and compare PDE/Swin3D fusion on RWF-2000."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


BASE_FEATURES = {
    "motion_mean",
    "motion_p95",
    "motion_frame_mean_mean",
    "motion_frame_mean_p95",
    "valid_motion_fraction",
    "fallback_rate",
    "nis_mean",
    "nis_p95",
    "nis_ratio_mean",
    "nis_ratio_p95",
    "innovation_rmse",
    "parameter_bound_hit_rate",
    "diffusion_uncertainty_mean",
    "lambda_uncertainty_mean",
    "log_diffusion_uncertainty_mean",
    "log_diffusion_uncertainty_final",
    "log_decay_uncertainty_mean",
    "log_decay_uncertainty_final",
}
MODEL_C_VALUES = (0.01, 0.1, 1.0, 10.0)
FUSION_PDE_FEATURES = ("nis_ratio_mean", "nis_ratio_p95", "innovation_rmse", "motion_p95")


def _feature_columns(frame: pd.DataFrame) -> list[str]:
    columns = []
    for column in frame.columns:
        if column in BASE_FEATURES or column == "ekf_updates":
            columns.append(column)
        elif column.startswith(("u_", "v_", "diffusion_", "lambda_")):
            columns.append(column)
    if not columns:
        raise ValueError("No expected numeric PDE feature columns were found")
    numeric = frame[columns].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy()).all():
        bad = numeric.columns[numeric.isna().any()].tolist()
        raise ValueError(f"PDE feature matrix has missing/non-finite values: {bad}")
    return columns


def _load_features(path: Path, validation_path: Path) -> tuple[pd.DataFrame, list[str]]:
    report = json.loads(validation_path.read_text(encoding="utf-8"))
    if not report.get("valid"):
        raise ValueError(f"Phase 13 feature cache is not valid: {report}")
    frame = pd.read_csv(path)
    required = {"relative_path", "split", "label", "label_name", "is_eligible", "status"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Feature table missing columns: {sorted(missing)}")
    frame = frame.loc[frame["is_eligible"].astype(bool) & frame["status"].eq("ok")].copy()
    if frame["relative_path"].duplicated().any():
        raise ValueError("Eligible PDE feature table contains duplicate video paths")
    frame["label"] = frame["label"].astype(int)
    if not frame["label"].isin([0, 1]).all():
        raise ValueError("RWF labels must be binary 0/1")
    if set(frame["split"].unique()) != {"train", "validation", "test"}:
        raise ValueError(f"Expected train/validation/test splits, got {frame['split'].value_counts().to_dict()}")
    columns = _feature_columns(frame)
    return frame, columns


def _load_predictions(path: Path, expected_split: str, features: pd.DataFrame) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"relative_path", "label", "violent_probability"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Swin3D predictions missing columns: {sorted(missing)}")
    if frame["relative_path"].duplicated().any():
        raise ValueError(f"Swin3D {expected_split} predictions contain duplicate paths")
    if "split" in frame and not frame["split"].astype(str).eq(expected_split).all():
        found = frame["split"].astype(str).value_counts().to_dict()
        raise ValueError(f"Swin3D file expected split {expected_split}, found {found}")
    frame["label"] = frame["label"].astype(int)
    frame["violent_probability"] = pd.to_numeric(frame["violent_probability"], errors="coerce")
    if frame["violent_probability"].isna().any() or not frame["violent_probability"].between(0, 1).all():
        raise ValueError(f"Swin3D {expected_split} probabilities are invalid")
    feature_keys = features[["relative_path", "split", "label"]].rename(
        columns={"split": "feature_split", "label": "feature_label"}
    )
    merged = frame.merge(
        feature_keys,
        on="relative_path",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if not merged["_merge"].eq("both").all():
        missing_paths = merged.loc[merged["_merge"] != "both", "relative_path"].head().tolist()
        raise ValueError(f"Swin3D predictions do not map to eligible PDE rows: {missing_paths}")
    if not merged["feature_split"].eq(expected_split).all():
        raise ValueError(f"Swin3D {expected_split} predictions include another split")
    if not (merged["label"] == merged["feature_label"]).all():
        raise ValueError(f"Swin3D labels disagree with PDE feature labels on {expected_split}")
    return merged.drop(columns=["_merge", "feature_split", "feature_label"])


def _metrics(y_true: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, Any]:
    prediction = (probability >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
    return {
        "num_clips": int(len(y_true)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "precision_violent": float(precision_score(y_true, prediction, zero_division=0)),
        "recall_violent": float(recall_score(y_true, prediction, zero_division=0)),
        "f1_violent": float(f1_score(y_true, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "specificity_nonviolent": float(tn / max(1, tn + fp)),
        "false_alarm_rate_nonviolent": float(fp / max(1, tn + fp)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _best_threshold(y_true: np.ndarray, probability: np.ndarray) -> float:
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], probability)))
    scored = [
        (float(f1_score(y_true, probability >= threshold, zero_division=0)), float(threshold))
        for threshold in candidates
    ]
    best_f1 = max(item[0] for item in scored)
    tied = [threshold for score, threshold in scored if np.isclose(score, best_f1)]
    return min(tied, key=lambda threshold: (abs(threshold - 0.5), threshold))


def _prediction_frame(paths: pd.Series, y_true: np.ndarray, probability: np.ndarray, threshold: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "relative_path": paths.to_numpy(),
            "label": y_true,
            "violent_probability": probability,
            "decision_threshold": threshold,
            "prediction": (probability >= threshold).astype(np.int64),
        }
    )


def _feature_analysis(train: pd.DataFrame, feature_columns: list[str], output: Path) -> pd.DataFrame:
    y = train["label"].to_numpy(dtype=np.int64)
    rows = []
    for column in feature_columns:
        values = train[column].to_numpy(dtype=np.float64)
        auc = float(roc_auc_score(y, values))
        rows.append(
            {
                "feature": column,
                "auc_train": auc,
                "direction_free_auc_train": max(auc, 1.0 - auc),
                "violent_train_mean": float(values[y == 1].mean()),
                "nonviolent_train_mean": float(values[y == 0].mean()),
                "violent_train_median": float(np.median(values[y == 1])),
                "nonviolent_train_median": float(np.median(values[y == 0])),
            }
        )
    table = pd.DataFrame(rows).sort_values(
        ["direction_free_auc_train", "feature"], ascending=[False, True]
    )
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "single_feature_auc_train.csv", index=False)
    top = table.head(min(12, len(table))).sort_values("direction_free_auc_train")
    fig, axis = plt.subplots(figsize=(10, max(5, 0.38 * len(top))))
    axis.barh(top["feature"], top["direction_free_auc_train"], color="#4263a5")
    axis.axvline(0.5, color="#555555", linewidth=1, linestyle="--")
    axis.set_xlim(0.45, 1.0)
    axis.set_xlabel("Direction-free ROC AUC (RWF train only)")
    axis.set_title("Single-feature PDE discrimination on training split")
    fig.tight_layout()
    fig.savefig(output / "single_feature_auc_train.png", dpi=160)
    plt.close(fig)

    selected = table.head(min(6, len(table)))["feature"].tolist()
    means = train[selected].mean()
    stds = train[selected].std().replace(0, 1.0)
    standardized = (train[selected] - means) / stds
    fig, axis = plt.subplots(figsize=(max(10, 1.8 * len(selected)), 6))
    positions = np.arange(1, len(selected) + 1)
    nonviolent_groups = [
        standardized.loc[train["label"] == 0, feature].to_numpy() for feature in selected
    ]
    violent_groups = [
        standardized.loc[train["label"] == 1, feature].to_numpy() for feature in selected
    ]
    axis.boxplot(
        nonviolent_groups,
        positions=positions - 0.14,
        widths=0.24,
        patch_artist=True,
        boxprops={"facecolor": "#8fb8de"},
        medianprops={"color": "#17365d"},
    )
    axis.boxplot(
        violent_groups,
        positions=positions + 0.14,
        widths=0.24,
        patch_artist=True,
        boxprops={"facecolor": "#e99a87"},
        medianprops={"color": "#7b241c"},
    )
    axis.plot([], [], color="#8fb8de", linewidth=8, label="Nonviolent")
    axis.plot([], [], color="#e99a87", linewidth=8, label="Violent")
    axis.legend(loc="best")
    axis.set_xticks(positions, selected, rotation=45, ha="right")
    axis.set_ylabel("Standardized feature value (statistics from train only)")
    axis.set_title("Top PDE features by label on RWF training split")
    fig.tight_layout()
    fig.savefig(output / "top_feature_train_distributions.png", dpi=160)
    plt.close(fig)
    return table


def _write_result_paragraph(metrics: pd.DataFrame, output_path: Path) -> None:
    by_name = metrics.set_index("model")
    swin = by_name.loc["Swin3D-T"]
    pde = by_name.loc["PDE-only logistic"]
    fusion = by_name.loc["Swin3D-T + compact PDE logistic"]
    f1_delta = float(fusion["f1_violent"] - swin["f1_violent"])
    auc_delta = float(fusion["roc_auc"] - swin["roc_auc"])
    change = f"changed violent-class F1 by {f1_delta:+.3f} and ROC AUC by {auc_delta:+.3f}"
    paragraph = (
        "On the untouched RWF-2000 official test split (400 eligible clips), the "
        f"Swin3D-T baseline achieved violent-class F1 {swin['f1_violent']:.3f} "
        f"and ROC AUC {swin['roc_auc']:.3f}. The PDE-only logistic model achieved "
        f"F1 {pde['f1_violent']:.3f} and ROC AUC {pde['roc_auc']:.3f}; the "
        f"the five-feature, cross-validated Swin3D-T + PDE stack achieved F1 {fusion['f1_violent']:.3f} "
        f"and ROC AUC {fusion['roc_auc']:.3f}. Relative to Swin3D-T, fusion {change}. "
        "This is one held-out RWF test set and a small validation-fitted stack; it "
        "does not establish cross-dataset benefit because PDE trajectories were "
        "extracted only for RWF-2000."
    )
    output_path.write_text("# Phase 14 results\n\n" + paragraph + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--validation-report", type=Path, required=True)
    parser.add_argument("--swin-validation", type=Path, required=True)
    parser.add_argument("--swin-test", type=Path, required=True)
    parser.add_argument("--swin-threshold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    frame, feature_columns = _load_features(args.features, args.validation_report)
    split_counts = frame["split"].value_counts().to_dict()
    expected_counts = {"train": 1268, "validation": 318, "test": 400}
    if split_counts != expected_counts:
        raise ValueError(f"Eligible split counts differ from expected manifest counts: {split_counts}")
    train = frame.loc[frame["split"] == "train"].copy()
    validation = frame.loc[frame["split"] == "validation"].copy()
    test = frame.loc[frame["split"] == "test"].copy()
    if train["label"].nunique() != 2 or validation["label"].nunique() != 2 or test["label"].nunique() != 2:
        raise ValueError("Every RWF split must contain both labels")

    feature_auc = _feature_analysis(train, feature_columns, output / "feature_analysis")
    x_train = train[feature_columns].to_numpy(dtype=np.float64)
    y_train = train["label"].to_numpy(dtype=np.int64)
    x_val = validation[feature_columns].to_numpy(dtype=np.float64)
    y_val = validation["label"].to_numpy(dtype=np.int64)
    x_test = test[feature_columns].to_numpy(dtype=np.float64)
    y_test = test["label"].to_numpy(dtype=np.int64)

    selected_model = None
    selected_c = None
    selected_auc = -np.inf
    for c_value in MODEL_C_VALUES:
        candidate = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=c_value, class_weight="balanced", max_iter=2000,
                               solver="liblinear", random_state=42),
        )
        candidate.fit(x_train, y_train)
        val_probability = candidate.predict_proba(x_val)[:, 1]
        val_auc = float(roc_auc_score(y_val, val_probability))
        if val_auc > selected_auc + 1e-12:
            selected_model, selected_c, selected_auc = candidate, c_value, val_auc
    assert selected_model is not None and selected_c is not None
    pde_val_probability = selected_model.predict_proba(x_val)[:, 1]
    pde_threshold = _best_threshold(y_val, pde_val_probability)
    pde_test_probability = selected_model.predict_proba(x_test)[:, 1]
    pde_output = output / "pde_only"
    pde_output.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(selected_model, pde_output / "pde_only_logistic.joblib")
    pde_validation_metrics = _metrics(y_val, pde_val_probability, pde_threshold)
    pde_validation_metrics.update({"selected_C": selected_c, "validation_auc_for_C": selected_auc})
    (pde_output / "validation_metrics.json").write_text(
        json.dumps(pde_validation_metrics, indent=2, allow_nan=False), encoding="utf-8"
    )
    pde_metrics = _metrics(y_test, pde_test_probability, pde_threshold)
    pde_metrics.update({"model": "PDE-only logistic", "selected_C": selected_c})
    _prediction_frame(test["relative_path"], y_test, pde_test_probability, pde_threshold).to_csv(
        pde_output / "test_predictions.csv", index=False
    )

    swin_val = _load_predictions(args.swin_validation, "validation", frame)
    swin_test = _load_predictions(args.swin_test, "test", frame)
    threshold_info = json.loads(args.swin_threshold.read_text(encoding="utf-8"))
    swin_threshold = float(threshold_info["threshold"])
    swin_val_y = swin_val["label"].to_numpy(dtype=np.int64)
    swin_val_p = swin_val["violent_probability"].to_numpy(dtype=np.float64)
    swin_test_y = swin_test["label"].to_numpy(dtype=np.int64)
    swin_test_p = swin_test["violent_probability"].to_numpy(dtype=np.float64)
    if not np.array_equal(swin_test_y, y_test):
        raise ValueError("Swin3D test rows do not align with PDE test rows")
    swin_metrics = _metrics(swin_test_y, swin_test_p, swin_threshold)
    swin_metrics.update({"model": "Swin3D-T", "threshold_source": "Phase 7 validation locked threshold"})
    (output / "swin3d_test_metrics.json").write_text(
        json.dumps(swin_metrics, indent=2, allow_nan=False), encoding="utf-8"
    )
    _prediction_frame(swin_test["relative_path"], swin_test_y, swin_test_p, swin_threshold).to_csv(
        output / "swin3d_test_predictions.csv", index=False
    )

    missing_fusion_features = set(FUSION_PDE_FEATURES) - set(feature_columns)
    if missing_fusion_features:
        raise ValueError(f"Missing selected compact fusion features: {sorted(missing_fusion_features)}")
    val_join = validation[["relative_path", *FUSION_PDE_FEATURES, "label"]].merge(
        swin_val[["relative_path", "violent_probability"]],
        on="relative_path", validate="one_to_one", how="inner"
    )
    test_join = test[["relative_path", *FUSION_PDE_FEATURES, "label"]].merge(
        swin_test[["relative_path", "violent_probability"]],
        on="relative_path", validate="one_to_one", how="inner"
    )
    if len(val_join) != len(validation) or len(test_join) != len(test):
        raise ValueError("Swin3D probabilities do not cover all RWF validation and test feature rows")

    def add_swin_logit(joined: pd.DataFrame) -> np.ndarray:
        p = np.clip(joined["violent_probability"].to_numpy(dtype=np.float64), 1e-6, 1 - 1e-6)
        logit = np.log(p / (1 - p))
        return np.column_stack(
            [joined[list(FUSION_PDE_FEATURES)].to_numpy(dtype=np.float64), logit]
        )

    # Cross-validation keeps the small stack from using in-sample validation
    # predictions to choose regularization or its operating threshold.
    fusion_pipeline = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000,
                           solver="liblinear", random_state=42),
    )
    fusion_x_val = add_swin_logit(val_join)
    fusion_x_test = add_swin_logit(test_join)
    fusion_y_val = val_join["label"].to_numpy(dtype=np.int64)
    fusion_y_test = test_join["label"].to_numpy(dtype=np.int64)
    fusion_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fusion_search = GridSearchCV(
        fusion_pipeline,
        param_grid={"logisticregression__C": list(MODEL_C_VALUES)},
        scoring="roc_auc",
        cv=fusion_cv,
        n_jobs=1,
        refit=True,
        return_train_score=False,
    )
    fusion_search.fit(fusion_x_val, fusion_y_val)
    fusion_model = fusion_search.best_estimator_
    fusion_oof_probability = cross_val_predict(
        fusion_model,
        fusion_x_val,
        fusion_y_val,
        cv=fusion_cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    fusion_threshold = _best_threshold(fusion_y_val, fusion_oof_probability)
    fusion_test_p = fusion_model.predict_proba(fusion_x_test)[:, 1]
    fusion_output = output / "fusion"
    fusion_output.mkdir(parents=True, exist_ok=True)
    joblib.dump(fusion_model, fusion_output / "swin3d_pde_logistic.joblib")
    (fusion_output / "fit_metadata.json").write_text(
        json.dumps(
            {
                "fit_split": "RWF-2000 validation; 5-fold stratified cross-validation",
                "fit_rows": int(len(fusion_y_val)),
                "cross_validation_best_C": float(fusion_search.best_params_["logisticregression__C"]),
                "cross_validation_mean_roc_auc": float(fusion_search.best_score_),
                "cross_validation_folds": 5,
                "cross_validation_seed": 42,
                "base_probability_source": "Phase 7 Swin3D-T validation predictions",
                "test_threshold": fusion_threshold,
                "features": [*FUSION_PDE_FEATURES, "swin3d_probability_logit"],
                "warning": "The reported estimate is the untouched official test split; validation OOF metrics are for tuning only.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (fusion_output / "validation_oof_metrics_for_tuning.json").write_text(
        json.dumps(
            {
                **_metrics(fusion_y_val, fusion_oof_probability, fusion_threshold),
                "selected_C": float(fusion_search.best_params_["logisticregression__C"]),
                "cv_mean_roc_auc": float(fusion_search.best_score_),
                "note": "Out-of-fold validation predictions; used for model/threshold tuning, not final generalization claim.",
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    stale_diagnostic = fusion_output / "validation_fit_metrics_diagnostic_only.json"
    if stale_diagnostic.exists():
        stale_diagnostic.unlink()
    fusion_metrics = _metrics(fusion_y_test, fusion_test_p, fusion_threshold)
    fusion_metrics.update(
        {
            "model": "Swin3D-T + compact PDE logistic",
            "threshold_source": "5-fold OOF validation F1",
            "fusion_feature_count": int(fusion_x_val.shape[1]),
        }
    )
    (fusion_output / "test_metrics.json").write_text(
        json.dumps(fusion_metrics, indent=2, allow_nan=False), encoding="utf-8"
    )
    _prediction_frame(
        test_join["relative_path"], fusion_y_test, fusion_test_p, fusion_threshold
    ).to_csv(
        fusion_output / "test_predictions.csv", index=False
    )

    results = pd.DataFrame([swin_metrics, pde_metrics, fusion_metrics])
    results.to_csv(output / "ablation_metrics.csv", index=False)
    (output / "analysis_manifest.json").write_text(
        json.dumps(
            {
                "dataset": "RWF-2000",
                "eligible_split_counts": split_counts,
                "excluded_duplicates_not_used": 14,
                "feature_columns": feature_columns,
                "feature_count": len(feature_columns),
                "pde_model_selection": "C selected by validation ROC AUC from train-only fits",
                "pde_decision_threshold": pde_threshold,
                "fusion_feature_columns": [*FUSION_PDE_FEATURES, "swin3d_probability_logit"],
                "fusion_fit_protocol": "5-fold stratified CV on validation; final refit on all validation rows",
                "fusion_test_threshold": fusion_threshold,
                "test_used_for_fitting_or_selection": False,
                "gpu_training": "Not used; these are small tabular logistic regressions. CNN inference probabilities are precomputed.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _write_result_paragraph(results, output / "results.md")
    print("Train-only single feature AUC:\n", feature_auc.head(12).to_string(index=False))
    print("\nTest ablation metrics:\n", results.to_string(index=False))
    print("\n", (output / "results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
