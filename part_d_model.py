import json
from pathlib import Path
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def main():
    Path("outputs").mkdir(parents=True, exist_ok=True)

    df = pd.read_csv("outputs/subscriber_features.csv")
    # Fill empty tickets_90d and high_priority_tickets with 0 before anything else
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

    num_candidates = [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "tickets_90d",
        "avg_resolution_hours",
        "high_priority_tickets",
        "usage_change_pct",
        "usage_3m_avg_gb",
    ]
    cat_candidates = ["line", "contract"]
    candidates = num_candidates + cat_candidates
    target = "churned"

    X = pd.get_dummies(df[candidates], columns=cat_candidates, drop_first=True).astype(float)
    y = df[target].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 1. Split and baseline
    lazy_pred = np.zeros_like(y_test)
    lazy_acc = float(accuracy_score(y_test, lazy_pred))
    lazy_rec = float(recall_score(y_test, lazy_pred, zero_division=0))

    split_baseline = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(lazy_acc, 4),
        "lazy_recall": round(lazy_rec, 4),
    }

    # 2. Hunt for leakage
    leak_cols = ["retention_offer_declined", "cancellation_reason"]
    scan_rows = []
    for col in num_candidates + leak_cols:
        if col == "cancellation_reason":
            vals = df[col].fillna("").astype(str).str.strip().ne("").astype(float)
        else:
            vals = pd.to_numeric(df[col], errors="coerce")
            vals = vals.fillna(vals.median())
        auc = float(roc_auc_score(y, vals))
        sf_auc = max(auc, 1.0 - auc)
        scan_rows.append(
            {
                "feature": col,
                "single_feature_auc": round(sf_auc, 4),
                "flagged": bool(sf_auc >= 0.90),
            }
        )
    leakage_scan_df = pd.DataFrame(scan_rows)
    leakage_scan_df.to_csv("outputs/leakage_scan.csv", index=False)

    # Logistic regression clean vs with_leaks
    def eval_leak_variant(X_tr, X_te, variant_name):
        pipe = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=42),
        )
        pipe.fit(X_tr, y_train)
        probs = pipe.predict_proba(X_te)[:, 1]
        test_auc = float(roc_auc_score(y_test, probs))
        coefs = np.abs(pipe.named_steps["logisticregression"].coef_.ravel())
        max_coef = float(np.max(coefs))
        other_coefs = np.delete(coefs, np.argmax(coefs))
        med_other = float(np.median(other_coefs))
        return {
            "variant": variant_name,
            "test_auc": round(test_auc, 4),
            "largest_abs_coefficient": round(max_coef, 4),
            "median_abs_other_coefficients": round(med_other, 4),
        }

    df_leaks = df[candidates].copy()
    df_leaks["retention_offer_declined"] = df["retention_offer_declined"].fillna(0).astype(float)
    df_leaks["cancellation_reason"] = (
        df["cancellation_reason"].fillna("").astype(str).str.strip().ne("").astype(float)
    )
    X_leaks = pd.get_dummies(df_leaks, columns=cat_candidates, drop_first=True).astype(float)
    Xl_train, Xl_test, _, _ = train_test_split(
        X_leaks, y, test_size=0.2, random_state=42, stratify=y
    )

    leak_model_comp = pd.DataFrame(
        [
            eval_leak_variant(X_train, X_test, "clean"),
            eval_leak_variant(Xl_train, Xl_test, "with_leaks"),
        ]
    )
    leak_model_comp.to_csv("outputs/leakage_model_comparison.csv", index=False)

    # 3. Compare 16 model families with 5-fold StratifiedKFold CV on training rows
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "lr": LogisticRegression(max_iter=1000, random_state=42),
        "knn_k3": KNeighborsClassifier(n_neighbors=3),
        "knn_k5": KNeighborsClassifier(n_neighbors=5),
        "knn_k7": KNeighborsClassifier(n_neighbors=7),
        "knn_k9": KNeighborsClassifier(n_neighbors=9),
        "knn_k11": KNeighborsClassifier(n_neighbors=11),
        "knn_k7_manhattan": KNeighborsClassifier(n_neighbors=7, p=1),
        "dt_entropy": DecisionTreeClassifier(criterion="entropy", random_state=42),
        "dt_gini": DecisionTreeClassifier(criterion="gini", random_state=42),
        "dt_entropy_d4": DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42),
        "rf_10": RandomForestClassifier(n_estimators=10, random_state=42),
        "rf_20": RandomForestClassifier(n_estimators=20, random_state=42),
        "rf_50": RandomForestClassifier(n_estimators=50, random_state=42),
        "rf_100": RandomForestClassifier(n_estimators=100, random_state=42),
        "gb_lr0.1": GradientBoostingClassifier(
            learning_rate=0.1, max_depth=3, n_estimators=100, random_state=42
        ),
        "gb_lr0.5": GradientBoostingClassifier(
            learning_rate=0.5, max_depth=3, n_estimators=100, random_state=42
        ),
    }

    comp_rows = []
    for m_name, m_est in models.items():
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", m_est),
            ]
        )
        res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=skf,
            scoring=["f1", "roc_auc", "accuracy"],
            return_train_score=True,
        )
        f1_mean = float(np.mean(res["test_f1"]))
        f1_std = float(np.std(res["test_f1"], ddof=1))
        auc_mean = float(np.mean(res["test_roc_auc"]))
        auc_std = float(np.std(res["test_roc_auc"], ddof=1))
        comp_rows.append(
            {
                "model": m_name,
                "cv_f1_mean": round(f1_mean, 4),
                "cv_f1_std": round(f1_std, 4),
                "cv_auc_mean": round(auc_mean, 4),
                "cv_auc_std": round(auc_std, 4),
                "cv_auc_low": round(auc_mean - 2 * auc_std, 4),
                "cv_auc_high": round(auc_mean + 2 * auc_std, 4),
                "cv_accuracy_mean": round(float(np.mean(res["test_accuracy"])), 4),
                "train_accuracy_mean": round(float(np.mean(res["train_accuracy"])), 4),
                "fit_seconds_mean": round(float(np.mean(res["fit_time"])), 4),
            }
        )
    model_comp_df = pd.DataFrame(comp_rows)
    model_comp_df.to_csv("outputs/model_comparison.csv", index=False)

    # 4. Handle imbalance three ways (imputer & scaler fitted on training rows only)
    imp = SimpleImputer(strategy="median")
    scl = StandardScaler()
    X_tr_scaled = scl.fit_transform(imp.fit_transform(X_train))
    X_te_scaled = scl.transform(imp.transform(X_test))

    def score_strategy(clf, X_te, name):
        preds = clf.predict(X_te)
        probs = clf.predict_proba(X_te)[:, 1]
        return {
            "strategy": name,
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        }

    lr_none = LogisticRegression(max_iter=1000, random_state=42)
    lr_none.fit(X_tr_scaled, y_train)

    lr_bal = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    lr_bal.fit(X_tr_scaled, y_train)

    smote = SMOTE(random_state=42)
    X_tr_smote, y_tr_smote = smote.fit_resample(X_tr_scaled, y_train)
    lr_smote = LogisticRegression(max_iter=1000, random_state=42)
    lr_smote.fit(X_tr_smote, y_tr_smote)

    split_baseline["smote_train_rows"] = int(len(X_tr_smote))
    split_baseline["smote_train_churners"] = int(np.sum(y_tr_smote))
    Path("outputs/split_and_baseline.json").write_text(
        json.dumps(split_baseline, indent=2), encoding="utf-8"
    )

    imbalance_df = pd.DataFrame(
        [
            score_strategy(lr_none, X_te_scaled, "none"),
            score_strategy(lr_bal, X_te_scaled, "class_weight_balanced"),
            score_strategy(lr_smote, X_te_scaled, "smote"),
        ]
    )
    imbalance_df.to_csv("outputs/imbalance_comparison.csv", index=False)

    # 5. Threshold table by money
    test_probs = lr_none.predict_proba(X_te_scaled)[:, 1]
    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(13)]
    thresh_rows = []
    for t in thresholds:
        preds = (test_probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        net_val = tp * 0.35 * 4800 - (tp + fp) * 500
        thresh_rows.append(
            {
                "threshold": t,
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "precision": round(float(prec), 4),
                "recall": round(float(rec), 4),
                "f1": round(float(f1), 4),
                "net_value_inr": round(float(net_val), 2),
            }
        )
    thresh_df = pd.DataFrame(thresh_rows)
    thresh_df.to_csv("outputs/threshold_table.csv", index=False)

    best_nv_row = thresh_df.sort_values(["net_value_inr", "threshold"], ascending=[False, True]).iloc[0]
    best_f1_row = thresh_df.sort_values(["f1", "threshold"], ascending=[False, True]).iloc[0]
    chosen_t = float(best_nv_row["threshold"])

    chosen_threshold = {
        "threshold": chosen_t,
        "net_value_inr": float(best_nv_row["net_value_inr"]),
        "f1_optimal_threshold": float(best_f1_row["threshold"]),
        "net_value_at_f1_optimal_inr": float(best_f1_row["net_value_inr"]),
    }
    Path("outputs/chosen_threshold.json").write_text(
        json.dumps(chosen_threshold, indent=2), encoding="utf-8"
    )

    # 6. Read the model and score everyone (OOF probabilities)
    coef_df = pd.DataFrame(
        {
            "feature": list(X.columns),
            "coefficient": [round(float(c), 4) for c in lr_none.coef_.ravel()],
        }
    )
    coef_df.to_csv("outputs/lr_coefficients.csv", index=False)

    lr_pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42),
    )
    oof_probs = cross_val_predict(lr_pipe, X, y, cv=skf, method="predict_proba")[:, 1]
    oof_auc = float(roc_auc_score(y, oof_probs))

    def get_band(p):
        if p >= chosen_t:
            return "High"
        if p >= chosen_t / 2.0:
            return "Medium"
        return "Low"

    scores_df = pd.DataFrame(
        {
            "subscriber_id": df["subscriber_id"],
            "churn_probability": np.round(oof_probs, 4),
            "risk_band": [get_band(p) for p in oof_probs],
        }
    )
    scores_df.to_csv("outputs/churn_scores.csv", index=False)

    rows_per_band = {}
    churn_rate_per_band = {}
    for band in ["High", "Medium", "Low"]:
        mask = scores_df["risk_band"] == band
        rows_per_band[band] = int(mask.sum())
        churn_rate_per_band[band] = round(float(y[mask].mean()), 4) if mask.sum() > 0 else 0.0

    summary = {
        "oof_roc_auc": round(oof_auc, 4),
        "threshold": chosen_t,
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band,
    }
    Path("outputs/churn_scores_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("Part D completed.")
    print("Split & baseline:", json.dumps(split_baseline))
    print("\nLeakage model comparison:\n", leak_model_comp.to_string(index=False))
    print("\nImbalance comparison:\n", imbalance_df.to_string(index=False))
    print("\nChosen threshold:", json.dumps(chosen_threshold))
    print("\nChurn scores summary:", json.dumps(summary))


if __name__ == "__main__":
    main()