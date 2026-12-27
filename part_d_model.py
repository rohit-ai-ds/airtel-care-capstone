import json

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d",
           "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]


def load_data():
    df = pd.read_csv("outputs/subscriber_features.csv")
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)
    X = pd.get_dummies(df[NUMERIC + CATEGORICAL], columns=CATEGORICAL, drop_first=True).astype(float)
    y = df["churned"]
    return df, X, y


def make_split(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def task1_baseline(y_train, y_test):
    info = {
        "train_rows": len(y_train),
        "test_rows": len(y_test),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float((y_test == 0).mean()), 4),
        "lazy_recall": 0.0,
    }
    with open("outputs/split_and_baseline.json", "w") as f:
        json.dump(info, f, indent=2)
    return info

def task2_leakage(df, X, y, split):
    X_train, X_test, y_train, y_test = split
    leaks = pd.DataFrame({
        "retention_offer_declined": df["retention_offer_declined"],
        "cancellation_reason": df["cancellation_reason"].notna().astype(int),
    })
    scan = pd.concat([df[NUMERIC], leaks], axis=1)
    scan["avg_resolution_hours"] = scan["avg_resolution_hours"].fillna(scan["avg_resolution_hours"].median())
    rows = []
    for name in scan.columns:
        a = roc_auc_score(y, scan[name])
        auc = max(a, 1 - a)
        rows.append((name, round(auc, 4), bool(auc >= 0.90)))
    pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"]).to_csv(
        "outputs/leakage_scan.csv", index=False)

    results = []
    for variant, features in [("clean", X), ("with_leaks", pd.concat([X, leaks], axis=1))]:
        Xtr, Xte = features.loc[X_train.index], features.loc[X_test.index]
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=1000, random_state=42))
        pipe.fit(Xtr, y_train)
        test_auc = roc_auc_score(y_test, pipe.predict_proba(Xte)[:, 1])
        coefs = np.sort(np.abs(pipe[-1].coef_[0]))[::-1]
        results.append((variant, round(test_auc, 4), round(coefs[0], 4), round(float(np.median(coefs[1:])), 4)))
    pd.DataFrame(results, columns=["variant", "test_auc", "largest_abs_coefficient",
                                   "median_abs_other_coefficients"]).to_csv(
        "outputs/leakage_model_comparison.csv", index=False)
def model_zoo():
    zoo = {"lr": LogisticRegression(max_iter=1000, random_state=42)}
    for k in [3, 5, 7, 9, 11]:
        zoo["knn_k%d" % k] = KNeighborsClassifier(n_neighbors=k)
    zoo["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)
    zoo["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=42)
    zoo["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=42)
    zoo["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)
    for n in [10, 20, 50, 100]:
        zoo["rf_%d" % n] = RandomForestClassifier(n_estimators=n, random_state=42)
    for lr in [0.1, 0.5]:
        zoo["gb_lr%s" % lr] = GradientBoostingClassifier(learning_rate=lr, max_depth=3, n_estimators=100,
                                                         random_state=42)
    return zoo


def task3_compare(X_train, y_train):
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    rows = []
    for name, model in model_zoo().items():
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)
        r = cross_validate(pipe, X_train, y_train, cv=cv, return_train_score=True,
                           scoring={"f1": "f1", "auc": "roc_auc", "acc": "accuracy"})
        auc_mean = r["test_auc"].mean()
        auc_std = r["test_auc"].std(ddof=1)
        rows.append((name, r["test_f1"].mean(), r["test_f1"].std(ddof=1), auc_mean, auc_std,
                     auc_mean - 2 * auc_std, auc_mean + 2 * auc_std, r["test_acc"].mean(),
                     r["train_acc"].mean(), r["fit_time"].mean()))
    cols = ["model", "cv_f1_mean", "cv_f1_std", "cv_auc_mean", "cv_auc_std", "cv_auc_low",
            "cv_auc_high", "cv_accuracy_mean", "train_accuracy_mean", "fit_seconds_mean"]
    pd.DataFrame(rows, columns=cols).round(4).to_csv("outputs/model_comparison.csv", index=False)
def scale_split(X_train, X_test):
    imputer = SimpleImputer(strategy="median").fit(X_train)
    scaler = StandardScaler().fit(imputer.transform(X_train))
    return scaler.transform(imputer.transform(X_train)), scaler.transform(imputer.transform(X_test))


def task4_imbalance(X_train, X_test, y_train, y_test):   
        Xtr, Xte = scale_split(X_train, X_test)
        Xsm, ysm = SMOTE(random_state=42).fit_resample(Xtr, y_train)
        setups = [
            ("none", LogisticRegression(max_iter=1000, random_state=42), Xtr, y_train),
            ("class_weight_balanced", LogisticRegression(max_iter=1000, class_weight="balanced",
                                                        random_state=42), Xtr, y_train),
            ("smote", LogisticRegression(max_iter=1000, random_state=42), Xsm, ysm),
        ]
        rows = []
        for name, model, Xfit, yfit in setups:
            model.fit(Xfit, yfit)
            prob = model.predict_proba(Xte)[:, 1]
            pred = (prob >= 0.5).astype(int)
            rows.append((name, accuracy_score(y_test, pred), precision_score(y_test, pred),
                        recall_score(y_test, pred), f1_score(y_test, pred), roc_auc_score(y_test, prob)))
        pd.DataFrame(rows, columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"]).round(4).to_csv(
            "outputs/imbalance_comparison.csv", index=False)
        with open("outputs/split_and_baseline.json") as f:
            info = json.load(f)
        info["smote_train_rows"] = int(len(ysm))
        info["smote_train_churners"] = int(ysm.sum())
        with open("outputs/split_and_baseline.json", "w") as f:
            json.dump(info, f, indent=2)
def lr_pipeline():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=1000, random_state=42))


def task5_threshold(X_train, X_test, y_train, y_test):
    pipe = lr_pipeline().fit(X_train, y_train)
    prob = pipe.predict_proba(X_test)[:, 1]
    actual = y_test.to_numpy() == 1
    rows = []
    for t in np.round(np.arange(0.10, 0.701, 0.05), 2):
        pred = prob >= t
        tp = int((pred & actual).sum())
        fp = int((pred & ~actual).sum())
        fn = int((~pred & actual).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        net = tp * 0.35 * 4800 - (tp + fp) * 500
        rows.append((float(t), tp, fp, fn, round(precision, 4), round(recall, 4), round(f1, 4), round(net, 2)))
    table = pd.DataFrame(rows, columns=["threshold", "tp", "fp", "fn", "precision", "recall", "f1",
                                        "net_value_inr"])
    table.to_csv("outputs/threshold_table.csv", index=False)
    best = table.loc[table["net_value_inr"].idxmax()]
    f1_best = table.loc[table["f1"].idxmax()]
    chosen = {
        "threshold": float(best["threshold"]),
        "net_value_inr": float(best["net_value_inr"]),
        "f1_optimal_threshold": float(f1_best["threshold"]),
        "net_value_at_f1_optimal_inr": float(f1_best["net_value_inr"]),
    }
    with open("outputs/chosen_threshold.json", "w") as f:
        json.dump(chosen, f, indent=2)
    return chosen


def task6_scores(df, X, y, X_train, y_train, threshold):
    pipe = lr_pipeline().fit(X_train, y_train)
    pd.DataFrame({"feature": X.columns, "coefficient": pipe[-1].coef_[0].round(4)}).to_csv(
        "outputs/lr_coefficients.csv", index=False)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    prob = cross_val_predict(lr_pipeline(), X, y, cv=cv, method="predict_proba")[:, 1]
    prob = np.round(prob, 4)
    band = np.where(prob >= threshold, "High", np.where(prob >= threshold / 2, "Medium", "Low"))
    scores = pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": prob, "risk_band": band})
    scores.to_csv("outputs/churn_scores.csv", index=False)
    scores["churned"] = y.to_numpy()
    summary = {
        "oof_roc_auc": round(float(roc_auc_score(y, prob)), 4),
        "threshold": threshold,
        "rows_per_band": {b: int((scores["risk_band"] == b).sum()) for b in ["High", "Medium", "Low"]},
        "churn_rate_per_band": {b: round(float(scores.loc[scores["risk_band"] == b, "churned"].mean()), 4)
                                for b in ["High", "Medium", "Low"]},
    }
    with open("outputs/churn_scores_summary.json", "w") as f:
        json.dump(summary, f, indent=2)           
if __name__ == "__main__":
    if __name__ == "__main__":
     df, X, y = load_data()
    split = make_split(X, y)
    X_train, X_test, y_train, y_test = split
    print(task1_baseline(y_train, y_test))
    task2_leakage(df, X, y, split)
    task3_compare(X_train, y_train)
    task4_imbalance(X_train, X_test, y_train, y_test)
    chosen = task5_threshold(X_train, X_test, y_train, y_test)
    task6_scores(df, X, y, X_train, y_train, chosen["threshold"])