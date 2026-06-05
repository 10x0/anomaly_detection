import time

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt


def main():
    # 1. Load and sort the SKAB valve data
    df = pd.read_csv("valve1_merged.csv")
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)

    # Use all sensor columns except labels and timestamp as features
    feature_cols = [
        c for c in df.columns
        if c not in ["datetime", "anomaly", "changepoint"]
    ]

    # Basic missing-value handling on features
    df[feature_cols] = df[feature_cols].ffill().bfill()

    # 2. Chronological split: first 30% train, rest test (stream)
    train_end = int(len(df) * 0.30)
    train_df = df.iloc[:train_end].copy()
    test_df = df.iloc[train_end:].copy().reset_index(drop=True)

    # 3. Fit scaler and initial Isolation Forest on early data
    scaler = StandardScaler()
    train_X = scaler.fit_transform(train_df[feature_cols].values)

    model = IsolationForest(
        n_estimators=25,
        max_samples=64,
        contamination="auto",
        random_state=42,
    )
    model.fit(train_X)

    # 4. Streaming-style scoring with adaptive threshold
    scores: list[float] = []
    thresholds: list[float] = []
    preds: list[int] = []
    latencies_ms: list[float] = []

    for i in range(len(test_df)):
        row_raw = test_df.loc[[i], feature_cols].values
        start_t = time.perf_counter()

        row_scaled = scaler.transform(row_raw)
        # scikit-learn IsolationForest: higher score_samples = more normal.
        # We invert so that higher "score" = more anomalous.
        score = float(-model.score_samples(row_scaled)[0])
        scores.append(score)

        # Use a rolling history of recent scores to set the threshold.
        if len(scores) >= 64:
            hist = np.array(scores[-64:])
            thr = float(np.quantile(hist, 0.98))
        else:
            hist = np.array(scores)
            thr = float(np.quantile(hist, 0.95))

        pred = int(score > thr)
        thresholds.append(thr)
        preds.append(pred)

        latency = (time.perf_counter() - start_t) * 1000.0
        latencies_ms.append(latency)

    # 5. Compile row-level results
    result_df = pd.DataFrame(
        {
            "datetime": test_df["datetime"],
            "true_anomaly": test_df["anomaly"].fillna(0).astype(int),
            "changepoint": test_df["changepoint"].fillna(0).astype(int),
            "score": scores,
            "threshold": thresholds,
            "predicted_anomaly": preds,
            "latency_ms": latencies_ms,
        }
    )

    # 6. Metrics for adaptive threshold
    p, r, f1, _ = precision_recall_fscore_support(
        result_df["true_anomaly"],
        result_df["predicted_anomaly"],
        average="binary",
        zero_division=0,
    )
    cm = confusion_matrix(
        result_df["true_anomaly"], result_df["predicted_anomaly"]
    )

    # 7. Fixed global threshold baseline for comparison
    fixed_threshold = float(np.quantile(result_df["score"], 0.98))
    result_df["predicted_fixed"] = (
        result_df["score"] > fixed_threshold
    ).astype(int)

    p2, r2, f2, _ = precision_recall_fscore_support(
        result_df["true_anomaly"],
        result_df["predicted_fixed"],
        average="binary",
        zero_division=0,
    )
    cm2 = confusion_matrix(
        result_df["true_anomaly"], result_df["predicted_fixed"]
    )

    # 8. Summary table for both methods
    summary = pd.DataFrame(
        [
            {
                "method": "adaptive_threshold",
                "train_rows": len(train_df),
                "test_rows": len(test_df),
                "precision": p,
                "recall": r,
                "f1_score": f1,
                "avg_latency_ms": result_df["latency_ms"].mean(),
                "p95_latency_ms": result_df["latency_ms"].quantile(0.95),
                "predicted_anomalies": int(
                    result_df["predicted_anomaly"].sum()
                ),
                "true_anomalies": int(
                    result_df["true_anomaly"].sum()
                ),
                "true_positives": int(cm[1, 1]),
                "false_positives": int(cm[0, 1]),
                "false_negatives": int(cm[1, 0]),
                "true_negatives": int(cm[0, 0]),
            },
            {
                "method": "fixed_threshold_baseline",
                "train_rows": len(train_df),
                "test_rows": len(test_df),
                "precision": p2,
                "recall": r2,
                "f1_score": f2,
                "avg_latency_ms": result_df["latency_ms"].mean(),
                "p95_latency_ms": result_df["latency_ms"].quantile(0.95),
                "predicted_anomalies": int(
                    result_df["predicted_fixed"].sum()
                ),
                "true_anomalies": int(
                    result_df["true_anomaly"].sum()
                ),
                "true_positives": int(cm2[1, 1]),
                "false_positives": int(cm2[0, 1]),
                "false_negatives": int(cm2[1, 0]),
                "true_negatives": int(cm2[0, 0]),
            },
        ]
    )

    # 9. Save artefacts
    result_df.to_csv("skab_stream_results.csv", index=False)
    summary.to_csv("skab_stream_summary.csv", index=False)

    # 10. Plots for evidence (scores vs threshold; sensor vs anomalies)
    plot_df = result_df.iloc[:2000].copy()

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(
        plot_df["datetime"],
        plot_df["score"],
        label="Anomaly score",
        linewidth=1,
    )
    ax.plot(
        plot_df["datetime"],
        plot_df["threshold"],
        label="Adaptive threshold",
        linewidth=1,
    )
    ax.scatter(
        plot_df.loc[plot_df["true_anomaly"] == 1, "datetime"],
        plot_df.loc[plot_df["true_anomaly"] == 1, "score"],
        s=18,
        label="True anomalies",
    )
    ax.scatter(
        plot_df.loc[plot_df["predicted_anomaly"] == 1, "datetime"],
        plot_df.loc[plot_df["predicted_anomaly"] == 1, "score"],
        s=12,
        marker="x",
        label="Predicted anomalies",
    )
    ax.set_title("SKAB anomaly scores and adaptive threshold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Score")
    ax.legend(loc="upper right", ncol=4, fontsize=8)
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig("skab_scores_threshold.png", dpi=150)
    plt.close(fig)

    sensor_col = "Pressure" if "Pressure" in test_df.columns else feature_cols[0]
    plot_df2 = (
        test_df.iloc[:2000]
        .copy()
        .merge(
            result_df[["datetime", "predicted_anomaly", "true_anomaly"]],
            on="datetime",
            how="left",
        )
    )

    fig2, ax2 = plt.subplots(figsize=(14, 5))
    ax2.plot(
        plot_df2["datetime"],
        plot_df2[sensor_col],
        label=sensor_col,
        linewidth=1,
    )
    ax2.scatter(
        plot_df2.loc[plot_df2["true_anomaly"] == 1, "datetime"],
        plot_df2.loc[plot_df2["true_anomaly"] == 1, sensor_col],
        s=18,
        label="True anomalies",
    )
    ax2.scatter(
        plot_df2.loc[plot_df2["predicted_anomaly"] == 1, "datetime"],
        plot_df2.loc[plot_df2["predicted_anomaly"] == 1, sensor_col],
        s=12,
        marker="x",
        label="Predicted anomalies",
    )
    ax2.set_title(f"SKAB {sensor_col} with anomaly markers")
    ax2.set_xlabel("Time")
    ax2.set_ylabel(sensor_col)
    ax2.legend(loc="upper right", ncol=3, fontsize=8)
    fig2.autofmt_xdate()
    plt.tight_layout()
    plt.savefig("skab_sensor_anomalies.png", dpi=150)
    plt.close(fig2)

    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()