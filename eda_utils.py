"""Small reusable helpers used in the World Happiness EDA notebook."""

import pandas as pd


def missing_value_report(frame):
    """Return missing counts and percentages for every column."""
    counts = frame.isna().sum()
    report = pd.DataFrame({"missing_count": counts, "missing_percent": counts / len(frame) * 100})
    return report.sort_values("missing_percent", ascending=False)


def iqr_outlier_report(values, factor=1.5):
    """Return IQR bounds, an outlier mask, and counts for numeric values."""
    clean = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    q1, q3 = clean.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - factor * iqr, q3 + factor * iqr
    mask = (clean < lower) | (clean > upper)
    return {"q1": q1, "q3": q3, "iqr": iqr, "lower": lower, "upper": upper,
            "count": int(mask.sum()), "proportion": float(mask.mean()), "mask": mask}


def zscore_outlier_report(values, threshold=3.0):
    """Return the sample Z-score outlier mask and summary for numeric values."""
    clean = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    z_scores = (clean - clean.mean()) / clean.std(ddof=1)
    mask = z_scores.abs() > threshold
    return {"threshold": threshold, "count": int(mask.sum()),
            "proportion": float(mask.mean()), "mask": mask, "z_scores": z_scores}
