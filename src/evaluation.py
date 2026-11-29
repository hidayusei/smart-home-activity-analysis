"""Score one row per predicted segment, then compare conditions within training seed."""

import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

CLASSES = ("Bed_to_Toilet", "Cook", "Eat", "Leave_Home", "Other", "Relax", "Sleep", "Work")
RUN = ["source", "target", "method", "seed"]
METRICS = ["macro_f1", "accuracy", "weighted_f1"]


def score_predictions(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return run-level metrics and class-level counts for pre-labelled segments."""
    required = [*RUN, "segment_id", "reference", "prediction"]
    missing = set(required).difference(rows.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if rows.empty or rows[required].isna().any().any():
        raise ValueError("Supply complete, scorable segment rows")
    if rows.duplicated([*RUN, "segment_id"]).any():
        raise ValueError("Duplicate segment within a run")
    for field in ("reference", "prediction"):
        unknown = set(rows[field]).difference(CLASSES)
        if unknown:
            raise ValueError(f"Unexpected labels in {field}: {sorted(unknown)}")
    summaries, details = [], []
    for key, group in rows.groupby(RUN, sort=True):
        run = dict(zip(RUN, key))
        truth, predicted = group["reference"], group["prediction"]
        precision, recall, f1, support = precision_recall_fscore_support(
            truth, predicted, labels=list(CLASSES), zero_division=0
        )
        summaries.append({
            **run, "segments": len(group), "macro_f1": f1.mean(),
            "accuracy": accuracy_score(truth, predicted),
            "weighted_f1": (f1 * support).sum() / support.sum(),
        })
        for label, p, r, score, n in zip(CLASSES, precision, recall, f1, support):
            details.append({**run, "label": label, "support": int(n), "precision": p,
                            "recall": r, "f1": score})
    return pd.DataFrame(summaries), pd.DataFrame(details)


def paired_macro_f1(scores: pd.DataFrame, baseline: str, comparison: str) -> pd.DataFrame:
    """Pair distinct methods on the same house direction and training seed."""
    if baseline == comparison:
        raise ValueError("Choose two distinct methods")
    selected = scores.loc[scores["method"].isin([baseline, comparison])]
    if selected.empty or selected.duplicated(RUN).any():
        raise ValueError("Expected one macro-F1 per method, direction and seed")
    wide = selected.pivot(index=["source", "target", "seed"], columns="method", values="macro_f1")
    if not {baseline, comparison}.issubset(wide.columns) or wide.isna().any().any():
        raise ValueError("Every comparison needs both methods for every included seed")
    return (wide[comparison] - wide[baseline]).rename("difference").reset_index()
