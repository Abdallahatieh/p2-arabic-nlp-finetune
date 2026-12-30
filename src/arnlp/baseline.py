"""Day 8: classical baseline. TF-IDF on character n-grams + Logistic Regression.

Run: uv run python -m arnlp.baseline
"""

import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline

from arnlp.normalize import normalize_ar

TASKS = ["sentiment", "sarcasm"]


def load() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    ds = load_dataset("iabufarha/ar_sarcasm")
    names = {c: ds["train"].features[c].names for c in ["dialect", *TASKS]}
    train, test = ds["train"].to_pandas(), ds["test"].to_pandas()
    for df in (train, test):
        df["dialect"] = df["dialect"].map(dict(enumerate(names["dialect"])))
    return train, test, names


def baseline():
    """Character n-grams catch Arabic roots, prefixes and suffixes."""
    return make_pipeline(
        TfidfVectorizer(
            preprocessor=normalize_ar,
            analyzer="char_wb",
            ngram_range=(2, 5),
            min_df=2,
            sublinear_tf=True,
        ),
        LogisticRegression(max_iter=3000, class_weight="balanced"),
    )


def macro_f1(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, average="macro")


def main() -> None:
    train, test, _ = load()
    overall, by_dialect = {}, {}
    for task in TASKS:
        model = baseline().fit(train["tweet"], train[task])
        test[f"pred_{task}"] = model.predict(test["tweet"])
        overall[task] = macro_f1(test[task], test[f"pred_{task}"])
        by_dialect[task] = test.groupby("dialect").apply(
            lambda g, t=task: macro_f1(g[t], g[f"pred_{t}"]), include_groups=False
        )

    print("| Task | Macro-F1 (test) |\n|---|---|")
    for task, score in overall.items():
        print(f"| {task} | {score:.3f} |")

    table = pd.DataFrame(by_dialect)
    table.insert(0, "n", test["dialect"].value_counts())
    print("\nPer dialect (macro-F1):")
    print(table.to_markdown(floatfmt=".3f"))


if __name__ == "__main__":
    main()
