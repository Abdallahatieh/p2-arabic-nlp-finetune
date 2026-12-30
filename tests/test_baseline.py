import pandas as pd

from arnlp import baseline as b

POS = ["الخدمة رائعة جدا", "شكرا على الجهد الجميل", "منتج ممتاز وسعيد فيه"]
NEG = ["الخدمة سيئة جدا", "تجربة فاشلة ومزعجة", "منتج رديء وندمت عليه"]


def fake_data():
    """A tiny Arabic dataset, so the test runs offline in CI."""
    rows = [(t, 2, 0, "msa") for t in POS] + [(t, 0, 1, "gulf") for t in NEG]
    df = pd.DataFrame(rows * 4, columns=["tweet", "sentiment", "sarcasm", "dialect"])
    return df, df.copy(), {}


def test_baseline_learns_simple_sentiment():
    train, _, _ = fake_data()
    model = b.baseline().fit(train["tweet"], train["sentiment"])
    assert b.macro_f1(train["sentiment"], model.predict(train["tweet"])) == 1.0


def test_normalization_is_inside_the_pipeline():
    vectorizer = b.baseline().steps[0][1]
    assert vectorizer.preprocessor is b.normalize_ar


def test_main_prints_overall_and_dialect_tables(monkeypatch, capsys):
    monkeypatch.setattr(b, "load", fake_data)
    b.main()
    out = capsys.readouterr().out
    assert "sentiment" in out and "sarcasm" in out
    assert "gulf" in out and "msa" in out
