"""Day 9: fine-tune AraBERT (Twitter) for sarcasm or sentiment.

Needs a GPU, so it runs on Colab:  python -m arnlp.finetune --task sarcasm
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from arnlp.baseline import load, macro_f1
from arnlp.normalize import normalize_ar

MODEL = "aubmindlab/bert-base-arabertv02-twitter"
SEED = 42


class WeightedTrainer(Trainer):
    """Class weights in the loss, so the rare class (sarcasm is 16%) is not ignored."""

    def __init__(self, *args, class_weights: torch.Tensor, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        weight = self.class_weights.to(outputs.logits.device)
        loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=weight)
        return (loss, outputs) if return_outputs else loss


def to_dataset(df, task: str, tok, max_len: int) -> Dataset:
    ds = Dataset.from_dict(
        {"text": [normalize_ar(t) for t in df["tweet"]], "label": df[task].tolist()}
    )
    return ds.map(
        lambda b: tok(b["text"], truncation=True, max_length=max_len),
        batched=True,
        remove_columns=["text"],
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["sarcasm", "sentiment"], default="sarcasm")
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max-len", type=int, default=128)
    return p.parse_args()


def main() -> None:
    a = parse_args()
    set_seed(SEED)

    train_all, test, _ = load()
    # Validation comes out of train: it picks the best epoch. Test is touched once, at the end.
    train, val = train_test_split(
        train_all, test_size=0.1, stratify=train_all[a.task], random_state=SEED
    )
    n_labels = train_all[a.task].nunique()
    counts = np.bincount(train[a.task], minlength=n_labels)
    weights = torch.tensor(len(train) / (n_labels * counts), dtype=torch.float)

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=n_labels)

    args = TrainingArguments(
        output_dir=f"outputs/{a.task}",
        num_train_epochs=a.epochs,
        learning_rate=a.lr,
        per_device_train_batch_size=a.batch,
        per_device_eval_batch_size=64,
        warmup_ratio=0.1,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        save_total_limit=1,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=SEED,
    )
    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=to_dataset(train, a.task, tok, a.max_len),
        eval_dataset=to_dataset(val, a.task, tok, a.max_len),
        processing_class=tok,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=lambda ev: {"macro_f1": macro_f1(ev.label_ids, ev.predictions.argmax(-1))},
        class_weights=weights,
    )
    trainer.train()

    pred = trainer.predict(to_dataset(test, a.task, tok, a.max_len)).predictions.argmax(-1)
    test = test.assign(pred=pred)
    result = {
        "task": a.task,
        "model": MODEL,
        "test_macro_f1": round(macro_f1(test[a.task], pred), 3),
        "by_dialect": {
            d: {"n": len(g), "macro_f1": round(macro_f1(g[a.task], g["pred"]), 3)}
            for d, g in test.groupby("dialect")
        },
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{a.task}_arabert.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
