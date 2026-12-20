"""Exact-match macro-F1 according to the Stepik task."""
import argparse
import json
from pathlib import Path
import pandas as pd
from evalf import macro_f1


def read_predictions(path, data):
    pred = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    if list(pred.columns) != ["chat_id", "target_price"]:
        raise ValueError("Expected chat_id,target_price")
    if not pred.chat_id.is_unique or len(pred) != len(data):
        raise ValueError("Wrong row count or duplicate chat_id")
    if set(pred.chat_id) != set(data.chat_id):
        raise ValueError("chat_id sets differ")
    if pred.target_price.eq("").any() or pred.target_price.str.strip().ne(pred.target_price).any():
        raise ValueError("Empty price or leading/trailing whitespace")
    return pred


def validate_spans(pred, data):
    by_id = dict(zip(pred.chat_id, pred.target_price))
    for row in data.itertuples():
        price = by_id[row.chat_id]
        if price != "NONE" and not any(
            price in (msg.get("text") or "")
            for msg in json.loads(row.payload) if not msg["side"]
        ):
            raise ValueError(f"Non-literal buyer price: {row.chat_id}")


def calculate(pred, data):
    if "target" not in data:
        raise ValueError("The dataset does not contain labels")
    p = dict(zip(pred.chat_id, pred.target_price))
    macro, by_vertical = macro_f1(p, data, verbose=True)
    rows = {}
    for vertical, group in data.groupby("vertical"):
        truth = group.target.to_numpy()
        guess = group.chat_id.map(p).to_numpy()
        P = int((guess != "NONE").sum())
        T = int((truth != "NONE").sum())
        C = int(((guess == truth) & (truth != "NONE")).sum())
        rows[vertical] = {"P": P, "T": T, "C": C, "F1": by_vertical[vertical]}
    return {"macro_f1": macro, "verticals": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    data = pd.read_csv(args.data, dtype=str, keep_default_na=False)
    pred = read_predictions(args.predictions, data)
    validate_spans(pred, data)
    if "target" in data:
        result = calculate(pred, data)
    else:
        result = {"status": "valid", "rows": len(pred), "prices": int(pred.target_price.ne("NONE").sum()),
                  "note": "Test data has no labels; its F1 cannot be calculated locally."}
    formatted = json.dumps(result, ensure_ascii=False, indent=2)
    print(formatted)
    if args.output:
        Path(args.output).write_text(formatted + "\n", encoding="utf-8")
