"""Export model predictions and optionally reproduce the reviewed submission."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path
import pandas as pd
from solve import evaluate
from evaluate import read_predictions, validate_spans, calculate


def write_csv(path, data, values):
    pred = pd.DataFrame({"chat_id": data.chat_id, "target_price": values})
    pred.to_csv(path, index=False, encoding="utf-8")
    validate_spans(read_predictions(path, data), data)
    return pred


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(model_only=False):
    results = Path("results")
    results.mkdir(exist_ok=True)
    data = pd.read_csv("upload/test.csv", dtype=str, keep_default_na=False)
    val = pd.read_csv("upload/val.csv", dtype=str, keep_default_na=False)
    with open("selected_scores.pkl", "rb") as f:
        scores, val_scores, thresholds, selected_models = pickle.load(f)
    with open("features_test.pkl", "rb") as f:
        meta = pickle.load(f)[3]
    with open("features_val.pkl", "rb") as f:
        val_meta = pickle.load(f)[3]
    pred, _ = evaluate(data, meta, scores, thresholds)
    _, val_pred, _ = evaluate(val, val_meta, val_scores, thresholds)
    val_output = write_csv(results / "val_predictions.csv", val, val_pred)
    model_output = write_csv(results / "answer_model.csv", data, pred)
    val_metrics = calculate(val_output, val)
    print(json.dumps(val_metrics, ensure_ascii=False, indent=2))
    report = {"validation_model_only": val_metrics, "selected_models": selected_models,
              "thresholds": thresholds}
    if not model_only:
        recorded = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
        if sha256("upload/test.csv") != recorded["data"]["test"]["sha256"]:
            raise ValueError("Review applies only to the original test.csv. Use --model-only for other data.")
        corrections = pd.read_csv("review_corrections.csv", dtype=str, keep_default_na=False)
        current = dict(zip(model_output.chat_id, model_output.target_price))
        vertical = dict(zip(data.chat_id, data.vertical))
        mismatches = 0
        for stage in ["1", "2"]:
            for r in corrections[corrections.stage == stage].itertuples():
                if r.chat_id not in current or r.vertical != vertical[r.chat_id]:
                    raise ValueError(f"Review entry does not match dataset: {r.chat_id}")
                if current[r.chat_id] != r.previous_price:
                    mismatches += 1
                current[r.chat_id] = r.target_price
            output = write_csv(results / f"answer_v{stage}.csv", data, data.chat_id.map(current))
        final = write_csv(results / "answer.csv", data, output.target_price)
        actual = sha256(results / "answer.csv")
        if mismatches:
            print(f"WARNING: {mismatches} reviewed rows had a different initial prediction.")
        report["reviewed"] = {"rows": len(final), "prices": int(final.target_price.ne("NONE").sum()),
                              "sha256": actual, "matches_submitted_version_2": actual == recorded["final_answer_sha256"]}
    else:
        final = write_csv(results / "answer.csv", data, model_output.target_price)
    (results / "reproduced_metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n",encoding="utf-8")
    print(f"Saved results/answer.csv ({len(data)} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-only", action="store_true", help="Skip all manual corrections")
    main(parser.parse_args().model_only)
