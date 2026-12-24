"""Reusable English <-> Nepali translation evaluation script for Neyora.

Runs both directions through the existing TranslationService (IndicTrans2),
computes corpus BLEU and chrF scores (via sacrebleu), and writes detailed
predictions + summary metrics to a JSON report file.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_ROOT = REPO_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.translation import get_translation_service  # noqa: E402

DEFAULT_DATASET = REPO_ROOT / "evaluation" / "translation_eval_dataset.json"
DEFAULT_OUTPUT = REPO_ROOT / "evaluation" / "results_baseline.json"


def compute_metrics(
    predictions: list[str],
    references: list[str],
) -> dict[str, Any]:
    import sacrebleu

    if not predictions or not references:
        return {"bleu": None, "chrf": None, "chrf_pp": None, "count": 0}

    bleu = sacrebleu.corpus_bleu(predictions, [references])
    chrf = sacrebleu.corpus_chrf(predictions, [references])
    chrf_pp = sacrebleu.corpus_chrf(predictions, [references], word_order=2)
    return {
        "bleu": round(bleu.score, 2),
        "bleu_signature": str(bleu.format()),
        "chrf": round(chrf.score, 2),
        "chrf_pp": round(chrf_pp.score, 2),
        "count": len(predictions),
    }


def evaluate_direction(
    service: Any,
    items: list[dict[str, str]],
    source_language: str,
    target_language: str,
) -> dict[str, Any]:
    import sacrebleu

    results: list[dict[str, Any]] = []
    valid_preds: list[str] = []
    valid_refs: list[str] = []
    errors = 0
    total_seconds = 0.0
    by_category_preds: dict[str, list[str]] = defaultdict(list)
    by_category_refs: dict[str, list[str]] = defaultdict(list)

    direction_label = f"{source_language}->{target_language}"
    print(f"\n=== Evaluating {direction_label} ({len(items)} examples) ===")

    for idx, item in enumerate(items, start=1):
        source = item["source"]
        reference = item["reference"]
        category = item.get("category", "uncategorized")
        item_id = item.get("id", f"{source_language}-{idx}")

        t0 = time.perf_counter()
        try:
            prediction = service.translate(
                text=source,
                source_language=source_language,
                target_language=target_language,
            )
            elapsed = round(time.perf_counter() - t0, 3)
            total_seconds += elapsed
            sent_chrf = round(
                sacrebleu.sentence_chrf(prediction, [reference]).score, 2
            )
            valid_preds.append(prediction)
            valid_refs.append(reference)
            by_category_preds[category].append(prediction)
            by_category_refs[category].append(reference)

            results.append(
                {
                    "id": item_id,
                    "category": category,
                    "source": source,
                    "reference": reference,
                    "prediction": prediction,
                    "chrf": sent_chrf,
                    "elapsed_seconds": elapsed,
                    "error": None,
                }
            )
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 3)
            errors += 1
            print(f"  [ERROR] {item_id}: {exc}", file=sys.stderr)
            results.append(
                {
                    "id": item_id,
                    "category": category,
                    "source": source,
                    "reference": reference,
                    "prediction": None,
                    "chrf": 0.0,
                    "elapsed_seconds": elapsed,
                    "error": str(exc),
                }
            )

        if idx % 10 == 0 or idx == len(items):
            print(f"  Progress: {idx}/{len(items)}")

    overall = compute_metrics(valid_preds, valid_refs)
    category_scores = {
        cat: compute_metrics(by_category_preds[cat], by_category_refs[cat])
        for cat in sorted(by_category_preds.keys())
    }

    return {
        "direction": direction_label,
        "overall": overall,
        "errors": errors,
        "total_elapsed_seconds": round(total_seconds, 2),
        "avg_seconds_per_item": (
            round(total_seconds / len(valid_preds), 3) if valid_preds else None
        ),
        "by_category": category_scores,
        "items": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Neyora EN <-> NE IndicTrans2 translation quality."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help=f"Path to evaluation dataset JSON (default: {DEFAULT_DATASET}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Path to save evaluation results JSON (default: {DEFAULT_OUTPUT}).",
    )
    args = parser.parse_args()

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    service = get_translation_service()

    en_ne = evaluate_direction(
        service, dataset["en_to_ne"], source_language="en", target_language="ne"
    )
    ne_en = evaluate_direction(
        service, dataset["ne_to_en"], source_language="ne", target_language="en"
    )

    report = {
        "dataset": str(args.dataset),
        "model": "AI4Bharat IndicTrans2 distilled 200M (local CPU FP32)",
        "en_to_ne": en_ne,
        "ne_to_en": ne_en,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n=== SUMMARY ===")
    for key, label in (("en_to_ne", "EN -> NE"), ("ne_to_en", "NE -> EN")):
        stats = report[key]["overall"]
        print(
            f"{label}: BLEU={stats['bleu']} | chrF={stats['chrf']} | "
            f"chrF++={stats['chrf_pp']} | errors={report[key]['errors']} | "
            f"avg={report[key]['avg_seconds_per_item']}s/item"
        )
    print(f"Saved detailed results to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
