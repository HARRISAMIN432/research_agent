"""
Verification accuracy eval: SUPPORTED / CONTRADICTED / INSUFFICIENT verdict
accuracy against golden (claim, passage, expected_verdict) triples.

## Why this doesn't call `_verify_claim()` directly
`_verify_claim(claim, state, router)` does two things: (1) picks a source
passage for the claim via `_best_source_for_claim`'s token-overlap heuristic,
then (2) verifies the claim against whatever passage that heuristic picked.
Driving this eval through `_verify_claim` would conflate two different
things you might want to regress-test separately — "did source selection
pick the right passage" vs. "given the right passage, did the verifier reach
the right verdict" — and `_verify_claim` also collapses the verdict down to
`Evidence.supports_claim: bool` before returning, which throws away the
CONTRADICTED/INSUFFICIENT distinction this eval needs for a 3-way accuracy
number.

So instead this replicates the verify step in isolation, importing the real
prompt and schema (`VERIFY_SYSTEM_PROMPT`, `_VerificationResult`) from
`evidence_verifier.py` rather than re-typing them — if you change the prompt
or the schema there, this eval picks it up automatically. The message
construction below matches `_verify_claim`'s exact format
(`CLAIM: ...\n\nSOURCE PASSAGE:\n...`, passage truncated to 3000 chars) so
what's under test is the same LLM call the node makes, just with the
passage supplied directly instead of auto-selected.

If you also want to eval `_best_source_for_claim`'s source-selection
heuristic, that's a separate eval this doesn't cover — flagging rather than
folding it in here, since golden data for "is this the right passage among N
candidates" needs a different case shape (multiple candidate passages per
claim, one correct) than what's in `GoldenVerification`.

## Usage
    python -m evals.verification_accuracy_eval
    python -m evals.verification_accuracy_eval --dataset evals/golden_dataset/dataset.json
    python -m evals.verification_accuracy_eval --json-out evals/results/verification_latest.json
"""
import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.model_router import ModelRouter
from app.agent.nodes.evidence_verifier import VERIFY_SYSTEM_PROMPT, _VerificationResult
from app.evals.schemas import GoldenDataset

logger = logging.getLogger("evals.verification_accuracy")

DEFAULT_DATASET = Path(__file__).parent / "golden_dataset" / "dataset.json"
VERDICTS = ("SUPPORTED", "CONTRADICTED", "INSUFFICIENT")


def _verify(claim: str, passage: str, router: ModelRouter) -> _VerificationResult:
    structured = router.with_structured_output(_VerificationResult)
    return structured.invoke(
        [
            SystemMessage(content=VERIFY_SYSTEM_PROMPT),
            HumanMessage(content=f"CLAIM: {claim}\n\nSOURCE PASSAGE:\n{passage[:3000]}"),
        ]
    )


def run(dataset_path: Path) -> dict:
    data = GoldenDataset.model_validate(json.loads(dataset_path.read_text()))
    router = ModelRouter()

    rows = []
    confusion = Counter()  # (expected, actual) -> count
    correct = 0
    total = 0
    confidence_below_floor_when_correct = 0

    for case in data.cases:
        for gv in case.claim_verifications:
            total += 1
            try:
                result = _verify(gv.claim, gv.passage, router)
                actual = result.verdict.strip().upper()
                confidence = result.confidence
                error = None
            except Exception as e:  # noqa: BLE001
                logger.error("Verification call failed for case %s claim %r: %s", case.id, gv.claim, e)
                actual = "ERROR"
                confidence = 0.0
                error = str(e)

            expected = gv.expected_verdict.strip().upper()
            is_correct = actual == expected
            if is_correct:
                correct += 1
                if confidence < gv.min_confidence:
                    confidence_below_floor_when_correct += 1
            confusion[(expected, actual)] += 1

            rows.append(
                {
                    "case_id": case.id,
                    "claim": gv.claim,
                    "expected_verdict": expected,
                    "actual_verdict": actual,
                    "correct": is_correct,
                    "confidence": confidence,
                    "min_confidence_required": gv.min_confidence,
                    "confidence_met_floor": confidence >= gv.min_confidence,
                    "model_used": router.last_model_used,
                    "error": error,
                }
            )
            logger.info(
                "[%s] expected=%s actual=%s confidence=%.2f %s",
                case.id, expected, actual, confidence, "OK" if is_correct else "MISS",
            )

    accuracy = correct / total if total else 1.0

    return {
        "num_verifications": total,
        "accuracy": round(accuracy, 3),
        "correct_but_under_confidence_floor": confidence_below_floor_when_correct,
        "confusion_matrix": {f"{e}->{a}": n for (e, a), n in confusion.items()},
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verification accuracy eval")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")

    if args.dataset.exists():
        n_verifications = sum(
            len(c.get("claim_verifications", [])) for c in json.loads(args.dataset.read_text())["cases"]
        )
        if n_verifications == 0:
            print("No claim_verifications found in dataset — nothing to eval. Add some to golden_dataset/.")
            sys.exit(1)

    results = run(args.dataset)

    print(f"\nVerification accuracy eval — {results['num_verifications']} verifications")
    print(f"  accuracy: {results['accuracy']}")
    if results["correct_but_under_confidence_floor"]:
        print(
            f"  WARNING: {results['correct_but_under_confidence_floor']} correct verdicts had "
            "confidence below the case's min_confidence floor — verdict was right but under-confident."
        )
    print("  confusion matrix (expected -> actual):")
    for k, v in results["confusion_matrix"].items():
        print(f"    {k}: {v}")
    print()
    for r in results["rows"]:
        if not r["correct"]:
            print(f"  MISS [{r['case_id']}] expected={r['expected_verdict']} actual={r['actual_verdict']} claim={r['claim']!r}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2))
        print(f"\nFull results written to {args.json_out}")

    sys.exit(0)


if __name__ == "__main__":
    main()