"""
Claim extraction precision/recall eval.

Calls `evidence_verifier._extract_claims_for_subtask()` directly — the exact
function `evidence_verifier_node` calls per sub-task — so this is testing the
real extraction path, not a reimplementation of it.

## Matching predicted claims to gold claims
There's no embedding wrapper in the files I have (`rag/embeddings.py` wasn't
shared), so this uses a token-Jaccard similarity over lowercased words as the
match score, not semantic similarity. That's a real limitation: a predicted
claim that's a correct paraphrase with low word overlap will register as a
miss. If you want embedding-based matching, swap `_similarity()` below for a
cosine-similarity call through your actual `rag/embeddings.py` wrapper — flag
left in place rather than guessing at that module's interface.

## Metric definition
Bipartite greedy matching: each predicted claim is matched to at most one
unmatched gold claim above `--threshold`, picking the highest-similarity
available pair first (not just first-above-threshold), so precision/recall
aren't sensitive to list order.

    precision = matched_pairs / len(predicted_claims)
    recall    = matched_pairs / len(gold_claims)

Both are computed per-case and micro-averaged across the whole dataset
(summed matches/predicted/gold, not an average of per-case ratios) — a case
with more gold claims counts proportionally more, which is what you want
when some cases have zero expected claims (case_004 in the seed dataset).

## Usage
    python -m evals.claim_extraction_eval
    python -m evals.claim_extraction_eval --dataset evals/golden_dataset/dataset.json --threshold 0.4
    python -m evals.claim_extraction_eval --json-out evals/results/claim_extraction_latest.json
"""
import argparse
import json
import logging
import sys
from pathlib import Path

from app.agent.model_router import ModelRouter
from app.agent.nodes.evidence_verifier import _excerpts_for_subtask, _extract_claims_for_subtask
from app.agent.schemas import RawFinding, RetrievedDoc, SubTask
from app.evals.schemas import GoldenCase, GoldenDataset

logger = logging.getLogger("evals.claim_extraction")

DEFAULT_DATASET = Path(__file__).parent / "golden_dataset" / "dataset.json"
DEFAULT_THRESHOLD = 0.5


def _tokens(text: str) -> set[str]:
    return set(text.lower().split())


def _similarity(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _greedy_match(predicted: list[str], gold: list[str], threshold: float) -> int:
    """Return count of matched pairs via greedy highest-similarity-first matching."""
    pairs = [
        (_similarity(p, g), i, j)
        for i, p in enumerate(predicted)
        for j, g in enumerate(gold)
    ]
    pairs = [t for t in pairs if t[0] >= threshold]
    pairs.sort(key=lambda t: t[0], reverse=True)

    matched_pred: set[int] = set()
    matched_gold: set[int] = set()
    for _, i, j in pairs:
        if i in matched_pred or j in matched_gold:
            continue
        matched_pred.add(i)
        matched_gold.add(j)
    return len(matched_pred)


def _build_inputs(case: GoldenCase) -> tuple[SubTask, str]:
    subtask = SubTask(id=case.subtask.id, description=case.subtask.description, kind=case.subtask.kind)
    findings = [
        RawFinding(subtask_id=subtask.id, source=s.source, title=s.title, content=s.content)
        for s in case.sources
        if s.type == "web"
    ]
    docs = [
        RetrievedDoc(subtask_id=subtask.id, source_path=s.source, content=s.content, distance=0.0)
        for s in case.sources
        if s.type == "kb"
    ]
    excerpts = _excerpts_for_subtask(subtask.id, findings, docs)
    return subtask, excerpts


def run(dataset_path: Path, threshold: float) -> dict:
    data = GoldenDataset.model_validate(json.loads(dataset_path.read_text()))
    router = ModelRouter()

    total_predicted = 0
    total_gold = 0
    total_matched = 0
    per_case = []

    for case in data.cases:
        subtask, excerpts = _build_inputs(case)
        predicted_claims = _extract_claims_for_subtask(subtask, excerpts, case.query, router)
        predicted_texts = [c.text for c in predicted_claims]

        matched = _greedy_match(predicted_texts, case.expected_claims, threshold)
        precision = matched / len(predicted_texts) if predicted_texts else (1.0 if not case.expected_claims else 0.0)
        recall = matched / len(case.expected_claims) if case.expected_claims else (1.0 if not predicted_texts else 0.0)

        total_predicted += len(predicted_texts)
        total_gold += len(case.expected_claims)
        total_matched += matched

        per_case.append(
            {
                "case_id": case.id,
                "predicted_claims": predicted_texts,
                "expected_claims": case.expected_claims,
                "matched": matched,
                "precision": round(precision, 3),
                "recall": round(recall, 3),
            }
        )
        logger.info("[%s] predicted=%d gold=%d matched=%d", case.id, len(predicted_texts), len(case.expected_claims), matched)

    micro_precision = total_matched / total_predicted if total_predicted else 1.0
    micro_recall = total_matched / total_gold if total_gold else 1.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if (micro_precision + micro_recall) > 0
        else 0.0
    )

    return {
        "threshold": threshold,
        "num_cases": len(data.cases),
        "micro_precision": round(micro_precision, 3),
        "micro_recall": round(micro_recall, 3),
        "micro_f1": round(micro_f1, 3),
        "per_case": per_case,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Claim extraction precision/recall eval")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write full results as JSON")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")

    results = run(args.dataset, args.threshold)

    print(f"\nClaim extraction eval — {results['num_cases']} cases, threshold={results['threshold']}")
    print(f"  micro precision: {results['micro_precision']}")
    print(f"  micro recall:    {results['micro_recall']}")
    print(f"  micro F1:        {results['micro_f1']}\n")
    for c in results["per_case"]:
        print(f"  [{c['case_id']}] P={c['precision']} R={c['recall']} matched={c['matched']}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2))
        print(f"\nFull results written to {args.json_out}")

    sys.exit(0)


if __name__ == "__main__":
    main()