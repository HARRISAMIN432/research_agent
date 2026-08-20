"""
Golden-dataset schemas for evals/.

Two eval scripts consume this dataset, each using a different slice of a
case:

- claim_extraction_eval.py uses `sources` + `expected_claims` — it calls
  `evidence_verifier._extract_claims_for_subtask()` directly (same function
  the real graph node calls) and scores predicted claims against
  `expected_claims`.
- verification_accuracy_eval.py uses `claim_verifications` — each entry is a
  standalone (claim, passage, expected_verdict) triple, scored by replicating
  the exact verify prompt/schema from evidence_verifier.py
  (`VERIFY_SYSTEM_PROMPT`, `_VerificationResult`), NOT by going through
  `_verify_claim`/`_best_source_for_claim`. See that script's module
  docstring for why — short version: `_best_source_for_claim`'s token-overlap
  source selection is its own thing to eval separately, and `_verify_claim`
  only returns a bool (`supports_claim`), not the 3-way verdict, so it can't
  drive a SUPPORTED/CONTRADICTED/INSUFFICIENT accuracy metric on its own.
"""
from pydantic import BaseModel, Field


class GoldenSource(BaseModel):
    type: str = Field(description="'web' or 'kb' — matches RawFinding vs RetrievedDoc")
    source: str  # URL (web) or source_path (kb) — cosmetic for the eval, but keep realistic
    title: str = ""
    content: str


class GoldenSubtask(BaseModel):
    id: str
    description: str
    kind: str = "both"  # 'web' | 'kb' | 'both'


class GoldenVerification(BaseModel):
    claim: str
    passage: str
    expected_verdict: str = Field(description="'SUPPORTED' | 'CONTRADICTED' | 'INSUFFICIENT'")
    min_confidence: float = Field(
        default=0.0,
        description="Lower bound the model's confidence should meet when its verdict matches "
        "expected_verdict. Not enforced when the verdict itself is wrong.",
    )


class GoldenCase(BaseModel):
    id: str
    query: str
    subtask: GoldenSubtask
    sources: list[GoldenSource]
    expected_claims: list[str]
    claim_verifications: list[GoldenVerification] = Field(default_factory=list)


class GoldenDataset(BaseModel):
    cases: list[GoldenCase]