"""extract_content(html) -> clean article text, stripped of nav/ads/boilerplate."""
import logging

import trafilatura

logger = logging.getLogger("agent.tools.extract_content")

MAX_CHARS = 8000  # keep individual findings small enough for downstream LLM calls


def extract_content(html: str) -> str:
    if not html:
        return ""
    try:
        text = trafilatura.extract(html, include_comments=False, include_tables=False) or ""
        return text[:MAX_CHARS]
    except Exception as e:  # noqa: BLE001
        logger.warning("extract_content failed: %s", e)
        return ""
