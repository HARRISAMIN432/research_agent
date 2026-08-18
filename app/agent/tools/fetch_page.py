"""fetch_page(url) -> raw HTML (or None on failure). Kept separate from
extract_content so the agent could, in principle, cache raw HTML independently
of extraction logic changes."""
import logging

import httpx

logger = logging.getLogger("agent.tools.fetch_page")

MAX_BYTES = 2_000_000
TIMEOUT_SECONDS = 10
USER_AGENT = "research-verify-agent/0.1 (+portfolio project)"


def fetch_page(url: str) -> str | None:
    try:
        with httpx.Client(
            timeout=TIMEOUT_SECONDS,
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
        ) as client:
            resp = client.get(url)
            resp.raise_for_status()
            content = resp.content[:MAX_BYTES]
            return content.decode(resp.encoding or "utf-8", errors="replace")
    except Exception as e:  # noqa: BLE001 - any network/parsing failure just means "skip this source"
        logger.warning("fetch_page failed for %s: %s", url, e)
        return None
