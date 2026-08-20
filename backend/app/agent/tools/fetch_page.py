"""fetch_page(url) -> raw HTML (or None on failure/non-HTML). Kept separate
from extract_content so the agent could, in principle, cache raw HTML
independently of extraction logic changes."""
import logging

import httpx

logger = logging.getLogger("agent.tools.fetch_page")

MAX_BYTES = 2_000_000
TIMEOUT_SECONDS = 10
USER_AGENT = "research-verify-agent/0.1 (+portfolio project)"

HTML_CONTENT_TYPES = ("text/html", "application/xhtml+xml")


def fetch_page(url: str) -> str | None:
    try:
        with httpx.Client(
            timeout=TIMEOUT_SECONDS,
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
        ) as client:
            resp = client.get(url)
            resp.raise_for_status()

            content_type = resp.headers.get("content-type", "").lower()
            if not any(ct in content_type for ct in HTML_CONTENT_TYPES):
                logger.info(
                    "Skipping non-HTML content at %s (content-type: %s)",
                    url,
                    content_type or "unknown",
                )
                return None

            content = resp.content[:MAX_BYTES]
            return content.decode(resp.encoding or "utf-8", errors="replace")
    except Exception as e:  # noqa: BLE001 - any network/parsing failure just means "skip this source"
        logger.warning("fetch_page failed for %s: %s", url, e)
        return None