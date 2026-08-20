"""
api/pdf_export.py — NEW FILE

Server-side "professional PDF" export for a finished report.

DESIGN NOTE (why it's built this way, not "Gemini outputs a PDF"):
An LLM cannot reliably emit binary PDF bytes — asking it to would mean
either (a) it hallucinates a plausible-looking PDF structure that's
actually corrupt, or (b) it writes a PDF-generation SCRIPT for you to run,
which is a different (and worse) product than an endpoint that returns a
real file. So this splits the work the way it actually has to be split:

1. Gemini (via ModelRouter, same chokepoint every other node uses)
   reformats the ALREADY-APPROVED report markdown into clean semantic
   HTML. This is a pure formatting/typesetting task — it is explicitly
   instructed NOT to add, remove, or reword any factual claim, only to
   restructure what's already there into proper HTML. This keeps the
   evidence-grounding guarantee intact: report_generator_node already
   produced the only text that's allowed to state facts; this step never
   touches content, only markup.
2. WeasyPrint renders (1) through a fixed CSS stylesheet (blue
   headings, real font stack, page numbers) into actual PDF bytes.

New dependency this requires (add to requirements/pyproject):
    weasyprint
"""
import logging
from datetime import datetime, timezone

from weasyprint import HTML

from app.agent.model_router import ModelRouter
from langchain_core.messages import HumanMessage, SystemMessage

logger = logging.getLogger("api.pdf_export")

HTML_FORMAT_SYSTEM_PROMPT = """You are a document formatter. You will be
given a research report written in markdown. Convert it into clean,
semantic HTML for a PDF export.

STRICT RULES:
- Do NOT add, remove, reword, or paraphrase any factual claim, citation,
  number, or quote. This is a formatting pass only — the words that state
  facts must be byte-for-byte preserved (you may only change surrounding
  markup/whitespace).
- Convert markdown headings to <h1>/<h2>/<h3>, bullet lists to <ul><li>,
  numbered lists to <ol><li>, and **bold** to <strong>.
- Wrap each major section in <section> tags.
- Do NOT include <html>, <head>, <body>, <style>, or <!DOCTYPE> tags —
  output ONLY the inner content fragment; it will be inserted into an
  existing HTML document.
- Do NOT invent a title if one isn't already present as a markdown H1 in
  the input.

Output ONLY the HTML fragment, nothing else — no explanation, no markdown
code fences."""


def markdown_report_to_html(router: ModelRouter, report_markdown: str) -> str:
    """Reformats an already-generated report into semantic HTML via Gemini
    (through ModelRouter's normal fallback chain — same chokepoint as
    every other LLM call in this project). Falls back to returning the
    raw markdown wrapped in a <pre> block if the LLM call fails, so a
    formatting-step failure never blocks the PDF from being generated at
    all — worse typography beats no PDF."""
    try:
        response = router.invoke(
            [
                SystemMessage(content=HTML_FORMAT_SYSTEM_PROMPT),
                HumanMessage(content=report_markdown),
            ]
        )
        html_fragment = response.content
        if isinstance(html_fragment, list):
            # Defensive: some provider/response shapes return content as a
            # list of blocks rather than a bare string (see CLAUDE.md's
            # Phase 9 note on report_generator_node's response.content
            # shape being unreliable) — same coercion the frontend does.
            html_fragment = "\n".join(
                block.get("text", "") if isinstance(block, dict) else str(block)
                for block in html_fragment
            )
        return html_fragment
    except Exception as e:  # noqa: BLE001
        logger.error("HTML formatting via Gemini failed, falling back to raw markdown: %s", e)
        import html as html_escape
        return f"<pre>{html_escape.escape(report_markdown)}</pre>"


PDF_CSS = """
@page {
    size: A4;
    margin: 2.4cm 2cm 2.6cm 2cm;
    @bottom-right {
        content: "Page " counter(page) " of " counter(pages);
        font-family: 'Helvetica', 'Arial', sans-serif;
        font-size: 8pt;
        color: #94a3b8;
    }
    @bottom-left {
        content: "Generated " string(gen-date);
        font-family: 'Helvetica', 'Arial', sans-serif;
        font-size: 8pt;
        color: #94a3b8;
    }
}
body {
    font-family: 'Georgia', 'Times New Roman', serif;
    font-size: 11pt;
    line-height: 1.55;
    color: #1e293b;
}
.cover {
    margin-bottom: 2.2cm;
}
.cover .eyebrow {
    font-family: 'Helvetica', 'Arial', sans-serif;
    font-size: 9pt;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #2563eb;
    font-weight: 700;
}
.cover h1 {
    font-family: 'Helvetica', 'Arial', sans-serif;
    font-size: 26pt;
    color: #1e3a8a;
    margin: 0.3em 0 0.4em 0;
    line-height: 1.2;
}
.cover .query {
    font-size: 12pt;
    color: #334155;
    font-style: italic;
    border-left: 3px solid #2563eb;
    padding-left: 0.6em;
    margin: 0.8em 0 1.4em 0;
}
.cover .meta {
    font-family: 'Helvetica', 'Arial', sans-serif;
    font-size: 9pt;
    color: #64748b;
}
.cover .meta strong {
    color: #1e293b;
}
h1, h2, h3 {
    font-family: 'Helvetica', 'Arial', sans-serif;
    color: #1e3a8a;
    font-weight: 700;
}
h1 { font-size: 18pt; border-bottom: 2px solid #2563eb; padding-bottom: 0.2em; margin-top: 1.4em; }
h2 { font-size: 14pt; margin-top: 1.3em; }
h3 { font-size: 11.5pt; margin-top: 1em; color: #2563eb; }
p { margin: 0.6em 0; text-align: justify; }
ul, ol { margin: 0.5em 0 0.8em 1.2em; }
li { margin: 0.25em 0; }
strong { color: #1e293b; }
section { margin-bottom: 0.4em; }
"""

HTML_DOCUMENT_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>{css}</style>
</head>
<body>
<div class="cover">
  <div class="eyebrow">Research &amp; Evidence-Verification Report</div>
  <h1>{title}</h1>
  <div class="query">&ldquo;{query}&rdquo;</div>
  <div class="meta">
    <strong>Case</strong> {job_id_short} &nbsp;&middot;&nbsp;
    <strong>Generated</strong> {generated_at} &nbsp;&middot;&nbsp;
    <strong>Status</strong> {status}
  </div>
</div>
{body_html}
</body>
</html>"""


def render_report_pdf(
    *,
    title: str,
    query: str,
    job_id: str,
    status: str,
    report_markdown: str,
    router: ModelRouter,
) -> bytes:
    """Full pipeline: markdown -> Gemini-formatted HTML -> styled PDF bytes.
    This is the one function api/routes.py's new GET /research/{job_id}/report.pdf
    endpoint should call."""
    body_html = markdown_report_to_html(router, report_markdown)

    document = HTML_DOCUMENT_TEMPLATE.format(
        css=PDF_CSS,
        title=title,
        query=query,
        job_id_short=job_id[:8],
        generated_at=datetime.now(timezone.utc).strftime("%b %d, %Y %H:%M UTC"),
        status=status.replace("_", " ").title(),
        body_html=body_html,
    )

    pdf_bytes = HTML(string=document).write_pdf()
    return pdf_bytes