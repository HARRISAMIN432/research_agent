import { jsPDF } from "jspdf";

/**
 * Client-side PDF export for the final report. There is no backend PDF
 * endpoint (api/routes.py only ever emits report text over SSE — see
 * jobs.py / mcp_tools.py), so this renders entirely in the browser.
 *
 * The report content coming out of an LLM report-generator node is
 * typically markdown (#/## headings, **bold**, -/* / numbered lists), so
 * this does a small markdown-aware layout pass instead of dumping raw
 * text — headings get real heading treatment, bullets get real bullets,
 * bold spans render bold. It intentionally does NOT try to be a full
 * markdown renderer (no tables, links, code blocks, nested lists) — that
 * covers the shapes a report_generator prompt realistically produces.
 */

const MARGIN = 54; // pt
const CONTENT_TOP = 92; // below the running header
const CONTENT_BOTTOM = 60; // above the running footer
const BODY_SIZE = 10.5;
const BODY_LEADING = 15;

const INK = [20, 22, 26] as const;
const INK_DIM = [110, 108, 100] as const;
const ACCENT = [111, 121, 92] as const; // muted verification-green, print-safe
const RULE = [205, 200, 188] as const;

type Block =
  | { kind: "h1" | "h2" | "h3"; text: string }
  | { kind: "bullet"; text: string }
  | { kind: "number"; index: number; text: string }
  | { kind: "para"; text: string }
  | { kind: "rule" };

function parseMarkdownish(content: string): Block[] {
  const lines = content.replace(/\r\n/g, "\n").split("\n");
  const blocks: Block[] = [];
  let paraBuf: string[] = [];
  let numberIndex = 1;

  function flushPara() {
    if (paraBuf.length) {
      blocks.push({ kind: "para", text: paraBuf.join(" ").trim() });
      paraBuf = [];
    }
  }

  for (const raw of lines) {
    const line = raw.trimEnd();
    const trimmed = line.trim();

    if (trimmed === "") {
      flushPara();
      continue;
    }
    if (/^---+$/.test(trimmed) || /^\*\*\*+$/.test(trimmed)) {
      flushPara();
      blocks.push({ kind: "rule" });
      continue;
    }
    const h3 = trimmed.match(/^###\s+(.*)/);
    const h2 = trimmed.match(/^##\s+(.*)/);
    const h1 = trimmed.match(/^#\s+(.*)/);
    if (h3) {
      flushPara();
      blocks.push({ kind: "h3", text: h3[1] });
      numberIndex = 1;
      continue;
    }
    if (h2) {
      flushPara();
      blocks.push({ kind: "h2", text: h2[1] });
      numberIndex = 1;
      continue;
    }
    if (h1) {
      flushPara();
      blocks.push({ kind: "h1", text: h1[1] });
      numberIndex = 1;
      continue;
    }
    const bullet = trimmed.match(/^[-*•]\s+(.*)/);
    if (bullet) {
      flushPara();
      blocks.push({ kind: "bullet", text: bullet[1] });
      continue;
    }
    const numbered = trimmed.match(/^\d+[.)]\s+(.*)/);
    if (numbered) {
      flushPara();
      blocks.push({ kind: "number", index: numberIndex++, text: numbered[1] });
      continue;
    }
    paraBuf.push(trimmed);
  }
  flushPara();
  return blocks;
}

// Splits "text with **bold** spans" into typed runs for inline rendering.
function splitInlineBold(text: string): { text: string; bold: boolean }[] {
  const parts = text.split(/(\*\*[^*]+\*\*)/g).filter(Boolean);
  return parts.map((part) => {
    const m = part.match(/^\*\*([^*]+)\*\*$/);
    return m ? { text: m[1], bold: true } : { text: part, bold: false };
  });
}

export function downloadReportAsPdf(opts: {
  title: string;
  query: string;
  content: string;
  jobId: string;
  totalClaims?: number | null;
  status?: string;
}) {
  const { title, query, content, jobId, totalClaims, status } = opts;
  const doc = new jsPDF({ unit: "pt", format: "a4" });
  const pageWidth = doc.internal.pageSize.getWidth();
  const pageHeight = doc.internal.pageSize.getHeight();
  const usableWidth = pageWidth - MARGIN * 2;
  const generatedAt = new Date();

  let y = CONTENT_TOP;
  let pageNum = 1;

  function drawChrome() {
    // Running header
    doc.setFont("helvetica", "bold");
    doc.setFontSize(9);
    doc.setTextColor(...INK);
    doc.text(title.toUpperCase(), MARGIN, 40);
    doc.setFont("helvetica", "normal");
    doc.setTextColor(...INK_DIM);
    doc.text(`Case ${jobId.slice(0, 8)}`, pageWidth - MARGIN, 40, { align: "right" });
    doc.setDrawColor(...RULE);
    doc.setLineWidth(0.75);
    doc.line(MARGIN, 50, pageWidth - MARGIN, 50);

    // Running footer
    doc.setFontSize(8);
    doc.setTextColor(...INK_DIM);
    doc.text(
      `Generated ${generatedAt.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" })}`,
      MARGIN,
      pageHeight - 36
    );
    doc.text(`Page ${pageNum}`, pageWidth - MARGIN, pageHeight - 36, { align: "right" });
    doc.setDrawColor(...RULE);
    doc.line(MARGIN, pageHeight - 46, pageWidth - MARGIN, pageHeight - 46);
  }

  function newPage() {
    doc.addPage();
    pageNum += 1;
    y = CONTENT_TOP;
    drawChrome();
  }

  function ensureSpace(need: number) {
    if (y + need > pageHeight - CONTENT_BOTTOM) newPage();
  }

  // Wraps a run of {text,bold} inline spans across lines of maxWidth,
  // rendering each line with mixed-weight segments left-to-right.
  function renderInline(
    runs: { text: string; bold: boolean }[],
    x: number,
    maxWidth: number,
    size: number,
    leading: number,
    color: readonly [number, number, number] = INK
  ) {
    doc.setFontSize(size);
    doc.setTextColor(...color);

    // Tokenize into words while preserving bold flag per word.
    const words: { text: string; bold: boolean }[] = [];
    for (const run of runs) {
      for (const w of run.text.split(/(\s+)/).filter((s) => s !== "")) {
        if (/^\s+$/.test(w)) continue;
        words.push({ text: w, bold: run.bold });
      }
    }

    let line: { text: string; bold: boolean }[] = [];
    let lineWidth = 0;
    const spaceWidth = doc.getStringUnitWidth(" ") * size;

    function flushLine() {
      if (line.length === 0) return;
      ensureSpace(leading);
      let cx = x;
      for (const w of line) {
        doc.setFont("helvetica", w.bold ? "bold" : "normal");
        doc.text(w.text, cx, y);
        cx += doc.getTextWidth(w.text + " ");
      }
      y += leading;
      line = [];
      lineWidth = 0;
    }

    for (const word of words) {
      doc.setFont("helvetica", word.bold ? "bold" : "normal");
      const w = doc.getTextWidth(word.text);
      if (lineWidth + w > maxWidth && line.length > 0) flushLine();
      line.push(word);
      lineWidth += w + spaceWidth;
    }
    flushLine();
  }

  // --- Cover section ---
  doc.setFont("helvetica", "bold");
  doc.setFontSize(22);
  doc.setTextColor(...INK);
  const titleLines = doc.splitTextToSize(title, usableWidth);
  doc.text(titleLines, MARGIN, 90);
  let coverY = 90 + titleLines.length * 26;

  doc.setDrawColor(...ACCENT);
  doc.setLineWidth(2);
  doc.line(MARGIN, coverY + 10, MARGIN + 64, coverY + 10);
  coverY += 34;

  doc.setFont("helvetica", "normal");
  doc.setFontSize(10);
  doc.setTextColor(...INK_DIM);
  doc.text("RESEARCH QUERY", MARGIN, coverY);
  coverY += 16;
  doc.setFontSize(12.5);
  doc.setTextColor(...INK);
  const queryLines = doc.splitTextToSize(query, usableWidth);
  doc.text(queryLines, MARGIN, coverY);
  coverY += queryLines.length * 17 + 24;

  const metaCols: [string, string][] = [
    ["CASE ID", jobId],
    ["GENERATED", generatedAt.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })],
  ];
  if (typeof totalClaims === "number") {
    metaCols.push(["CLAIMS VERIFIED", String(totalClaims)]);
  }
  metaCols.push(["STATUS", status ? status.replace(/_/g, " ") : "Approved"]);

  const colWidth = usableWidth / 2;
  metaCols.forEach(([label, value], i) => {
    const cx = MARGIN + (i % 2) * colWidth;
    const cy = coverY + Math.floor(i / 2) * 40;
    doc.setFont("helvetica", "normal");
    doc.setFontSize(8.5);
    doc.setTextColor(...INK_DIM);
    doc.text(label, cx, cy);
    doc.setFont("helvetica", "bold");
    doc.setFontSize(11);
    doc.setTextColor(...INK);
    const valueLines = doc.splitTextToSize(value, colWidth - 20);
    doc.text(valueLines, cx, cy + 15);
  });
  coverY += Math.ceil(metaCols.length / 2) * 40 + 20;

  doc.setDrawColor(...RULE);
  doc.setLineWidth(0.75);
  doc.line(MARGIN, coverY, pageWidth - MARGIN, coverY);

  // Body starts on its own page so the cover reads cleanly.
  newPage();

  // --- Body ---
  const blocks = parseMarkdownish(content);
  for (const block of blocks) {
    switch (block.kind) {
      case "h1": {
        ensureSpace(30);
        y += 6;
        renderInline(splitInlineBold(block.text), MARGIN, usableWidth, 15, 19);
        doc.setDrawColor(...ACCENT);
        doc.setLineWidth(1.5);
        doc.line(MARGIN, y + 2, MARGIN + 28, y + 2);
        y += 14;
        break;
      }
      case "h2": {
        ensureSpace(26);
        y += 4;
        renderInline(splitInlineBold(block.text), MARGIN, usableWidth, 13, 17);
        y += 6;
        break;
      }
      case "h3": {
        ensureSpace(22);
        y += 2;
        renderInline(splitInlineBold(block.text), MARGIN, usableWidth, 11.5, 16);
        y += 4;
        break;
      }
      case "bullet": {
        ensureSpace(BODY_LEADING);
        doc.setFillColor(...ACCENT);
        doc.circle(MARGIN + 4, y - 3.2, 1.6, "F");
        renderInline(
          splitInlineBold(block.text),
          MARGIN + 14,
          usableWidth - 14,
          BODY_SIZE,
          BODY_LEADING
        );
        break;
      }
      case "number": {
        ensureSpace(BODY_LEADING);
        doc.setFont("helvetica", "bold");
        doc.setFontSize(BODY_SIZE);
        doc.setTextColor(...ACCENT);
        doc.text(`${block.index}.`, MARGIN, y);
        renderInline(
          splitInlineBold(block.text),
          MARGIN + 18,
          usableWidth - 18,
          BODY_SIZE,
          BODY_LEADING
        );
        break;
      }
      case "rule": {
        ensureSpace(20);
        doc.setDrawColor(...RULE);
        doc.setLineWidth(0.75);
        doc.line(MARGIN, y, pageWidth - MARGIN, y);
        y += 16;
        break;
      }
      case "para": {
        renderInline(splitInlineBold(block.text), MARGIN, usableWidth, BODY_SIZE, BODY_LEADING);
        y += 6;
        break;
      }
    }
  }

  doc.save(`research-report-${jobId.slice(0, 8)}.pdf`);
}
