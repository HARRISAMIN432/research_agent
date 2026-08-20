import { jsPDF } from "jspdf";

/**
 * Generates a professional PDF entirely in the client using jsPDF.
 * Implements blue headings (#1e3a8a, #2563eb) and clean margins/layout.
 */
export function generateClientPdf(
  jobId: string,
  query: string,
  status: string,
  reportMarkdown: string
) {
  // A4 dimensions: 210mm x 297mm
  const doc = new jsPDF({
    orientation: "portrait",
    unit: "mm",
    format: "a4",
  });

  const pageWidth = 210;
  const pageHeight = 297;
  const marginX = 20;
  const marginY = 25;
  const contentWidth = pageWidth - marginX * 2; // 170mm

  let currentY = 35;

  // Professional Color Scheme
  const primaryColor = [30, 58, 138]; // #1e3a8a - Dark Navy
  const secondaryColor = [37, 99, 235]; // #2563eb - Royal Blue
  const textColor = [30, 41, 59]; // #1e293b - Slate 800
  const mutedColor = [100, 116, 139]; // #64748b - Slate 500
  const lightBgColor = [241, 245, 249]; // #f1f5f9 - Slate 100

  // Helpers
  const setPrimary = () => doc.setTextColor(primaryColor[0], primaryColor[1], primaryColor[2]);
  const setSecondary = () => doc.setTextColor(secondaryColor[0], secondaryColor[1], secondaryColor[2]);
  const setMuted = () => doc.setTextColor(mutedColor[0], mutedColor[1], mutedColor[2]);
  const setBodyText = () => doc.setTextColor(textColor[0], textColor[1], textColor[2]);

  const drawHeaderFooter = (pageNumber: number, totalPages: number) => {
    // Header (skip on page 1 if it's the cover page)
    if (pageNumber > 1) {
      doc.setFont("helvetica", "normal");
      doc.setFontSize(8);
      doc.setTextColor(mutedColor[0], mutedColor[1], mutedColor[2]);
      doc.text("Research & Evidence-Verification Report", marginX, 15);
      doc.setDrawColor(226, 232, 240); // light gray line
      doc.setLineWidth(0.2);
      doc.line(marginX, 17, pageWidth - marginX, 17);
    }

    // Footer
    doc.setDrawColor(226, 232, 240);
    doc.setLineWidth(0.2);
    doc.line(marginX, pageHeight - 15, pageWidth - marginX, pageHeight - 15);

    doc.setFont("helvetica", "normal");
    doc.setFontSize(8);
    doc.setTextColor(mutedColor[0], mutedColor[1], mutedColor[2]);
    const dateStr = new Date().toLocaleDateString("en-US", {
      month: "short",
      day: "numeric",
      year: "numeric",
    });
    doc.text(`Generated: ${dateStr}`, marginX, pageHeight - 10);
    
    const pageStr = `Page ${pageNumber} of ${totalPages}`;
    doc.text(pageStr, pageWidth - marginX - doc.getTextWidth(pageStr), pageHeight - 10);
  };

  const addPageIfNeeded = (neededHeight: number) => {
    if (currentY + neededHeight > pageHeight - marginY) {
      doc.addPage();
      currentY = marginY;
      return true;
    }
    return false;
  };

  // --- 1. COVER PAGE / HEADER ---
  // Eyebrow
  doc.setFont("helvetica", "bold");
  doc.setFontSize(9);
  setSecondary();
  doc.text("RESEARCH & EVIDENCE-VERIFICATION REPORT", marginX, currentY);
  currentY += 8;

  // Title
  doc.setFont("helvetica", "bold");
  doc.setFontSize(24);
  setPrimary();
  const splitTitle = doc.splitTextToSize("Research Report", contentWidth);
  doc.text(splitTitle, marginX, currentY);
  currentY += splitTitle.length * 10;

  // Query block (Callout design with light blue background and blue border)
  const paddedQuery = `Query: "${query}"`;
  doc.setFont("helvetica", "italic");
  doc.setFontSize(11);
  setBodyText();
  const splitQuery = doc.splitTextToSize(paddedQuery, contentWidth - 8);
  const blockHeight = splitQuery.length * 5 + 6;

  // Draw light blue background
  doc.setFillColor(lightBgColor[0], lightBgColor[1], lightBgColor[2]);
  doc.rect(marginX, currentY, contentWidth, blockHeight, "F");
  // Left border
  doc.setDrawColor(secondaryColor[0], secondaryColor[1], secondaryColor[2]);
  doc.setLineWidth(1.2);
  doc.line(marginX, currentY, marginX, currentY + blockHeight);

  // Draw query text inside block
  doc.text(splitQuery, marginX + 4, currentY + 5);
  currentY += blockHeight + 8;

  // Metadata Row
  doc.setFont("helvetica", "normal");
  doc.setFontSize(9);
  setMuted();
  const dateText = new Date().toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
  doc.text(`Case ID: ${jobId.slice(0, 8)}   |   Status: ${status.replace("_", " ").toUpperCase()}   |   Date: ${dateText}`, marginX, currentY);
  currentY += 12;

  // Horizontal divider
  doc.setDrawColor(secondaryColor[0], secondaryColor[1], secondaryColor[2]);
  doc.setLineWidth(0.5);
  doc.line(marginX, currentY, pageWidth - marginX, currentY);
  currentY += 12;

  // --- 2. REPORT BODY PARSING ---
  const lines = reportMarkdown.split("\n");
  
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) {
      currentY += 4; // empty line spacing
      continue;
    }

    // Heading 1 (# Title)
    if (line.startsWith("# ")) {
      const text = line.substring(2);
      addPageIfNeeded(18);
      doc.setFont("helvetica", "bold");
      doc.setFontSize(18);
      setPrimary();
      
      const splitText = doc.splitTextToSize(text, contentWidth);
      doc.text(splitText, marginX, currentY);
      currentY += splitText.length * 7 + 4;
      
      // Bottom border for H1
      doc.setDrawColor(secondaryColor[0], secondaryColor[1], secondaryColor[2]);
      doc.setLineWidth(0.4);
      doc.line(marginX, currentY - 2, pageWidth - marginX, currentY - 2);
      currentY += 4;
    }
    // Heading 2 (## Section)
    else if (line.startsWith("## ")) {
      const text = line.substring(3);
      addPageIfNeeded(14);
      doc.setFont("helvetica", "bold");
      doc.setFontSize(14);
      setPrimary();
      
      const splitText = doc.splitTextToSize(text, contentWidth);
      doc.text(splitText, marginX, currentY);
      currentY += splitText.length * 6 + 4;
    }
    // Heading 3 (### Subsection)
    else if (line.startsWith("### ")) {
      const text = line.substring(4);
      addPageIfNeeded(12);
      doc.setFont("helvetica", "bold");
      doc.setFontSize(11);
      setSecondary();
      
      const splitText = doc.splitTextToSize(text, contentWidth);
      doc.text(splitText, marginX, currentY);
      currentY += splitText.length * 5 + 3;
    }
    // Bullet List item (- Item or * Item)
    else if (line.startsWith("- ") || line.startsWith("* ")) {
      const text = line.substring(2);
      addPageIfNeeded(10);
      doc.setFont("helvetica", "normal");
      doc.setFontSize(10.5);
      setBodyText();

      // Draw custom blue bullet point
      doc.setFillColor(secondaryColor[0], secondaryColor[1], secondaryColor[2]);
      doc.circle(marginX + 2.5, currentY - 1.2, 0.8, "F");

      const splitText = doc.splitTextToSize(text, contentWidth - 6);
      doc.text(splitText, marginX + 6, currentY);
      currentY += splitText.length * 5 + 2;
    }
    // Normal Paragraph
    else {
      addPageIfNeeded(12);
      doc.setFont("helvetica", "normal");
      doc.setFontSize(10.5);
      setBodyText();

      // Clean up markdown bold inline indicators (`**text**`) for clean rendering
      const cleanLine = line.replace(/\*\*/g, "");

      const splitText = doc.splitTextToSize(cleanLine, contentWidth);
      
      doc.text(splitText, marginX, currentY);
      currentY += splitText.length * 5 + 3;
    }
  }

  // Draw headers and footers on all pages
  const totalPages = doc.getNumberOfPages();
  for (let pageNum = 1; pageNum <= totalPages; pageNum++) {
    doc.setPage(pageNum);
    drawHeaderFooter(pageNum, totalPages);
  }

  // Save the PDF
  doc.save(`research-report-${jobId.slice(0, 8)}.pdf`);
}
