import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = {
  title: "Research & Evidence-Verification Agent",
  description:
    "Plan, research, and verify — every claim in the final report traces to sourced evidence.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="min-h-full flex flex-col bg-ink text-paper">
        <header className="border-b border-ink-line">
          <div className="mx-auto max-w-5xl px-5 py-4 flex items-center justify-between">
            <Link href="/" className="flex items-baseline gap-2 group">
              <span className="font-display font-semibold text-lg tracking-tight text-paper">
                Dossier
              </span>
              <span className="font-mono text-[11px] uppercase tracking-[0.2em] text-paper-dim">
                Research &amp; Verification
              </span>
            </Link>
            <Link
              href="/jobs"
              className="font-mono text-xs uppercase tracking-[0.14em] text-paper-dim hover:text-verify-amber transition-colors"
            >
              Case log
            </Link>
          </div>
        </header>
        <main className="flex-1">{children}</main>
        <footer className="border-t border-ink-line">
          <div className="mx-auto max-w-5xl px-5 py-4 font-mono text-[11px] uppercase tracking-[0.16em] text-paper-dim">
            Every claim traces to evidence. No report ships without review.
          </div>
        </footer>
      </body>
    </html>
  );
}
