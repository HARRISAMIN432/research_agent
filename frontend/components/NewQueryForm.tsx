"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";
import { ApiError, startResearch } from "@/lib/api";

export function NewQueryForm() {
  const router = useRouter();
  const [query, setQuery] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = query.trim();
    if (!trimmed || submitting) return;
    setSubmitting(true);
    setError(null);
    try {
      // We start the stream here (in-memory), then hand the still-open
      // Response over to the job detail page via sessionStorage isn't
      // possible for a stream — instead we just start it and let the job
      // detail page open its own connection via GET .../stream, which
      // replays the buffered history from event 0 (see event_stream.py).
      // Kicking off the POST here means the job exists in the DB by the
      // time we navigate, without the detail page racing an empty list.
      const res = await startResearch(trimmed);
      // Drain a little of the body just to surface the job_id fast — the
      // detail page will do its own full read via GET reconnect, so we
      // don't need to hold this connection open. Cancel it once we've
      // pulled the first awaiting-review/job info isn't available in the
      // stream directly (job_id isn't in node_update events), so instead
      // we just navigate to a "starting" state and let the list resolve.
      res.body?.cancel().catch(() => {});
      router.push(`/jobs?justStarted=1`);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail ?? err.message : "Could not start research.");
      setSubmitting(false);
    }
  }

  return (
    <form onSubmit={handleSubmit} className="paper-card p-5 sm:p-6">
      <label htmlFor="query" className="font-mono text-[11px] uppercase tracking-[0.16em] text-paper-dim">
        Open a case
      </label>
      <p className="mt-1 mb-4 text-sm text-paper-dim">
        Give the agent a research question. It will plan, gather sources, verify claims against evidence, and pause for your review before finalizing.
      </p>
      <textarea
        id="query"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        rows={3}
        maxLength={4000}
        placeholder="e.g. What are the main risks of grid-scale battery storage adoption?"
        className="w-full resize-none rounded-sm border border-ink-line bg-ink px-3 py-2.5 font-body text-[15px] text-paper placeholder:text-paper-dim/70 focus:outline-none focus-visible:outline-2 focus-visible:outline-verify-amber"
      />
      <div className="mt-3 flex items-center justify-between gap-3">
        <span className="font-mono text-[11px] text-paper-dim">{query.length}/4000</span>
        <button
          type="submit"
          disabled={!query.trim() || submitting}
          className="stamp !rotate-0 text-[12px] text-verify-green disabled:cursor-not-allowed disabled:opacity-40 hover:bg-verify-green/10 transition-colors"
        >
          {submitting ? "Starting…" : "Start research"}
        </button>
      </div>
      {error && (
        <p className="mt-3 text-sm text-verify-red font-mono">{error}</p>
      )}
    </form>
  );
}
