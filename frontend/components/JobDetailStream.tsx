"use client";

import { useEffect, useRef, useState } from "react";
import {
  ApiError,
  reconnectStreamUrl,
  readSseStream,
  submitReview,
} from "@/lib/api";
import { StatusStamp } from "@/components/StatusStamp";
import { downloadReportAsPdf } from "@/lib/pdf";
import type {
  JobStatus,
  LowConfidenceClaim,
  ReviewAction,
  RunLogEntry,
  StreamEvent,
} from "@/lib/types";

/**
 * report_draft / final_report are documented in api/routes.py as plain
 * strings, but in practice can arrive as a LangChain-style content object
 * ({type, text, extras, ...}) or an array of such blocks, depending on
 * what the report_generator node puts in state and how it round-trips
 * through the checkpointer/SSE JSON encoding. Render defensively rather
 * than assuming — React throws if you hand it a raw object as a child.
 */
function coerceReportText(value: unknown): string {
  if (typeof value === "string") return value;
  if (Array.isArray(value)) return value.map(coerceReportText).join("\n\n");
  if (value && typeof value === "object") {
    const obj = value as Record<string, unknown>;
    if (typeof obj.text === "string") return obj.text;
    if (typeof obj.content === "string") return obj.content;
    try {
      return JSON.stringify(value, null, 2);
    } catch {
      return String(value);
    }
  }
  return value == null ? "" : String(value);
}

export function JobDetailStream({
  jobId,
  query,
  initialStatus,
}: {
  jobId: string;
  query: string;
  initialStatus: JobStatus;
}) {
  const [runLog, setRunLog] = useState<RunLogEntry[]>([]);
  const [status, setStatus] = useState<JobStatus>(initialStatus);
  const [awaitingReview, setAwaitingReview] = useState<
    Extract<StreamEvent, { type: "awaiting_review" }> | null
  >(null);
  const [finalReport, setFinalReport] = useState<unknown>(null);
  const [totalClaims, setTotalClaims] = useState<number | null>(null);
  const [rejected, setRejected] = useState(false);
  const [streamError, setStreamError] = useState<string | null>(null);
  const [connected, setConnected] = useState(true);
  const [reconnectKey, setReconnectKey] = useState(0);
  const lastEventId = useRef<number>(0);

  useEffect(() => {
    let cancelled = false;

    async function connect() {
      try {
        const res = await fetch(
          reconnectStreamUrl(jobId, lastEventId.current || undefined),
          { headers: { Accept: "text/event-stream" } }
        );
        if (!res.ok) {
          if (!cancelled) setStreamError(`Stream connection failed (${res.status}).`);
          return;
        }
        setConnected(true);
        await readSseStream(
          res,
          (event, eventId) => {
            if (cancelled) return;
            if (eventId !== null) lastEventId.current = eventId;

            switch (event.type) {
              case "node_update":
                setRunLog((log) => [
                  ...log,
                  { id: eventId ?? log.length, event },
                ]);
                // node_update never carries a job status directly, but the
                // header stamp was previously frozen at whatever status the
                // server-rendered page saw on initial load (usually
                // "planning" — see JobDetailPage). Advance it here so the
                // stamp actually reflects progress instead of appearing
                // stuck for the whole run.
                setStatus((prev) =>
                  prev === "planning" || prev === "pending" || prev === "awaiting_review"
                    ? "researching"
                    : prev
                );
                break;
              case "awaiting_review":
                setAwaitingReview(event);
                setStatus("awaiting_review");
                if (typeof event.total_claims === "number") setTotalClaims(event.total_claims);
                break;
              case "final_report":
                setFinalReport(event.final_report);
                setStatus("done");
                break;
              case "rejected":
                setRejected(true);
                setStatus("rejected");
                break;
              case "status":
                setStatus(event.status);
                break;
              case "error":
                setStreamError(event.detail);
                setStatus("error");
                break;
            }
          },
          () => {
            if (!cancelled) setConnected(false);
          }
        );
      } catch {
        if (!cancelled) {
          setConnected(false);
          setStreamError("Lost connection to the stream.");
        }
      }
    }

    connect();
    return () => {
      cancelled = true;
    };
    // Reconnects when the job id changes, or when reconnectKey is bumped
    // (after a review is submitted). The backend closes the current
    // JobEventBus the moment `awaiting_review` fires and opens a brand new
    // bus for the resumed run once /review is called (see
    // event_stream.create_bus's docstring) — so submitting a review always
    // requires a fresh GET .../stream connection, not just clearing local
    // state, or the resumed run's events (including the final report) are
    // silently dropped.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jobId, reconnectKey]);

  const isTerminal = status === "done" || status === "rejected" || status === "error";

  return (
    <div className="space-y-8">
      <div className="flex justify-end -mt-2">
        <StatusStamp status={status} />
      </div>

      <RunLog entries={runLog} connected={connected} isTerminal={isTerminal} />

      {streamError && (
        <div className="paper-card border-verify-red/40 p-4">
          <p className="font-mono text-[11px] uppercase tracking-[0.14em] text-verify-red">
            Error
          </p>
          <p className="mt-1 text-sm text-paper">{streamError}</p>
        </div>
      )}

      {awaitingReview && !finalReport && !rejected && (
        <ReviewPanel
          jobId={jobId}
          payload={awaitingReview}
          onSubmitted={() => {
            setAwaitingReview(null);
            lastEventId.current = 0;
            setRunLog([]); // new bus starts its own event-id sequence from 1
            setReconnectKey((k) => k + 1);
          }}
        />
      )}

      {Boolean(finalReport) && (
        <FinalReport
          content={finalReport}
          jobId={jobId}
          query={query}
          totalClaims={totalClaims}
          status={status}
        />
      )}

      {rejected && !finalReport && (
        <div className="paper-card border-verify-red/40 p-5">
          <p className="stamp text-[11px] text-verify-red">rejected</p>
          <p className="mt-3 text-sm text-paper-dim">
            This case was rejected during review. No final report was produced.
          </p>
        </div>
      )}
    </div>
  );
}

function RunLog({
  entries,
  connected,
  isTerminal,
}: {
  entries: RunLogEntry[];
  connected: boolean;
  isTerminal: boolean;
}) {
  return (
    <div className="paper-card p-5">
      <div className="flex items-center justify-between">
        <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-paper-dim">
          Run log
        </p>
        {!isTerminal && (
          <span
            className={`font-mono text-[10px] uppercase tracking-[0.14em] ${
              connected ? "text-verify-green" : "text-paper-dim"
            }`}
          >
            {connected ? "● live" : "○ disconnected"}
          </span>
        )}
      </div>

      {entries.length === 0 ? (
        <p className="mt-3 text-sm text-paper-dim">
          Waiting for the graph to start…
        </p>
      ) : (
        <ol className="mt-3 space-y-1.5">
          {entries.map((entry, i) => {
            const ev = entry.event as Extract<StreamEvent, { type: "node_update" }>;
            return (
              <li
                key={`${entry.id}-${i}`}
                className="flex items-baseline gap-3 font-mono text-[13px]"
              >
                <span className="text-thread w-6 shrink-0 text-right">
                  {String(i + 1).padStart(2, "0")}
                </span>
                <span className="text-paper">{ev.node}</span>
                {ev.model_used && (
                  <span className="text-paper-dim">via {ev.model_used}</span>
                )}
                <span className="ml-auto text-paper-dim shrink-0">
                  {ev.duration_ms.toFixed(0)}ms
                </span>
              </li>
            );
          })}
        </ol>
      )}
    </div>
  );
}

function ReviewPanel({
  jobId,
  payload,
  onSubmitted,
}: {
  jobId: string;
  payload: Extract<StreamEvent, { type: "awaiting_review" }>;
  onSubmitted: () => void;
}) {
  const [notes, setNotes] = useState("");
  const [submittingAction, setSubmittingAction] = useState<ReviewAction | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function handleAction(action: ReviewAction) {
    if (submittingAction) return;
    setSubmittingAction(action);
    setError(null);
    try {
      const res = await submitReview(jobId, {
        action,
        notes: notes.trim() || null,
      });
      // The resume runs and streams its own events into a fresh bus (see
      // api/event_stream.py create_bus docstring) — we don't need this
      // response body directly since JobDetailStream reconnects to
      // GET .../stream from the top, which will pick up the new bus.
      res.body?.cancel().catch(() => {});
      onSubmitted();
    } catch (err) {
      setError(
        err instanceof ApiError ? err.detail ?? err.message : "Could not submit review."
      );
      setSubmittingAction(null);
    }
  }

  return (
    <div className="paper-card p-5 sm:p-6">
      <p className="stamp text-[11px] text-verify-amber">awaiting review</p>

      <div className="mt-4">
        <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-paper-dim">
          Report draft
        </p>
        <div className="mt-2 whitespace-pre-wrap text-[15px] leading-relaxed text-paper font-body">
          {coerceReportText(payload.report_draft)}
        </div>
      </div>

      <div className="mt-5 flex flex-wrap gap-x-6 gap-y-1 font-mono text-xs text-paper-dim">
        {payload.total_claims !== null && (
          <span>{payload.total_claims} claims traced to evidence</span>
        )}
        {payload.low_confidence_claims && payload.low_confidence_claims.length > 0 && (
          <span className="text-verify-amber">
            {payload.low_confidence_claims.length} low-confidence
          </span>
        )}
      </div>

      {payload.low_confidence_claims && payload.low_confidence_claims.length > 0 && (
        <LowConfidenceList claims={payload.low_confidence_claims} />
      )}

      <div className="mt-6 border-t border-ink-line pt-5">
        <label
          htmlFor="review-notes"
          className="font-mono text-[11px] uppercase tracking-[0.16em] text-paper-dim"
        >
          Notes (optional)
        </label>
        <textarea
          id="review-notes"
          value={notes}
          onChange={(e) => setNotes(e.target.value)}
          rows={2}
          placeholder="What should change on revision, or why this is being rejected…"
          className="mt-2 w-full resize-none rounded-sm border border-ink-line bg-ink px-3 py-2 text-sm text-paper placeholder:text-paper-dim/70 focus:outline-none focus-visible:outline-2 focus-visible:outline-verify-amber"
        />

        <div className="mt-4 flex flex-wrap gap-3">
          <button
            onClick={() => handleAction("approved")}
            disabled={submittingAction !== null}
            className="stamp !rotate-0 text-[12px] text-verify-green hover:bg-verify-green/10 transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
          >
            {submittingAction === "approved" ? "Approving…" : "Approve"}
          </button>
          <button
            onClick={() => handleAction("revise")}
            disabled={submittingAction !== null}
            className="stamp !rotate-0 text-[12px] text-verify-amber hover:bg-verify-amber/10 transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
          >
            {submittingAction === "revise" ? "Sending back…" : "Request revision"}
          </button>
          <button
            onClick={() => handleAction("rejected")}
            disabled={submittingAction !== null}
            className="stamp !rotate-0 text-[12px] text-verify-red hover:bg-verify-red/10 transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
          >
            {submittingAction === "rejected" ? "Rejecting…" : "Reject"}
          </button>
        </div>

        {error && <p className="mt-3 font-mono text-sm text-verify-red">{error}</p>}
      </div>
    </div>
  );
}

function LowConfidenceList({ claims }: { claims: LowConfidenceClaim[] }) {
  return (
    <div className="mt-4">
      <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-paper-dim">
        Flagged claims
      </p>
      <ul className="mt-2 space-y-2">
        {claims.map((claim, i) => (
          <li
            key={claim.id ?? i}
            className="border-l-2 border-verify-amber/60 pl-3 text-sm text-paper-dim"
          >
            {claim.text ?? JSON.stringify(claim)}
            {typeof claim.confidence === "number" && (
              <span className="ml-2 font-mono text-xs text-verify-amber">
                {(claim.confidence * 100).toFixed(0)}%
              </span>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}

function FinalReport({
  content,
  jobId,
  query,
  totalClaims,
  status,
}: {
  content: unknown;
  jobId: string;
  query: string;
  totalClaims: number | null;
  status: JobStatus;
}) {
  const text = coerceReportText(content);

  return (
    <div className="paper-card p-5 sm:p-6">
      <div className="flex items-center justify-between gap-4">
        <p className="stamp text-[11px] text-verify-green">final report</p>
        <button
          onClick={() =>
            downloadReportAsPdf({
              title: "Research Report",
              query,
              content: text,
              jobId,
              totalClaims,
              status: status,
            })
          }
          className="font-mono text-[11px] uppercase tracking-[0.14em] text-paper-dim hover:text-verify-amber transition-colors"
        >
          ↓ Download PDF
        </button>
      </div>
      <div className="mt-4 whitespace-pre-wrap text-[15px] leading-relaxed text-paper font-body">
        {text}
      </div>
    </div>
  );
}
