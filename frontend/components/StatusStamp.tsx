import type { JobStatus } from "@/lib/types";

const STAMP_STYLES: Record<string, { color: string; label: string }> = {
  pending: { color: "var(--paper-dim)", label: "pending" },
  planning: { color: "var(--paper-dim)", label: "planning" },
  researching: { color: "var(--verify-amber)", label: "researching" },
  verifying: { color: "var(--verify-amber)", label: "verifying" },
  drafting: { color: "var(--verify-amber)", label: "drafting" },
  awaiting_review: { color: "var(--verify-amber)", label: "awaiting review" },
  approved: { color: "var(--verify-green)", label: "approved" },
  done: { color: "var(--verify-green)", label: "done" },
  rejected: { color: "var(--verify-red)", label: "rejected" },
  error: { color: "var(--verify-red)", label: "error" },
};

export function StatusStamp({ status }: { status: JobStatus }) {
  const style = STAMP_STYLES[status] ?? { color: "var(--paper-dim)", label: status };
  const isLive = status === "planning" || status === "researching" || status === "verifying" || status === "drafting";
  return (
    <span className="stamp text-[11px]" style={{ color: style.color }}>
      {isLive && <span className="live-dot mr-1.5 inline-block">●</span>}
      {style.label}
    </span>
  );
}
