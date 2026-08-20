// Mirrors api/schemas.py and the SSE event shapes documented in
// api/routes.py's module docstring. Kept as the single source of truth on
// the frontend so components don't redeclare shapes ad hoc.

export type JobStatus =
  | "planning"
  | "awaiting_review"
  | "done"
  | "rejected"
  | "error"
  | string; // backend can add statuses; don't hard-fail on an unknown one

export interface JobStatusResponse {
  job_id: string;
  status: JobStatus;
  query: string;
  created_at: string;
  updated_at: string;
}

export interface StartResearchAccepted {
  job_id: string;
  thread_id: string;
  stream_url: string;
}

export interface JobListItem {
  job_id: string;
  status: JobStatus;
  query: string;
  created_at: string;
  updated_at: string;
}

export interface JobListResponse {
  jobs: JobListItem[];
}

export type ReviewAction = "approved" | "revise" | "rejected";

export interface ReviewRequest {
  action: ReviewAction;
  notes?: string | null;
}

export interface LowConfidenceClaim {
  // Shape not pinned by the backend docstring beyond "claims" — render
  // defensively rather than assuming exact fields.
  id?: string;
  text?: string;
  confidence?: number;
  [key: string]: unknown;
}

export type StreamEvent =
  | {
      type: "node_update";
      node: string;
      model_used: string | null;
      duration_ms: number;
    }
  | {
      type: "awaiting_review";
      job_id: string;
      thread_id: string;
      report_draft: string;
      total_claims: number | null;
      low_confidence_claims: LowConfidenceClaim[] | null;
    }
  | {
      type: "final_report";
      job_id: string;
      final_report: string;
    }
  | {
      type: "rejected";
      job_id: string;
      human_decision: "rejected";
    }
  | {
      type: "status";
      job_id: string;
      status: JobStatus;
    }
  | {
      type: "error";
      detail: string;
    };

export interface RunLogEntry {
  id: number;
  event: StreamEvent;
}
