import type {
  JobListResponse,
  JobStatusResponse,
  ReviewRequest,
  StreamEvent,
} from "./types";

// Base URL of the FastAPI backend. Set NEXT_PUBLIC_API_BASE_URL to override
// for other environments; defaults to the local dev backend.
export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

export class ApiError extends Error {
  status: number;
  detail?: string;
  constructor(status: number, message: string, detail?: string) {
    super(message);
    this.status = status;
    this.detail = detail;
  }
}

async function parseJsonOrThrow(res: Response) {
  if (!res.ok) {
    let detail: string | undefined;
    try {
      const body = await res.json();
      detail = body?.detail ?? body?.error;
    } catch {
      // response wasn't JSON — leave detail undefined
    }
    throw new ApiError(res.status, `Request failed (${res.status})`, detail);
  }
  return res.json();
}

export async function getJob(jobId: string): Promise<JobStatusResponse> {
  const res = await fetch(`${API_BASE_URL}/research/${jobId}`, {
    cache: "no-store",
  });
  return parseJsonOrThrow(res);
}

// GET /research — requires the list endpoint patched into api/routes.py
// (jobs.list_jobs + JobListResponse). See backend_patch_jobs.py /
// backend_patch_routes.py.
export async function listJobs(limit = 50): Promise<JobListResponse> {
  const res = await fetch(`${API_BASE_URL}/research?limit=${limit}`, {
    cache: "no-store",
  });
  return parseJsonOrThrow(res);
}

/**
 * POST /research/stream starts a job AND begins streaming its SSE events in
 * the same response body (see api/routes.py). This helper kicks the POST
 * off and hands back the job_id parsed from the very first events, plus the
 * raw Response so the caller can read the rest of the stream itself.
 *
 * We can't know job_id ahead of time (the backend generates it), so instead
 * of trying to parse it out of the stream body here, the caller reads the
 * stream directly via readSseStream() and the job list route re-fetches
 * from GET /research to pick up the new row.
 */
export async function startResearch(query: string): Promise<Response> {
  const res = await fetch(`${API_BASE_URL}/research/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query }),
  });
  if (!res.ok) {
    let detail: string | undefined;
    try {
      const body = await res.json();
      detail = body?.detail ?? body?.error;
    } catch {
      // ignore
    }
    throw new ApiError(res.status, `Failed to start research (${res.status})`, detail);
  }
  return res;
}

export async function submitReview(
  jobId: string,
  payload: ReviewRequest
): Promise<Response> {
  const res = await fetch(`${API_BASE_URL}/research/${jobId}/review`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    let detail: string | undefined;
    try {
      const body = await res.json();
      detail = body?.detail ?? body?.error;
    } catch {
      // ignore
    }
    throw new ApiError(res.status, `Failed to submit review (${res.status})`, detail);
  }
  return res;
}

export function reconnectStreamUrl(jobId: string, afterId?: number) {
  const url = new URL(`${API_BASE_URL}/research/${jobId}/stream`);
  if (afterId) url.searchParams.set("last_event_id", String(afterId));
  return url.toString();
}

/**
 * Reads a fetch Response body as an SSE stream (`id: N\ndata: {...}\n\n`
 * frames — see api/event_stream.py) and invokes onEvent for each parsed
 * event. Works for both the POST /research/stream body and a GET
 * .../stream reconnect body, since both use the same JobEventBus.subscribe
 * framing.
 */
export async function readSseStream(
  res: Response,
  onEvent: (event: StreamEvent, eventId: number | null) => void,
  onDone?: () => void
): Promise<void> {
  const body = res.body;
  if (!body) {
    onDone?.();
    return;
  }
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    // SSE frames are separated by a blank line.
    let sepIndex: number;
    while ((sepIndex = buffer.indexOf("\n\n")) !== -1) {
      const frame = buffer.slice(0, sepIndex);
      buffer = buffer.slice(sepIndex + 2);

      let eventId: number | null = null;
      let dataLine: string | null = null;
      for (const line of frame.split("\n")) {
        if (line.startsWith("id: ")) {
          const parsed = Number(line.slice(4));
          eventId = Number.isNaN(parsed) ? null : parsed;
        } else if (line.startsWith("data: ")) {
          dataLine = line.slice(6);
        }
      }
      if (dataLine) {
        try {
          const parsed = JSON.parse(dataLine) as StreamEvent;
          onEvent(parsed, eventId);
        } catch {
          // Malformed frame — skip rather than crash the whole stream.
        }
      }
    }
  }
  onDone?.();
}
