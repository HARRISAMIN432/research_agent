import Link from "next/link";
import { NewQueryForm } from "@/components/NewQueryForm";
import { StatusStamp } from "@/components/StatusStamp";
import { listJobs } from "@/lib/api";

export default async function HomePage() {
  let recentJobs: Awaited<ReturnType<typeof listJobs>>["jobs"] = [];
  let loadError: string | null = null;
  try {
    const result = await listJobs(5);
    recentJobs = result.jobs;
  } catch {
    loadError = "Could not reach the backend.";
  }

  return (
    <div className="mx-auto max-w-3xl px-5 py-10 sm:py-14">
      <p className="font-mono text-[11px] uppercase tracking-[0.2em] text-thread thread-dot">
        Evidence-verified reporting
      </p>
      <h1 className="mt-3 font-display text-3xl sm:text-4xl font-semibold leading-tight text-paper">
        Ask a question. Trace every claim to its source.
      </h1>
      <p className="mt-3 max-w-xl text-paper-dim">
        The agent plans a research strategy, gathers web and knowledge-base
        sources in parallel, verifies each extracted claim against evidence,
        and drafts a report — held for your approval before it&apos;s final.
      </p>

      <div className="mt-8">
        <NewQueryForm />
      </div>

      <div className="mt-10">
        <div className="flex items-baseline justify-between">
          <h2 className="font-mono text-[11px] uppercase tracking-[0.16em] text-paper-dim">
            Recent cases
          </h2>
          <Link
            href="/jobs"
            className="font-mono text-[11px] uppercase tracking-[0.16em] text-paper-dim hover:text-verify-amber transition-colors"
          >
            View all →
          </Link>
        </div>

        {loadError && (
          <p className="mt-3 font-mono text-sm text-verify-red">{loadError}</p>
        )}

        {!loadError && recentJobs.length === 0 && (
          <p className="mt-3 text-sm text-paper-dim">
            No cases opened yet. Start one above.
          </p>
        )}

        <ul className="mt-3 divide-y divide-ink-line border-t border-ink-line">
          {recentJobs.map((job) => (
            <li key={job.job_id}>
              <Link
                href={`/jobs/${job.job_id}`}
                className="flex items-center justify-between gap-4 py-3 group"
              >
                <span className="truncate text-[15px] text-paper group-hover:text-verify-amber transition-colors">
                  {job.query}
                </span>
                <StatusStamp status={job.status} />
              </Link>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
