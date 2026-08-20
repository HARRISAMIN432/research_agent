import Link from "next/link";
import { StatusStamp } from "@/components/StatusStamp";
import { listJobs } from "@/lib/api";

function formatDate(iso: string) {
  try {
    return new Date(iso).toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return iso;
  }
}

export default async function JobsPage() {
  let jobs: Awaited<ReturnType<typeof listJobs>>["jobs"] = [];
  let loadError: string | null = null;
  try {
    const result = await listJobs(100);
    jobs = result.jobs;
  } catch {
    loadError =
      "Could not load the case log. Confirm the backend is running and the GET /research list endpoint has been added.";
  }

  return (
    <div className="mx-auto max-w-4xl px-5 py-10">
      <div className="flex items-baseline justify-between gap-4">
        <h1 className="font-display text-2xl font-semibold text-paper">
          Case log
        </h1>
        <Link
          href="/"
          className="stamp !rotate-0 text-[11px] text-verify-green hover:bg-verify-green/10 transition-colors"
        >
          + New case
        </Link>
      </div>

      {loadError && (
        <p className="mt-6 font-mono text-sm text-verify-red">{loadError}</p>
      )}

      {!loadError && jobs.length === 0 && (
        <p className="mt-6 text-paper-dim">
          No cases yet.{" "}
          <Link href="/" className="text-verify-amber hover:underline">
            Open one
          </Link>
          .
        </p>
      )}

      {!loadError && jobs.length > 0 && (
        <div className="mt-6 paper-card overflow-hidden">
          <table className="w-full text-left">
            <thead>
              <tr className="border-b border-ink-line font-mono text-[10px] uppercase tracking-[0.14em] text-paper-dim">
                <th className="px-4 py-3 font-medium">Query</th>
                <th className="px-4 py-3 font-medium whitespace-nowrap">
                  Status
                </th>
                <th className="px-4 py-3 font-medium whitespace-nowrap hidden sm:table-cell">
                  Updated
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-ink-line">
              {jobs.map((job) => (
                <tr key={job.job_id} className="hover:bg-ink transition-colors">
                  <td className="px-4 py-3 max-w-0">
                    <Link
                      href={`/jobs/${job.job_id}`}
                      className="block truncate text-[15px] text-paper hover:text-verify-amber transition-colors"
                      title={job.query}
                    >
                      {job.query}
                    </Link>
                  </td>
                  <td className="px-4 py-3 whitespace-nowrap">
                    <StatusStamp status={job.status} />
                  </td>
                  <td className="px-4 py-3 whitespace-nowrap font-mono text-xs text-paper-dim hidden sm:table-cell">
                    {formatDate(job.updated_at)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
