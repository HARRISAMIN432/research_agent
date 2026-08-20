import Link from "next/link";
import { notFound } from "next/navigation";
import { JobDetailStream } from "@/components/JobDetailStream";
import { ApiError, getJob } from "@/lib/api";

export default async function JobDetailPage({
  params,
}: {
  params: Promise<{ jobId: string }>;
}) {
  const { jobId } = await params;

  let job;
  try {
    job = await getJob(jobId);
  } catch (err) {
    if (err instanceof ApiError && err.status === 404) notFound();
    throw err;
  }

  return (
    <div className="mx-auto max-w-4xl px-5 py-10">
      <Link
        href="/jobs"
        className="font-mono text-[11px] uppercase tracking-[0.16em] text-paper-dim hover:text-verify-amber transition-colors"
      >
        ← Case log
      </Link>

      <div className="mt-4">
        <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-thread thread-dot">
          Case {job.job_id.slice(0, 8)}
        </p>
        <h1 className="mt-2 font-display text-2xl sm:text-3xl font-semibold leading-snug text-paper">
          {job.query}
        </h1>
      </div>

      <div className="mt-8">
        <JobDetailStream jobId={job.job_id} query={job.query} initialStatus={job.status} />
      </div>
    </div>
  );
}
