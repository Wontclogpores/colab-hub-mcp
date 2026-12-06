import type { JobRow, SqlStorageLike } from "../types";
import { extractDriveIdFromUrl } from "../drive/client";

/**
 * SQL predicate verifying that a parent pipeline stage is both `completed` AND
 * no longer holding an active/deleting Colab runtime (`runtime_cleanup_state`
 * in `('none', 'deleted')`). Prevents the next stage from racing Colab quota or
 * runtime teardown right after the parent completion webhook arrives.
 */
export const PARENT_STAGE_READY_SQL = `(
  j.depends_on_job_id IS NULL
  OR EXISTS (
    SELECT 1 FROM jobs p
    WHERE p.id = j.depends_on_job_id
      AND p.status = 'completed'
      AND p.runtime_cleanup_state IN ('none', 'deleted', 'released_to_pool')
  )
)`;

/**
 * Resolves `$PREV_OUTPUT` (from the completed parent stage's Drive output folder)
 * or extracts a Drive folder/file ID from a Google Drive URL, persisting the
 * normalized ID back to `jobs.drive_input` before provisioning.
 */
export function resolveStageDriveInput(sql: SqlStorageLike, job: JobRow): string | null {
  let resolvedInput = job.drive_input;
  if (resolvedInput === "$PREV_OUTPUT" && job.depends_on_job_id) {
    const parent = sql
      .exec<JobRow>(`SELECT * FROM jobs WHERE id = ? LIMIT 1`, job.depends_on_job_id)
      .toArray()[0];
    resolvedInput = parent?.drive_output_folder_id ?? null;
    sql.exec(`UPDATE jobs SET drive_input = ? WHERE id = ?`, resolvedInput, job.id);
    return resolvedInput;
  }
  if (resolvedInput) {
    const extracted = extractDriveIdFromUrl(resolvedInput);
    if (extracted) {
      resolvedInput = extracted;
      sql.exec(`UPDATE jobs SET drive_input = ? WHERE id = ?`, resolvedInput, job.id);
    }
  }
  return resolvedInput;
}

/**
 * Returns all stage rows belonging to a pipeline ordered by `stage_index ASC`.
 */
export function getPipelineStages(sql: SqlStorageLike, pipelineId: string): JobRow[] {
  return sql
    .exec<JobRow>(`SELECT * FROM jobs WHERE pipeline_id = ? ORDER BY stage_index ASC`, pipelineId)
    .toArray();
}

/**
 * Marks downstream `queued`/`awaiting_auth` stages in the same pipeline as
 * `blocked_by_failure` when an upstream stage fails or is cancelled.
 */
export function cascadeBlockedByFailure(
  sql: SqlStorageLike,
  pipelineId: string | null,
  stageIndex: number
): number {
  if (!pipelineId) return 0;
  const res = sql.exec(
    `UPDATE jobs
     SET status = 'blocked_by_failure',
         progress_msg = 'Tertahan karena tahap sebelumnya gagal/dibatalkan',
         tg_notify_pending = CASE WHEN telegram_message_id IS NOT NULL THEN 1 ELSE tg_notify_pending END
     WHERE pipeline_id = ?
       AND stage_index > ?
       AND status IN ('queued', 'awaiting_auth')`,
    pipelineId,
    stageIndex
  );
  return res.rowsWritten;
}

/**
 * Re-queues downstream `blocked_by_failure` stages when an upstream stage is
 * resumed so the pipeline relay continues automatically upon parent completion.
 */
export function unblockDownstreamStages(
  sql: SqlStorageLike,
  pipelineId: string | null,
  stageIndex: number
): number {
  if (!pipelineId) return 0;
  const res = sql.exec(
    `UPDATE jobs
     SET status = 'queued',
         progress_msg = 'Menunggu tahap sebelumnya selesai',
         tg_notify_pending = CASE WHEN telegram_message_id IS NOT NULL THEN 1 ELSE tg_notify_pending END
     WHERE pipeline_id = ?
       AND stage_index > ?
       AND status = 'blocked_by_failure'`,
    pipelineId,
    stageIndex
  );
  return res.rowsWritten;
}
