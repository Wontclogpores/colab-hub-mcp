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
 * Resolves a single Drive reference token (`$PREV_OUTPUT`, `$STAGE_N`, `$JOB:<id>`,
 * or a `drive.google.com` URL) to a concrete Drive folder/file ID.
 */
export function resolveSingleDriveRef(
  sql: SqlStorageLike,
  job: JobRow,
  rawRef: string
): string | null {
  const ref = rawRef.trim();
  if (!ref) return null;

  if (ref === "$PREV_OUTPUT") {
    if (!job.depends_on_job_id) return null;
    const parent = sql
      .exec<Pick<JobRow, "drive_output_folder_id">>(
        `SELECT drive_output_folder_id FROM jobs WHERE id = ? LIMIT 1`,
        job.depends_on_job_id
      )
      .toArray()[0];
    return parent?.drive_output_folder_id ?? null;
  }

  const stageMatch = ref.match(/^\$STAGE_(\d+)$/);
  if (stageMatch) {
    if (!job.pipeline_id) return null;
    const targetStageIdx = Number(stageMatch[1]);
    const stageRow = sql
      .exec<Pick<JobRow, "drive_output_folder_id">>(
        `SELECT drive_output_folder_id FROM jobs WHERE pipeline_id = ? AND stage_index = ? LIMIT 1`,
        job.pipeline_id,
        targetStageIdx
      )
      .toArray()[0];
    return stageRow?.drive_output_folder_id ?? null;
  }

  if (ref.startsWith("$JOB:")) {
    const targetJobId = ref.slice("$JOB:".length).trim();
    if (!targetJobId) return null;
    const targetRow = sql
      .exec<Pick<JobRow, "drive_output_folder_id">>(
        `SELECT drive_output_folder_id FROM jobs WHERE id = ? LIMIT 1`,
        targetJobId
      )
      .toArray()[0];
    return targetRow?.drive_output_folder_id ?? null;
  }

  const extracted = extractDriveIdFromUrl(ref);
  return extracted ?? ref;
}

/**
 * Resolves `$PREV_OUTPUT`, `$STAGE_N`, `$JOB:<job_id>`, or extracts a Drive
 * folder/file ID from a Google Drive URL, persisting the normalized ID back
 * to `jobs.drive_input` before provisioning.
 */
export function resolveStageDriveInput(sql: SqlStorageLike, job: JobRow): string | null {
  if (!job.drive_input) return null;
  const resolvedInput = resolveSingleDriveRef(sql, job, job.drive_input);
  if (resolvedInput !== job.drive_input) {
    sql.exec(`UPDATE jobs SET drive_input = ? WHERE id = ?`, resolvedInput, job.id);
  }
  return resolvedInput;
}

/**
 * Resolves `jobs.drive_inputs_json` (array of Drive IDs, URLs, `$PREV_OUTPUT`,
 * `$STAGE_N`, or `$JOB:<job_id>`), deduplicates in order, and persists the
 * resolved array back to `jobs.drive_inputs_json` before provisioning.
 */
export function resolveStageDriveInputs(
  sql: SqlStorageLike,
  job: JobRow,
  excludeRef?: string | null
): string[] {
  if (!job.drive_inputs_json) return [];
  let rawList: unknown;
  try {
    rawList = JSON.parse(job.drive_inputs_json);
  } catch {
    return [];
  }
  if (!Array.isArray(rawList)) return [];

  const resolved: string[] = [];
  const seen = new Set<string>();
  if (excludeRef && excludeRef.trim()) {
    const normEx = extractDriveIdFromUrl(excludeRef.trim()) ?? excludeRef.trim();
    if (normEx) seen.add(normEx);
  }
  for (const item of rawList) {
    if (typeof item !== "string" || !item.trim()) continue;
    const val = resolveSingleDriveRef(sql, job, item);
    if (val && !seen.has(val)) {
      seen.add(val);
      resolved.push(val);
    }
  }
  const serialized = JSON.stringify(resolved);
  if (serialized !== job.drive_inputs_json) {
    sql.exec(`UPDATE jobs SET drive_inputs_json = ? WHERE id = ?`, serialized, job.id);
  }
  return resolved;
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
 * Marks downstream `queued`/`awaiting_auth` stages in the same pipeline AND any
 * cross-pipeline dependent jobs (`depends_on_job_id`) as `blocked_by_failure`
 * when an upstream job fails or is cancelled.
 */
export function cascadeBlockedByFailure(
  sql: SqlStorageLike,
  pipelineId: string | null,
  stageIndex: number,
  failedJobId?: string
): number {
  let totalBlocked = 0;
  const frontier: string[] = [];
  const visited = new Set<string>();

  if (failedJobId) {
    frontier.push(failedJobId);
    visited.add(failedJobId);
  }

  if (pipelineId) {
    const samePipeTargets = sql
      .exec<{ id: string }>(
        `SELECT id FROM jobs
         WHERE pipeline_id = ?
           AND stage_index > ?
           AND status IN ('queued', 'awaiting_auth')`,
        pipelineId,
        stageIndex
      )
      .toArray();
    if (samePipeTargets.length > 0) {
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
      totalBlocked += res.rowsWritten;
      for (const row of samePipeTargets) {
        if (!visited.has(row.id)) {
          visited.add(row.id);
          frontier.push(row.id);
        }
      }
    }
  }

  while (frontier.length > 0) {
    const parentId = frontier.shift()!;
    const children = sql
      .exec<{ id: string }>(
        `SELECT id FROM jobs
         WHERE depends_on_job_id = ?
           AND status IN ('queued', 'awaiting_auth')`,
        parentId
      )
      .toArray();
    if (children.length === 0) continue;

    const res = sql.exec(
      `UPDATE jobs
       SET status = 'blocked_by_failure',
           progress_msg = 'Tertahan karena tahap sebelumnya gagal/dibatalkan',
           tg_notify_pending = CASE WHEN telegram_message_id IS NOT NULL THEN 1 ELSE tg_notify_pending END
       WHERE depends_on_job_id = ?
         AND status IN ('queued', 'awaiting_auth')`,
      parentId
    );
    totalBlocked += res.rowsWritten;

    for (const child of children) {
      if (!visited.has(child.id)) {
        visited.add(child.id);
        frontier.push(child.id);
      }
    }
  }

  return totalBlocked;
}

/**
 * Re-queues downstream `blocked_by_failure` stages (both in-pipeline and
 * cross-pipeline dependents) when an upstream job is resumed so the relay
 * continues automatically upon parent completion.
 */
export function unblockDownstreamStages(
  sql: SqlStorageLike,
  pipelineId: string | null,
  stageIndex: number,
  resumedJobId?: string
): number {
  let totalUnblocked = 0;
  const frontier: string[] = [];
  const visited = new Set<string>();

  if (resumedJobId) {
    frontier.push(resumedJobId);
    visited.add(resumedJobId);
  }

  if (pipelineId) {
    const samePipeTargets = sql
      .exec<{ id: string }>(
        `SELECT id FROM jobs
         WHERE pipeline_id = ?
           AND stage_index > ?
           AND status = 'blocked_by_failure'`,
        pipelineId,
        stageIndex
      )
      .toArray();
    if (samePipeTargets.length > 0) {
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
      totalUnblocked += res.rowsWritten;
      for (const row of samePipeTargets) {
        if (!visited.has(row.id)) {
          visited.add(row.id);
          frontier.push(row.id);
        }
      }
    }
  }

  while (frontier.length > 0) {
    const parentId = frontier.shift()!;
    const children = sql
      .exec<{ id: string }>(
        `SELECT id FROM jobs
         WHERE depends_on_job_id = ?
           AND status = 'blocked_by_failure'`,
        parentId
      )
      .toArray();
    if (children.length === 0) continue;

    const res = sql.exec(
      `UPDATE jobs
       SET status = 'queued',
           progress_msg = 'Menunggu tahap sebelumnya selesai',
           tg_notify_pending = CASE WHEN telegram_message_id IS NOT NULL THEN 1 ELSE tg_notify_pending END
       WHERE depends_on_job_id = ?
         AND status = 'blocked_by_failure'`,
      parentId
    );
    totalUnblocked += res.rowsWritten;

    for (const child of children) {
      if (!visited.has(child.id)) {
        visited.add(child.id);
        frontier.push(child.id);
      }
    }
  }

  return totalUnblocked;
}
