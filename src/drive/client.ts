import type { DriveFolderRow, SqlStorageLike } from "../types";

const DRIVE_API = "https://www.googleapis.com/drive/v3";
const FOLDER_MIME = "application/vnd.google-apps.folder";
export const HUB_ROOT_NAME = "Colab-Hub";
export const HUB_SUBFOLDERS = [
  "inbox",
  "outputs",
  "cache",
  "corpora",
  "models",
  "custom_modules",
] as const;

export type HubFolderKey = "root" | (typeof HUB_SUBFOLDERS)[number];

export interface HubFolderIds {
  root: string;
  inbox: string;
  outputs: string;
  cache: string;
  corpora: string;
  models: string;
  custom_modules: string;
}

export interface DriveFileItem {
  id: string;
  name: string;
  mimeType: string;
  size?: string;
  modifiedTime?: string;
  webViewLink?: string;
  trashed?: boolean;
  parents?: string[];
}

async function safeJson<T>(res: Response): Promise<T | null> {
  const txt = await res.text();
  if (!txt) return null;
  try {
    return JSON.parse(txt) as T;
  } catch {
    return null;
  }
}

export function extractDriveIdFromUrl(input: string): string | null {
  const trimmed = input.trim();
  if (!trimmed.startsWith("http://") && !trimmed.startsWith("https://")) {
    return null;
  }
  try {
    const u = new URL(trimmed);
    if (!u.hostname.includes("drive.google.com") && !u.hostname.includes("docs.google.com")) {
      return null;
    }
    const fileMatch = u.pathname.match(/\/(?:file|document|spreadsheets|presentation)\/d\/([A-Za-z0-9_-]+)/);
    if (fileMatch?.[1]) return fileMatch[1];
    const folderMatch = u.pathname.match(/\/folders\/([A-Za-z0-9_-]+)/);
    if (folderMatch?.[1]) return folderMatch[1];
    const idParam = u.searchParams.get("id");
    if (idParam && /^[A-Za-z0-9_-]+$/.test(idParam)) return idParam;
    return null;
  } catch {
    return null;
  }
}

export class DriveClient {
  private ensureInFlight: Promise<HubFolderIds> | null = null;

  constructor(
    private readonly sql: SqlStorageLike,
    private readonly fetchImpl: typeof fetch = (input, init) => globalThis.fetch(input, init)
  ) {}

  private authHeaders(accessToken: string, extra?: Record<string, string>): HeadersInit {
    return {
      Authorization: `Bearer ${accessToken}`,
      ...(extra ?? {}),
    };
  }

  private getCachedFolders(): Partial<HubFolderIds> {
    const rows = this.sql.exec<DriveFolderRow>(`SELECT key, folder_id, updated_at FROM drive_folders`).toArray();
    const out: Partial<HubFolderIds> = {};
    for (const r of rows) {
      out[r.key as HubFolderKey] = r.folder_id;
    }
    return out;
  }

  private saveFolder(key: HubFolderKey, folderId: string, nowMs: number): void {
    this.sql.exec(
      `INSERT OR REPLACE INTO drive_folders (key, folder_id, updated_at) VALUES (?, ?, ?)`,
      key,
      folderId,
      nowMs
    );
  }

  private evictFolder(key: HubFolderKey): void {
    this.sql.exec(`DELETE FROM drive_folders WHERE key = ?`, key);
  }

  private async findOrCreateFolder(
    accessToken: string,
    name: string,
    parentId?: string
  ): Promise<string> {
    const escaped = name.replace(/'/g, "\\'");
    const qParts = [
      `name = '${escaped}'`,
      `mimeType = '${FOLDER_MIME}'`,
      `trashed = false`,
    ];
    if (parentId) {
      qParts.push(`'${parentId}' in parents`);
    } else {
      qParts.push(`'root' in parents`);
    }
    const listUrl = `${DRIVE_API}/files?q=${encodeURIComponent(qParts.join(" and "))}&fields=files(id,name)&pageSize=1`;
    const listRes = await this.fetchImpl(listUrl, {
      headers: this.authHeaders(accessToken),
    });
    if (!listRes.ok) {
      throw new Error(`Drive list gagal sebelum membuat folder '${name}' (HTTP ${listRes.status})`);
    }
    const listJson = await safeJson<{ files?: Array<{ id: string }> }>(listRes);
    if (!listJson) {
      throw new Error(`Drive list mengembalikan respons non-JSON untuk folder '${name}'`);
    }
    if (listJson.files?.[0]?.id) {
      return listJson.files[0].id;
    }

    const createRes = await this.fetchImpl(`${DRIVE_API}/files?fields=id`, {
      method: "POST",
      headers: this.authHeaders(accessToken, { "Content-Type": "application/json" }),
      body: JSON.stringify({
        name,
        mimeType: FOLDER_MIME,
        ...(parentId ? { parents: [parentId] } : {}),
      }),
    });
    const created = await safeJson<{ id?: string }>(createRes);
    if (!createRes.ok || !created?.id) {
      throw new Error(`Gagal membuat folder Drive '${name}' (HTTP ${createRes.status})`);
    }
    return created.id;
  }

  private async isFolderAlive(accessToken: string, folderId: string): Promise<boolean> {
    const res = await this.fetchImpl(
      `${DRIVE_API}/files/${encodeURIComponent(folderId)}?fields=id,trashed`,
      { headers: this.authHeaders(accessToken) }
    );
    if (res.status === 404) return false;
    if (!res.ok) return true; // avoid evicting on transient 5xx
    const meta = await safeJson<{ id?: string; trashed?: boolean }>(res);
    if (!meta) return true; // avoid evicting on non-JSON proxy glitch
    return Boolean(meta.id) && meta.trashed !== true;
  }

  async ensureDriveFolders(accessToken: string, nowMs = Date.now()): Promise<HubFolderIds> {
    const cached = this.getCachedFolders();
    if (
      cached.root &&
      cached.inbox &&
      cached.outputs &&
      cached.cache &&
      cached.corpora &&
      cached.models &&
      cached.custom_modules
    ) {
      return cached as HubFolderIds;
    }

    if (!this.ensureInFlight) {
      this.ensureInFlight = (async () => {
        try {
          const cur = this.getCachedFolders();
          const rootId = cur.root ?? (await this.findOrCreateFolder(accessToken, HUB_ROOT_NAME));
          this.saveFolder("root", rootId, nowMs);

          const result: Record<string, string> = { root: rootId };
          for (const sub of HUB_SUBFOLDERS) {
            const subId = cur[sub] ?? (await this.findOrCreateFolder(accessToken, sub, rootId));
            this.saveFolder(sub, subId, nowMs);
            result[sub] = subId;
          }
          return result as unknown as HubFolderIds;
        } finally {
          this.ensureInFlight = null;
        }
      })();
    }
    return this.ensureInFlight;
  }

  async resolveAreaFolderId(
    accessToken: string,
    area: string,
    nowMs = Date.now()
  ): Promise<string> {
    const knownAreas: HubFolderKey[] = [
      "root",
      "inbox",
      "outputs",
      "cache",
      "corpora",
      "models",
      "custom_modules",
    ];
    if (!knownAreas.includes(area as HubFolderKey)) {
      return extractDriveIdFromUrl(area) ?? area;
    }

    const key = area as HubFolderKey;
    const folders = await this.ensureDriveFolders(accessToken, nowMs);
    const candidateId = folders[key];
    const alive = await this.isFolderAlive(accessToken, candidateId);
    if (alive) return candidateId;

    // Self-heal: evict dead/trashed folder (and root if root itself died) and re-ensure
    this.evictFolder(key);
    if (key === "root") {
      for (const sub of HUB_SUBFOLDERS) this.evictFolder(sub);
    }
    const rebuilt = await this.ensureDriveFolders(accessToken, nowMs);
    return rebuilt[key];
  }

  async createJobOutputFolder(
    accessToken: string,
    relativePathUnderOutputs: string,
    nowMs = Date.now()
  ): Promise<{ id: string; url: string }> {
    let parentId = await this.resolveAreaFolderId(accessToken, "outputs", nowMs);
    const segments = relativePathUnderOutputs
      .replace(/^Colab-Hub\/outputs\//, "")
      .split("/")
      .map((s) => s.trim())
      .filter(Boolean);
    const parts = segments.length > 0 ? segments : ["job_output"];
    for (const seg of parts) {
      parentId = await this.findOrCreateFolder(accessToken, seg, parentId);
    }
    return {
      id: parentId,
      url: `https://drive.google.com/drive/folders/${parentId}`,
    };
  }

  private async findSubfolderId(
    accessToken: string,
    parentId: string,
    subpath: string
  ): Promise<string | null> {
    let cur = parentId;
    const segments = subpath
      .split("/")
      .map((s) => s.trim())
      .filter(Boolean);
    for (const seg of segments) {
      const escaped = seg.replace(/'/g, "\\'");
      const q = `'${cur}' in parents and name = '${escaped}' and mimeType = '${FOLDER_MIME}' and trashed = false`;
      const res = await this.fetchImpl(
        `${DRIVE_API}/files?q=${encodeURIComponent(q)}&fields=files(id)&pageSize=1`,
        { headers: this.authHeaders(accessToken) }
      );
      if (!res.ok) throw new Error(`Drive subpath lookup HTTP ${res.status}`);
      const json = await safeJson<{ files?: Array<{ id: string }> }>(res);
      const next = json?.files?.[0]?.id;
      if (!next) return null;
      cur = next;
    }
    return cur;
  }

  async listDriveFiles(
    accessToken: string,
    opts: {
      area?: string;
      folderId?: string;
      subpath?: string;
      query?: string;
      limit?: number;
      timeoutMs?: number;
      nowMs?: number;
    } = {}
  ): Promise<{ folder_id: string; files: DriveFileItem[] }> {
    let folderId = opts.folderId?.trim()
      ? opts.folderId.trim()
      : await this.resolveAreaFolderId(
          accessToken,
          opts.area ?? "inbox",
          opts.nowMs ?? Date.now()
        );
    if (opts.subpath?.trim()) {
      const subId = await this.findSubfolderId(accessToken, folderId, opts.subpath.trim());
      if (!subId) {
        return { folder_id: folderId, files: [] };
      }
      folderId = subId;
    }
    const rawLimit = typeof opts.limit === "number" && Number.isFinite(opts.limit) ? opts.limit : 20;
    const limit = Math.max(1, Math.min(50, Math.floor(rawLimit)));
    const qParts = [`'${folderId}' in parents`, `trashed = false`];
    if (opts.query?.trim()) {
      const escaped = opts.query.trim().replace(/'/g, "\\'");
      qParts.push(`name contains '${escaped}'`);
    }

    const url =
      `${DRIVE_API}/files?q=${encodeURIComponent(qParts.join(" and "))}` +
      `&orderBy=modifiedTime%20desc&pageSize=${limit}` +
      `&fields=files(id,name,mimeType,size,modifiedTime,webViewLink)`;

    const controller = opts.timeoutMs ? new AbortController() : undefined;
    const timer = controller ? setTimeout(() => controller.abort(), opts.timeoutMs) : undefined;
    try {
      const res = await this.fetchImpl(url, {
        headers: this.authHeaders(accessToken),
        signal: controller?.signal,
      });
      if (!res.ok) {
        throw new Error(`Drive list HTTP ${res.status}`);
      }
      const data = await safeJson<{ files?: DriveFileItem[] }>(res);
      return { folder_id: folderId, files: data?.files ?? [] };
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  async findFileInFolder(
    accessToken: string,
    folderId: string,
    filename: string,
    timeoutMs?: number
  ): Promise<DriveFileItem | null> {
    const escaped = filename.replace(/'/g, "\\'");
    const q = `'${folderId}' in parents and name = '${escaped}' and trashed = false`;
    const url =
      `${DRIVE_API}/files?q=${encodeURIComponent(q)}` +
      `&pageSize=1&fields=files(id,name,mimeType,size,modifiedTime,webViewLink)`;
    const controller = timeoutMs ? new AbortController() : undefined;
    const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : undefined;
    try {
      const res = await this.fetchImpl(url, {
        headers: this.authHeaders(accessToken),
        signal: controller?.signal,
      });
      if (!res.ok) {
        throw new Error(`Drive lookup HTTP ${res.status}`);
      }
      const data = await safeJson<{ files?: DriveFileItem[] }>(res);
      return data?.files?.[0] ?? null;
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  async readDriveFileSlice(
    accessToken: string,
    fileId: string,
    opts: { offsetBytes?: number; maxBytes?: number; timeoutMs?: number } = {}
  ): Promise<{ bytes: Uint8Array; totalBytes: number | null }> {
    const offset = Math.max(0, Math.floor(opts.offsetBytes ?? 0));
    const maxBytes = Math.max(1, Math.min(262_145, Math.floor(opts.maxBytes ?? 32_768)));
    const end = offset + maxBytes - 1;
    const controller = opts.timeoutMs ? new AbortController() : undefined;
    const timer = controller ? setTimeout(() => controller.abort(), opts.timeoutMs) : undefined;
    try {
      const res = await this.fetchImpl(
        `${DRIVE_API}/files/${encodeURIComponent(fileId)}?alt=media`,
        {
          headers: this.authHeaders(accessToken, {
            Range: `bytes=${offset}-${end}`,
          }),
          signal: controller?.signal,
        }
      );
      const contentRange = res.headers.get("Content-Range");
      let totalBytes: number | null = null;
      if (contentRange) {
        const m = contentRange.match(/\/(\d+)$/);
        if (m?.[1]) totalBytes = Number(m[1]);
      }
      if (res.status === 416) {
        return { bytes: new Uint8Array(0), totalBytes };
      }
      if (!res.ok && res.status !== 206) {
        throw new Error(`Drive read HTTP ${res.status}`);
      }
      const buf = new Uint8Array(await res.arrayBuffer());
      if (res.status === 200) {
        const cl = res.headers.get("Content-Length");
        totalBytes = cl && Number.isFinite(Number(cl)) ? Number(cl) : buf.byteLength;
        const sliced = buf.subarray(offset, offset + maxBytes);
        return { bytes: sliced, totalBytes };
      }
      const sliced = buf.byteLength > maxBytes ? buf.subarray(0, maxBytes) : buf;
      return { bytes: sliced, totalBytes };
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  async readDriveFileRange(
    accessToken: string,
    fileId: string,
    maxBytes = 65536,
    timeoutMs?: number
  ): Promise<string> {
    const controller = timeoutMs ? new AbortController() : undefined;
    const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : undefined;
    try {
      const res = await this.fetchImpl(
        `${DRIVE_API}/files/${encodeURIComponent(fileId)}?alt=media`,
        {
          headers: this.authHeaders(accessToken, {
            Range: `bytes=0-${Math.max(1, maxBytes) - 1}`,
          }),
          signal: controller?.signal,
        }
      );
      if (!res.ok && res.status !== 206) {
        throw new Error(`Drive read HTTP ${res.status}`);
      }
      const buf = new Uint8Array(await res.arrayBuffer());
      const sliced = buf.byteLength > maxBytes ? buf.subarray(0, maxBytes) : buf;
      return new TextDecoder("utf-8").decode(sliced);
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  async getDriveFileMeta(
    accessToken: string,
    fileId: string
  ): Promise<DriveFileItem | null> {
    const res = await this.fetchImpl(
      `${DRIVE_API}/files/${encodeURIComponent(fileId)}?fields=id,name,size,mimeType,trashed,parents,modifiedTime,webViewLink`,
      { headers: this.authHeaders(accessToken) }
    );
    if (res.status === 404) return null;
    if (!res.ok) throw new Error(`Drive meta HTTP ${res.status}`);
    return safeJson<DriveFileItem>(res);
  }

  async listAllFolderChildren(
    accessToken: string,
    folderId: string,
    opts: { pattern?: string; maxPages?: number; timeoutMs?: number } = {}
  ): Promise<DriveFileItem[]> {
    const maxPages = Math.max(1, Math.min(20, Math.floor(opts.maxPages ?? 10)));
    const q = `'${folderId}' in parents and trashed = false`;
    const allFiles: DriveFileItem[] = [];
    let pageToken: string | undefined;

    for (let page = 0; page < maxPages; page++) {
      const url =
        `${DRIVE_API}/files?q=${encodeURIComponent(q)}` +
        `&orderBy=modifiedTime%20desc&pageSize=100` +
        `&fields=nextPageToken,files(id,name,mimeType,size,modifiedTime,webViewLink,parents)` +
        (pageToken ? `&pageToken=${encodeURIComponent(pageToken)}` : "");

      const controller = opts.timeoutMs ? new AbortController() : undefined;
      const timer = controller ? setTimeout(() => controller.abort(), opts.timeoutMs) : undefined;
      try {
        const res = await this.fetchImpl(url, {
          headers: this.authHeaders(accessToken),
          signal: controller?.signal,
        });
        if (!res.ok) {
          throw new Error(`Drive list HTTP ${res.status}`);
        }
        const data = await safeJson<{ files?: DriveFileItem[]; nextPageToken?: string }>(res);
        if (data?.files?.length) {
          allFiles.push(...data.files);
        }
        pageToken = data?.nextPageToken;
        if (!pageToken) break;
      } finally {
        if (timer) clearTimeout(timer);
      }
    }

    const pattern = opts.pattern?.trim().toLowerCase();
    if (!pattern) return allFiles;
    return allFiles.filter((f) => f.name.toLowerCase().includes(pattern));
  }

  async listFolderRecursive(
    accessToken: string,
    rootFolderId: string,
    opts: {
      maxDepth?: number;
      maxFolders?: number;
      includeRootFolders?: boolean;
      timeoutMs?: number;
    } = {}
  ): Promise<Array<DriveFileItem & { relativePath: string }>> {
    const maxDepth = Math.max(0, Math.min(8, Math.floor(opts.maxDepth ?? 4)));
    const maxFolders = Math.max(1, Math.min(200, Math.floor(opts.maxFolders ?? 50)));
    const includeRootFolders = opts.includeRootFolders !== false;
    const visited = new Set<string>();
    const queue: Array<{ id: string; prefix: string; depth: number }> = [
      { id: rootFolderId, prefix: "", depth: 0 },
    ];
    const results: Array<DriveFileItem & { relativePath: string }> = [];

    while (queue.length > 0) {
      const cur = queue.shift()!;
      if (visited.has(cur.id)) continue;
      visited.add(cur.id);

      const children = await this.listAllFolderChildren(accessToken, cur.id, {
        timeoutMs: opts.timeoutMs,
      });
      for (const f of children) {
        const rel = cur.prefix ? `${cur.prefix}/${f.name}` : f.name;
        if (f.mimeType === FOLDER_MIME) {
          if (cur.depth === 0 && includeRootFolders) {
            results.push({ ...f, relativePath: rel });
          }
          if (cur.depth < maxDepth && visited.size + queue.length < maxFolders) {
            queue.push({ id: f.id, prefix: rel, depth: cur.depth + 1 });
          }
        } else {
          results.push({ ...f, relativePath: rel });
        }
      }
    }
    return results;
  }

  async trashDriveFile(
    accessToken: string,
    fileId: string
  ): Promise<{ id: string; trashed: boolean }> {
    const res = await this.fetchImpl(
      `${DRIVE_API}/files/${encodeURIComponent(fileId)}?fields=id,trashed`,
      {
        method: "PATCH",
        headers: this.authHeaders(accessToken, { "Content-Type": "application/json" }),
        body: JSON.stringify({ trashed: true }),
      }
    );
    if (!res.ok) {
      throw new Error(`Drive trash HTTP ${res.status}`);
    }
    const data = await safeJson<{ id?: string; trashed?: boolean }>(res);
    return {
      id: data?.id ?? fileId,
      trashed: data?.trashed ?? true,
    };
  }

  async fetchDriveFileBytes(
    accessToken: string,
    fileId: string,
    maxBytes = 1_500_000
  ): Promise<
    | { ok: true; bytes: Uint8Array; name: string; mimeType: string }
    | { ok: false; reason: "not_found" | "too_large" | "error"; message: string }
  > {
    let meta: DriveFileItem | null;
    try {
      meta = await this.getDriveFileMeta(accessToken, fileId);
    } catch (err) {
      return { ok: false, reason: "error", message: String(err) };
    }
    if (!meta || meta.trashed) {
      return { ok: false, reason: "not_found", message: "File tidak ditemukan di Drive." };
    }
    const declaredSize = meta.size ? Number(meta.size) : 0;
    if (declaredSize > maxBytes) {
      return {
        ok: false,
        reason: "too_large",
        message: `Ukuran file (${declaredSize} B) melebihi batas ${maxBytes} B.`,
      };
    }

    const res = await this.fetchImpl(
      `${DRIVE_API}/files/${encodeURIComponent(fileId)}?alt=media`,
      { headers: this.authHeaders(accessToken) }
    );
    if (res.status === 404) {
      return { ok: false, reason: "not_found", message: "File media 404." };
    }
    if (!res.ok) {
      return { ok: false, reason: "error", message: `Drive download HTTP ${res.status}` };
    }
    const contentLen = Number(res.headers.get("Content-Length") ?? "0");
    if (contentLen > maxBytes) {
      return {
        ok: false,
        reason: "too_large",
        message: `Content-Length (${contentLen} B) melebihi batas ${maxBytes} B.`,
      };
    }

    // Stream body incrementally to prevent Worker 128 MB RAM OOM if Drive omits size/Content-Length
    let bytes: Uint8Array;
    if (res.body) {
      const reader = res.body.getReader();
      const chunks: Uint8Array[] = [];
      let total = 0;
      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (value) {
            total += value.byteLength;
            if (total > maxBytes) {
              await reader.cancel();
              return {
                ok: false,
                reason: "too_large",
                message: `Stream melebihi batas ${maxBytes} B.`,
              };
            }
            chunks.push(value);
          }
        }
      } finally {
        reader.releaseLock();
      }
      bytes = new Uint8Array(total);
      let offset = 0;
      for (const c of chunks) {
        bytes.set(c, offset);
        offset += c.byteLength;
      }
    } else {
      bytes = new Uint8Array(await res.arrayBuffer());
      if (bytes.byteLength > maxBytes) {
        return {
          ok: false,
          reason: "too_large",
          message: `Body (${bytes.byteLength} B) melebihi batas ${maxBytes} B.`,
        };
      }
    }
    return {
      ok: true,
      bytes,
      name: meta.name || "preview_chart.png",
      mimeType: meta.mimeType || "image/png",
    };
  }
}
