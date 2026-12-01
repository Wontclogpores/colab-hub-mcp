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
    private readonly fetchImpl: typeof fetch = fetch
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
    if (listRes.ok) {
      const listJson = await safeJson<{ files?: Array<{ id: string }> }>(listRes);
      if (listJson?.files?.[0]?.id) {
        return listJson.files[0].id;
      }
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
    return Boolean(meta?.id) && meta?.trashed !== true;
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
    folderLeafName: string,
    nowMs = Date.now()
  ): Promise<{ id: string; url: string }> {
    const outputsParentId = await this.resolveAreaFolderId(accessToken, "outputs", nowMs);
    const id = await this.findOrCreateFolder(accessToken, folderLeafName, outputsParentId);
    return {
      id,
      url: `https://drive.google.com/drive/folders/${id}`,
    };
  }

  async listDriveFiles(
    accessToken: string,
    opts: {
      area?: string;
      query?: string;
      limit?: number;
      timeoutMs?: number;
      nowMs?: number;
    } = {}
  ): Promise<{ folder_id: string; files: DriveFileItem[] }> {
    const folderId = await this.resolveAreaFolderId(
      accessToken,
      opts.area ?? "inbox",
      opts.nowMs ?? Date.now()
    );
    const limit = Math.max(1, Math.min(50, opts.limit ?? 20));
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
      `${DRIVE_API}/files/${encodeURIComponent(fileId)}?fields=id,name,size,mimeType,trashed`,
      { headers: this.authHeaders(accessToken) }
    );
    if (res.status === 404) return null;
    if (!res.ok) throw new Error(`Drive meta HTTP ${res.status}`);
    return safeJson<DriveFileItem>(res);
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

    const bytes = new Uint8Array(await res.arrayBuffer());
    if (bytes.byteLength > maxBytes) {
      return {
        ok: false,
        reason: "too_large",
        message: `Body (${bytes.byteLength} B) melebihi batas ${maxBytes} B.`,
      };
    }
    return {
      ok: true,
      bytes,
      name: meta.name || "preview_chart.png",
      mimeType: meta.mimeType || "image/png",
    };
  }
}
