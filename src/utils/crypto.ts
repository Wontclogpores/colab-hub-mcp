const BASE62_ALPHABET =
  "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

const TEXT_ENCODER = new TextEncoder();
const HMAC_KEY_CACHE = new Map<string, Promise<CryptoKey>>();
const HMAC_KEY_CACHE_MAX = 8;

function toHex(bytes: Uint8Array): string {
  let out = "";
  for (let i = 0; i < bytes.length; i++) {
    out += bytes[i]!.toString(16).padStart(2, "0");
  }
  return out;
}

function timingSafeEqualBytes(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false;
  const subtleWithTse = crypto.subtle as SubtleCrypto & {
    timingSafeEqual?: (a: ArrayBufferView, b: ArrayBufferView) => boolean;
  };
  if (typeof subtleWithTse.timingSafeEqual === "function") {
    return subtleWithTse.timingSafeEqual(a, b);
  }
  let diff = 0;
  for (let i = 0; i < a.length; i++) {
    diff |= a[i]! ^ b[i]!;
  }
  return diff === 0;
}

export async function sha256Bytes(input: string): Promise<Uint8Array> {
  const data = TEXT_ENCODER.encode(input);
  const digest = await crypto.subtle.digest("SHA-256", data);
  return new Uint8Array(digest);
}

export async function sha256Hex(input: string): Promise<string> {
  return toHex(await sha256Bytes(input));
}

/**
 * Constant-time comparison for fixed-length ASCII/hex digests (e.g. SHA-256 or HMAC hex).
 * Avoids double-hashing when inputs are already cryptographic digests.
 */
export function timingSafeEqualFixed(a: string, b: string): boolean {
  if (a.length !== b.length) return false;
  return timingSafeEqualBytes(TEXT_ENCODER.encode(a), TEXT_ENCODER.encode(b));
}

export async function timingSafeEqualStr(a: string, b: string): Promise<boolean> {
  const [da, db] = await Promise.all([sha256Bytes(a), sha256Bytes(b)]);
  return timingSafeEqualBytes(da, db) && a.length === b.length;
}

export function randomHex(byteLength: number): string {
  const buf = new Uint8Array(byteLength);
  crypto.getRandomValues(buf);
  return toHex(buf);
}

export function randomBase62(length: number): string {
  const out: string[] = [];
  const limit = 248; // largest multiple of 62 <= 256 (avoids modulo bias)
  while (out.length < length) {
    const buf = new Uint8Array(Math.max(16, length * 2));
    crypto.getRandomValues(buf);
    for (let i = 0; i < buf.length && out.length < length; i++) {
      const byte = buf[i]!;
      if (byte < limit) {
        out.push(BASE62_ALPHABET[byte % 62]!);
      }
    }
  }
  return out.join("");
}

function getCachedHmacKey(secret: string): Promise<CryptoKey> {
  let cached = HMAC_KEY_CACHE.get(secret);
  if (!cached) {
    if (HMAC_KEY_CACHE.size >= HMAC_KEY_CACHE_MAX) {
      HMAC_KEY_CACHE.clear();
    }
    cached = crypto.subtle.importKey(
      "raw",
      TEXT_ENCODER.encode(secret),
      { name: "HMAC", hash: "SHA-256" },
      false,
      ["sign"]
    );
    HMAC_KEY_CACHE.set(secret, cached);
  }
  return cached;
}

async function hmacSha256Hex(secret: string, message: string): Promise<string> {
  const key = await getCachedHmacKey(secret);
  const sig = await crypto.subtle.sign("HMAC", key, TEXT_ENCODER.encode(message));
  return toHex(new Uint8Array(sig));
}

export async function signReauthUrl(
  baseUrl: string,
  adminSecret: string,
  ttlSec = 3600,
  nowMs = Date.now()
): Promise<string> {
  const exp = String(Math.floor(nowMs / 1000) + ttlSec);
  const sig = await hmacSha256Hex(adminSecret, `reauth:${exp}`);
  const normalizedBase = baseUrl.replace(/\/+$/, "");
  return `${normalizedBase}/auth/google?exp=${encodeURIComponent(exp)}&sig=${encodeURIComponent(sig)}`;
}

export async function verifyReauthSignature(
  exp: string | null,
  sig: string | null,
  adminSecret: string,
  nowMs = Date.now()
): Promise<boolean> {
  if (!exp || !sig || !/^\d+$/.test(exp)) return false;
  const expSec = Number(exp);
  if (!Number.isFinite(expSec) || Math.floor(nowMs / 1000) > expSec) {
    return false;
  }
  const expected = await hmacSha256Hex(adminSecret, `reauth:${exp}`);
  return timingSafeEqualFixed(sig, expected);
}
