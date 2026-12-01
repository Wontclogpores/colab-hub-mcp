const BASE62_ALPHABET =
  "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

function toHex(bytes: Uint8Array): string {
  let out = "";
  for (let i = 0; i < bytes.length; i++) {
    out += bytes[i]!.toString(16).padStart(2, "0");
  }
  return out;
}

export async function sha256Bytes(input: string): Promise<Uint8Array> {
  const data = new TextEncoder().encode(input);
  const digest = await crypto.subtle.digest("SHA-256", data);
  return new Uint8Array(digest);
}

export async function sha256Hex(input: string): Promise<string> {
  return toHex(await sha256Bytes(input));
}

export async function timingSafeEqualStr(a: string, b: string): Promise<boolean> {
  const [da, db] = await Promise.all([sha256Bytes(a), sha256Bytes(b)]);
  const subtleWithTse = crypto.subtle as SubtleCrypto & {
    timingSafeEqual?: (a: ArrayBufferView, b: ArrayBufferView) => boolean;
  };
  let equal = true;
  if (typeof subtleWithTse.timingSafeEqual === "function") {
    equal = subtleWithTse.timingSafeEqual(da, db);
  } else {
    let diff = 0;
    for (let i = 0; i < da.length; i++) {
      diff |= da[i]! ^ db[i]!;
    }
    equal = diff === 0;
  }
  return equal && a.length === b.length;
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

async function hmacSha256Hex(secret: string, message: string): Promise<string> {
  const enc = new TextEncoder();
  const key = await crypto.subtle.importKey(
    "raw",
    enc.encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"]
  );
  const sig = await crypto.subtle.sign("HMAC", key, enc.encode(message));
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
  return timingSafeEqualStr(sig, expected);
}
