# Security Policy & Threat Model

## Scope & Trust Boundary

**Colab-Hub** is designed as a **single-owner personal control plane** deployed on the owner's Cloudflare Workers account (`JobOrchestratorDO` singleton `"owner"`), connecting the owner's MCP client (Gemini Chat), Google Colab Pro account, Google Drive, and Telegram bot. It is **not** a multi-tenant SaaS service.

## Key Security Controls Implemented in Code

| Threat Surface | Implemented Control | Primary Location |
| :--- | :--- | :--- |
| **Unauthorized MCP / Admin access** | Constant-time comparison via SHA-256 digest (`timingSafeEqualStr`) for `/mcp/:secret`, `Authorization: Bearer` on `/mcp`, and `Authorization: Bearer <ADMIN_SECRET>` on `/admin/*`; fixed-length SHA-256/HMAC digests use direct constant-time byte comparison (`timingSafeEqualFixed`) without double-hashing. Admin secrets are never accepted in URL query strings. | `src/utils/crypto.ts`, `src/router.ts`, `src/mcp/handler.ts` |
| **OAuth Login CSRF & Account Takeover** | Re-auth initiation links are HMAC-SHA256 signed with 60-minute expiry. `/auth/google` sets an HttpOnly, `Secure`, `SameSite=Lax`, `Path=/` `__Host-oauth_state` cookie (RFC 6265bis) paired with a one-time 10-minute SQLite state token consumed atomically on `/auth/google/callback`. Callback error strings are HTML-escaped to prevent reflected XSS. | `src/auth/google.ts`, `src/utils/crypto.ts` |
| **Telegram Webhook Spoofing / Replay** | `X-Telegram-Bot-Api-Secret-Token` is validated in constant time at the stateless edge router (`src/router.ts`) before waking the Durable Object (and re-verified inside `webhook.ts`), and `chat_id` is hard-locked to `TELEGRAM_CHAT_ID`. Confirmation buttons (`Quick Run`, `STOP ALL GPUs`) use opaque 10-char tokens consumed atomically inside `transactionSync()` to prevent double-tap duplicate GPU submissions. | `src/router.ts`, `src/telegram/webhook.ts`, `src/do/state.ts` |
| **Secret Exposure Inside Ephemeral Colab VMs** | Per-job `job_secret` is generated in memory at provision time and stored only as a SHA-256 hash in SQLite; `colab_runner.py` immediately `unlink()`s `/tmp/job_config.json` after reading it. `GITHUB_TOKEN` (for private forks) is deleted (`del _gh_tok`) before spawning the runner. `recipes/custom_script.py` strips Worker/runner environment secrets before executing user code. | `src/colab/bootstrap.ts`, `runner/colab_runner.py`, `recipes/custom_script.py` |
| **Opportunistic `HF_TOKEN` Allowlist & Webhook Log Redaction** | Token broker separates strict `requires_hf_token` (fail-fast validation when gated models like `diarize=true` require `HF_TOKEN`) from opportunistic `HF_TOKEN` injection restricted strictly to a first-party Hugging Face recipe allowlist (`audio_lecture_pipeline`, `video_multimodal_intel`, `ocr_pdf_to_drive`, `lab_morphology_semantics`, `lab_acoustic_phonetics`, `lab_arudh_stylometry`, `finetune_model`, `bootstrap_hub`). `custom_script` is **strictly excluded** from opportunistic injection and only receives `HF_TOKEN` on explicit `needs_hf_token: true`. `colab_runner.py::redact_secrets` and `orchestrator.ts::redactSensitiveTokens` scrub `hf_token`, `job_secret`, OAuth access tokens, and `Bearer` headers before webhook or live-tail emission so secrets never leak to SQLite logs or Telegram. | `src/do/orchestrator.ts`, `runner/colab_runner.py` |
| **Mid-Job OAuth Expiry vs. Revocation** | Token broker (`POST /api/jobs/:id/tokens`) returns `401 Unauthorized` only when a job's secret is revoked (triggering immediate runner process-group termination), and `503 google_reauth_required` when Google OAuth expires mid-run (pausing cleanly up to 15 minutes while awaiting owner re-auth). | `src/do/orchestrator.ts`, `runner/drive_io.py` |
| **Memory / Payload / Cost DoS Guards** | Hard limits enforced at ingress and runner layers: `custom_code <= 64 KB`, `params_json <= 80 KB`, `stages <= 5`, `max_runtime_minutes` clamped `5..360`, `SUMMARY_FOR_GEMINI.md <= 64 KB` (Drive HTTP `Range`), `preview_chart.png <= 1.5 MB` (streaming cap), and `confirm_high_cost` gate for `g4`, `a100`, `a100_highmem`, or `>120 min`. | `src/do/orchestrator.ts`, `src/drive/client.ts`, `runner/colab_runner.py` |
| **Third-Party Rate Limits & Anti-Bot Policy** | `shamela_bulk_export` strictly enforces polite access (`concurrency=1`, `1.0–1.5s` jittered delay, 300-page default cap) and fails fast within 3 seconds on `401`/`403`/Cloudflare challenges. This project **never** bypasses CAPTCHAs, Turnstile, or anti-bot protections. | `recipes/shamela_bulk_export.py` |

## Reporting a Vulnerability

If you discover a security vulnerability in this repository:

1. **Do not** open a public GitHub Issue containing exploit details or credentials.
2. Report it privately via **GitHub Security Advisories** ("Report a vulnerability" under the repository's **Security** tab).
3. Include a minimal reproduction, affected file/line, and impact assessment.

## Secret Hygiene Reminder for Forkers

- Never commit `.dev.vars`, OAuth client secrets, Telegram tokens, or Drive IDs.
- Provision all runtime secrets exclusively via `npx wrangler secret put` (or `wrangler secret bulk`).
