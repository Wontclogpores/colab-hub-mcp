import { withSentry } from "@sentry/cloudflare";
import type { Env } from "./types";
import { handleWorkerFetch } from "./router";
import { buildCloudflareSentryOptions } from "./utils/sentry";

export { JobOrchestratorDO } from "./do/durable_object";

export default withSentry(buildCloudflareSentryOptions, {
  fetch(request: Request, env: Env): Promise<Response> {
    return handleWorkerFetch(request, env);
  },
});
