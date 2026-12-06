import type { Env } from "./types";
import { handleWorkerFetch } from "./router";
import { captureExceptionViaEnvelope } from "./utils/sentry";

export { JobOrchestratorDO } from "./do/durable_object";

export default {
  async fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    try {
      return await handleWorkerFetch(request, env);
    } catch (err) {
      ctx.waitUntil(
        captureExceptionViaEnvelope(env, err, {
          request,
          tags: { entrypoint: "stateless" },
        })
      );
      throw err;
    }
  },
};
