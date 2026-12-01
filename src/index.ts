import type { Env } from "./types";
import { handleWorkerFetch } from "./router";

export { JobOrchestratorDO } from "./do/durable_object";

export default {
  fetch(request: Request, env: Env): Promise<Response> {
    return handleWorkerFetch(request, env);
  },
};
