import type { FrontendPlugin } from "@/plugins";
import { A2AInputRenderer } from "./input-required";

/** The browser half of plugins/a2a/: the renderer for a remote agent's free-text question. */
export const a2aPlugin: FrontendPlugin = {
  name: "a2a",
  interruptRenderers: { a2a_input_required: A2AInputRenderer },
};
