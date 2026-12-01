import type { AgUiInterrupt } from "@/lib/api";

export type InterruptResponse = { interruptId: string; status: "resolved" | "cancelled"; payload?: unknown };

/** Props of a renderer for one interrupt `reason` (see `INTERRUPT_RENDERERS` in `@/plugins`). */
export type InterruptRendererProps = {
  /** The pending interrupts with this renderer's reason. */
  interrupts: AgUiInterrupt[];
  /** Answer some or all of them; the run resumes on the server once every interrupt is answered. */
  respond: (responses: InterruptResponse[]) => Promise<void>;
  disabled: boolean;
};
