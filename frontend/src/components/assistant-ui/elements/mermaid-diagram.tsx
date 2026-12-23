"use client";

import { type FC, useEffect, useId, useState } from "react";
import type { SyntaxHighlighterProps } from "@assistant-ui/react-markdown";

import { CodeBlock } from "@/components/ui/code-block";
import { useTheme } from "@/theme/theme-context";

type RenderState =
  | { status: "loading" }
  | { status: "done"; svg: string }
  | { status: "error" };

/**
 * Renders a fenced ```mermaid block as a diagram. mermaid is loaded on first use so it stays out
 * of the main bundle. While the block is still streaming (or if it is invalid) the source is shown
 * as plain code.
 */
export const MermaidDiagram: FC<Pick<SyntaxHighlighterProps, "code">> = ({
  code,
}) => {
  const { theme } = useTheme();
  const id = `mermaid-${useId().replace(/:/g, "")}`;
  const [state, setState] = useState<RenderState>({ status: "loading" });

  useEffect(() => {
    let cancelled = false;
    // A streaming block is re-rendered on every token, so wait briefly for it to settle.
    const timer = setTimeout(async () => {
      try {
        const { default: mermaid } = await import("mermaid");
        mermaid.initialize({
          startOnLoad: false,
          securityLevel: "strict",
          theme: theme === "dark" ? "dark" : "default",
        });
        await mermaid.parse(code);
        const { svg } = await mermaid.render(id, code);
        if (!cancelled) setState({ status: "done", svg });
      } catch {
        document.getElementById(`d${id}`)?.remove();
        if (!cancelled) setState({ status: "error" });
      }
    }, 150);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [code, theme, id]);

  if (state.status !== "done") {
    return <CodeBlock code={code} className="my-3" />;
  }

  return (
    <div
      className="aui-md-mermaid border-border/50 bg-muted/30 my-3 flex justify-center overflow-x-auto rounded-xl border p-3 [&>svg]:h-auto [&>svg]:max-w-full"
      // The svg comes from mermaid with securityLevel "strict", which sanitizes the diagram text.
      dangerouslySetInnerHTML={{ __html: state.svg }}
    />
  );
};
