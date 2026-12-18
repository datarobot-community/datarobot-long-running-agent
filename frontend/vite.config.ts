import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const backend = process.env.BACKEND_URL ?? "http://localhost:8765";

// Relative base so built assets resolve under the DataRobot workload URL prefix.
export default defineConfig({
  base: "./",
  plugins: [
    react(),
    tailwindcss(),
    {
      // Vite serves its own index.html, so add the config the backend adds to the built one, "<" escaped as there.
      name: "app-config",
      apply: "serve",
      async transformIndexHtml(_html, { server }) {
        const response = await fetch(`${backend}/api/config`).catch(() => undefined);
        if (!response?.ok) {
          server?.config.logger.warn(`No app config from ${backend}: reload the page once the backend answers.`);
          return;
        }
        const config = (await response.text()).replace(/</g, "\\u003c");
        return [{ tag: "script", children: `window.__APP_CONFIG__=${config}` }];
      },
    },
  ],
  resolve: { alias: { "@": path.resolve(import.meta.dirname, "./src") } },
  server: {
    // The UI's REST (/api) and the AG-UI route (/generate/stream) go to the backend.
    proxy: Object.fromEntries(
      ["/api", "/generate"].map((path) => [
        path,
        { target: backend, changeOrigin: true },
      ]),
    ),
  },
});
