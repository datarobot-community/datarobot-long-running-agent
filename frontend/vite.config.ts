import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Relative base so built assets resolve under the DataRobot workload URL prefix.
export default defineConfig({
  base: "./",
  plugins: [react(), tailwindcss()],
  resolve: { alias: { "@": path.resolve(import.meta.dirname, "./src") } },
  server: {
    // The UI's REST (/api) and the AG-UI route (/generate/stream) go to the backend.
    proxy: Object.fromEntries(
      ["/api", "/generate"].map((path) => [
        path,
        { target: process.env.BACKEND_URL ?? "http://localhost:8765", changeOrigin: true },
      ]),
    ),
  },
});
