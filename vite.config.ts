import { defineConfig } from "vite";
import solid from "@solidjs/vite-plugin";
import { soulwindow } from "soulwindow/vite";
import { SOULWINDOW_OPTIONS } from "./src/soulwindow-options.ts";

const host = process.env.TAURI_DEV_HOST;

export default defineConfig({
  clearScreen: false,
  plugins: [solid(), soulwindow(SOULWINDOW_OPTIONS)],
  server: {
    host: host || "localhost",
    port: 1421,
    strictPort: true,
    hmr: host ? { protocol: "ws", host, port: 1421 } : undefined,
    watch: {
      ignored: ["**/src-tauri/**", "**/crates/**", "**/target/**", "**/.rust/**", "**/.references/**", "**/models/**", "**/tools/**"],
    },
  },
  build: {
    target: "es2020",
    outDir: "dist",
  },
});
