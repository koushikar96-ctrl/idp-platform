import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
// Port 8000 is commonly used by another local service, so keep the API separate.
const api = process.env.API_URL || "http://localhost:8001";
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { "/api": api, "/files": api } },
});
