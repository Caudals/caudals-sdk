import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    include: ["test/**/*.spec.ts"],
    environment: "node",
    testTimeout: 20000,
    hookTimeout: 20000,
    // The SDK keeps process-wide state (exporter, patches), so files run in
    // separate workers and tests inside a file run one after another.
    pool: "forks",
    fileParallelism: true,
  },
});
