import { defineConfig } from 'vitest/config';

// GitHub Pages serves the site under the repository name; the workflow passes that in as
// BASE_PATH. Without it the build uses relative URLs and runs from any folder.
export default defineConfig({
  base: process.env.BASE_PATH ?? './',
  build: { target: 'es2022' },
  worker: { format: 'es' },
  test: { include: ['tests/**/*.test.ts'], testTimeout: 60000 },
});
