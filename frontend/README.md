# Chungamama frontend

Next.js 14.2.5 / React 18 app (Swahili-first UI). Pages: `/`, `/about`,
`/assistant`, `/contact`, `/dashboard`, `/forgot-password`, `/guide`,
`/guide/[slug]`, `/login`, `/register`, `/reset-password`, `/weeks`.

## ⚠️ Source code is missing from this repo

This repository was assembled from the **deployed Docker image**, which is a
multi-stage build containing only the compiled output: `.next/`, `public/`,
`package.json` and `next.config.js`. There is no `src/`/`app/` source and no
source maps in the image, so the original frontend source could not be
recovered from the server.

What is committed here: `package.json`, `next.config.js`, `public/` (images)
and a `Dockerfile` that runs a prebuilt `.next` directory. `.next/` and
`node_modules/` are gitignored and **not** in git.

To run it as-is you need a `.next` build in this directory (copied from the
production image) and then `docker compose up frontend` from the repo root.

**TODO:** restore the real frontend source from wherever it was developed,
commit it here, and switch the Dockerfile to a normal multi-stage build
(`npm ci && npm run build`). Until then, frontend changes can only be made
by patching build output — for example the homepage `<title>` was changed
from "Home" to "Chungamama" by bind-mounting patched
`.next/server/app/index.html` and `.next/server/chunks/980.js` over the
production container. That is a stopgap, not a workflow.

## Notes

- The built app calls **same-origin** `/api/...` paths
  (`/api/v1/assistant/chat`, `/transcribe`, `/speak`, `/api/v1/auth/me`),
  so whatever serves the frontend must proxy `/api/` to the backend.
  `docker-compose.yml` does this with the `proxy` (nginx) service;
  production does it in CapRover's nginx config.
- Images live in `public/Images/` (capital I) while the app requests
  lowercase `/images/...`; production nginx rewrites `/images/` →
  `/Images/`. Fix the casing in source when it is restored.
- Footer contact details in the current build are placeholders
  (`hello@example.com`, `+254 700 000 000`).
