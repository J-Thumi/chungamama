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
and a `Dockerfile` that builds from source if `app/`/`src/` exists and
otherwise runs a prebuilt `.next` directory. `.next/` and
`node_modules/` are gitignored and **not** in git.

To run it as-is, `docker compose up` from the repo root pulls the
published `joe640/chungamama-frontend` image from DockerHub. To build
it yourself you need a `.next` build in this directory (copied from
the production container — see "Frontend image" in the root README)
and then `docker compose up --build frontend`. CI likewise skips the
frontend image until source or `.next` is in the checkout, and the
CapRover frontend deploy is additionally gated behind the
`ENABLE_FRONTEND_DEPLOY` repository variable.

**TODO:** restore the real frontend source from wherever it was developed,
commit it here, and switch the Dockerfile to a normal multi-stage build
(`npm ci && npm run build`). Until then, frontend changes can only be made
by patching build output — for example the brand name was changed from
"Home" to "Chungamama" everywhere (page titles, navbar/header, footer,
copyright and page copy on all pages) by bind-mounting patched
`.next/server/app/`, `.next/server/chunks/980.js`,
`.next/static/chunks/app/` and the shared i18n chunk
`.next/static/chunks/182-*.js` over the production container, with
cache-busted script URLs (`?v=brand2`) and an nginx `no-cache` rule for
`/_next/static/chunks/` so returning visitors don't keep the old brand
from the immutable chunk cache. That is a stopgap, not a workflow: when
source is restored, set the brand name to **Chungamama** in the site
config / i18n dictionary instead.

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
