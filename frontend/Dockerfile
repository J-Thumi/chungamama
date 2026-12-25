# Chungamama frontend (Next.js, port 3000).
# Published as joe640/chungamama-frontend.
#
# The frontend SOURCE is not in this repo yet (see frontend/README.md),
# so this Dockerfile supports both situations automatically:
#   1. Source present (app/ or src/ in the build context):
#      installs dependencies and runs `npm run build`.
#   2. Only a prebuilt .next/ present (e.g. copied from the production
#      server): uses it as-is.
#   3. Neither: fails with a clear message instead of a broken image.
# Until the source is restored, CI skips the frontend build and
# `docker compose up` pulls the published image from DockerHub.

# ---------- build stage ----------
FROM node:20-alpine AS build
WORKDIR /app
ENV NEXT_TELEMETRY_DISABLED=1

COPY . .
RUN --mount=type=cache,target=/root/.npm \
    if [ -d app ] || [ -d src ]; then \
      echo "Frontend source found: installing and building..." && \
      npm install --no-audit --no-fund && \
      npm run build; \
    elif [ -d .next ]; then \
      echo "Prebuilt .next found: using it as-is."; \
    else \
      echo "ERROR: no frontend source (app/ or src/) and no prebuilt .next/ in frontend/." >&2; \
      echo "Restore the frontend source, or copy .next from the production server," >&2; \
      echo "or pull the published image: docker pull joe640/chungamama-frontend:latest" >&2; \
      exit 1; \
    fi

# ---------- runtime stage ----------
FROM node:20-alpine AS runner
WORKDIR /app
ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    PORT=3000 \
    HOSTNAME=0.0.0.0

COPY package.json next.config.js ./
RUN --mount=type=cache,target=/root/.npm \
    npm install --omit=dev --no-audit --no-fund \
    && npm cache clean --force

COPY --from=build /app/public ./public
COPY --from=build /app/.next ./.next
RUN chown -R node:node /app/.next /app/public

USER node
EXPOSE 3000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD node -e "fetch('http://127.0.0.1:3000/').then(r=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))"

CMD ["npx", "next", "start", "-p", "3000", "-H", "0.0.0.0"]
