# Runs the PREBUILT Next.js output (.next). The frontend source was not
# present in the deployed image this repo was assembled from — see
# frontend/README.md. Once source is restored, replace this with a normal
# multi-stage build (npm ci && npm run build, then copy .next).
FROM node:20-alpine

ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    PORT=3000 \
    HOSTNAME=0.0.0.0

WORKDIR /app

COPY package.json next.config.js ./
RUN npm install --omit=dev --no-audit --no-fund

COPY public ./public
# .next is gitignored; it must exist in the build context (from a local
# `npm run build` once source is available, or copied from the server).
COPY .next ./.next

USER node
EXPOSE 3000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD node -e "fetch('http://127.0.0.1:3000/').then(r=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))"

CMD ["npx", "next", "start", "-p", "3000", "-H", "0.0.0.0"]
