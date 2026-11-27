# Frontend deployment

This is a React/Vite single-page application. Configure Vercel with `Frontend`
as the project root, `npm ci` as the install command, `npm run build` as the
build command, and `dist` as the output directory. `vercel.json` rewrites direct
route requests to the SPA entry point.

The app's client-side routes are `/dashboard`, `/executive`, `/inventory`,
`/datasets`, and `/reports`. Set `VITE_API_URL` to the FastAPI backend origin
without a trailing slash or `/api` path (for example,
`https://textilewastemanagement-1.onrender.com`). The committed
`.env.production` provides the current production default; Vercel environment
variables can override it at build time.

On Render, set `CORS_ORIGINS` to include the exact Vercel origin, such as
`https://textile-waste-psi.vercel.app`. Configure the backend's required
`DATABASE_URL` and `SECRET_KEY`; the Render blueprint provides `FABRIC_MODEL_URL`.
