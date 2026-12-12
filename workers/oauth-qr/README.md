# Nova OAuth Dynamic QR Relay (Cloudflare Worker)

Stateless, short-lived OAuth QR relay so drivers can authorize Google Workspace apps (Gmail, Calendar, Drive, Docs, Contacts, Tasks) by scanning a dynamic QR code on their phone — no browser popups on the cockpit display and **zero refresh tokens or client secrets stored on Cloudflare**.

## Routes
- `GET /healthz` — liveness probe
- `POST /api/session` — creates a 180s KV session and returns `{ session_id, poll_secret, qr_url, callback_url, expires_in }`
- `GET /go/:id` — mobile QR target; 302-redirects to Google OAuth
- `GET /callback` — Google OAuth redirect URI; stores the 1-time code (90s TTL) and shows confirmation page
- `GET /api/poll/:id` — authenticated with `Authorization: Bearer <poll_secret>`; returns the 1-time code and immediately deletes the KV key

## Setup & Deploy
```bash
npm install
npx wrangler kv namespace create OAUTH_SESSIONS
# Paste returned id into wrangler.jsonc
npm run types
npm test
npm run deploy
```

Add `https://nova-oauth-qr.<your-subdomain>.workers.dev/callback` to **Authorized redirect URIs** in your Google Cloud OAuth Client.
