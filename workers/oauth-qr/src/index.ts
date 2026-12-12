/**
 * Nova OAuth Dynamic QR Relay Worker.
 *
 * Security model:
 * - Zero long-lived tokens or Google client secrets are stored on Cloudflare.
 * - Nova generates a PKCE code_verifier locally and registers a short-lived (180s)
 *   session here with an allowlisted Google OAuth authorization URL.
 * - The driver scans the dynamic QR code (/go/:id) on their phone, signs into
 *   Google, and Google redirects to /callback with a 1-time authorization code.
 * - Nova polls /api/poll/:id using its per-session poll_secret; on delivery the
 *   KV entry is deleted immediately so the code cannot be replayed.
 */

const SESSION_TTL_S = 180;
const READY_TTL_S = 90;
const MAX_JSON_BYTES = 8192;

const ALLOWED_OAUTH_PREFIXES = [
  "https://accounts.google.com/o/oauth2/v2/auth",
  "https://accounts.google.com/o/oauth2/auth",
];

interface SessionRecord {
  status: "pending" | "ready";
  auth_url: string;
  app_label: string;
  poll_secret_hash: string;
  created_at: number;
  code?: string;
  error?: string;
  error_description?: string;
}

const SECURITY_HEADERS: Record<string, string> = {
  "Cache-Control": "no-store",
  "X-Content-Type-Options": "nosniff",
  "Referrer-Policy": "no-referrer",
  "X-Frame-Options": "DENY",
  "Content-Security-Policy":
    "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; frame-ancestors 'none'",
};

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      ...SECURITY_HEADERS,
    },
  });
}

function htmlPage(title: string, heading: string, detail: string, ok: boolean, status = 200): Response {
  const accent = ok ? "#10b981" : "#f59e0b";
  const badge = ok ? "Authorized" : "Action Needed";
  const esc = (s: string) =>
    s
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  const html = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>${esc(title)}</title>
  <style>
    body { margin:0; font-family:system-ui,-apple-system,sans-serif; background:#0b1120; color:#e2e8f0;
           min-height:100vh; display:flex; align-items:center; justify-content:center; padding:24px; }
    .card { max-width:420px; width:100%; background:#111c33; border:1px solid #1e293b; border-radius:18px;
            padding:28px; box-shadow:0 20px 50px rgba(0,0,0,.45); text-align:center; }
    .pill { display:inline-block; padding:4px 12px; border-radius:999px; font-size:12px; font-weight:600;
            letter-spacing:.04em; text-transform:uppercase; color:#0b1120; background:${accent}; }
    h1 { margin:16px 0 10px; font-size:22px; color:#f8fafc; }
    p { margin:0; font-size:15px; line-height:1.5; color:#94a3b8; }
  </style>
</head>
<body>
  <main class="card">
    <span class="pill">${esc(badge)}</span>
    <h1>${esc(heading)}</h1>
    <p>${esc(detail)}</p>
  </main>
</body>
</html>`;
  return new Response(html, {
    status,
    headers: {
      "Content-Type": "text/html; charset=utf-8",
      ...SECURITY_HEADERS,
    },
  });
}

function randomHex(byteLen = 24): string {
  const bytes = new Uint8Array(byteLen);
  crypto.getRandomValues(bytes);
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

async function sha256Hex(value: string): Promise<string> {
  const data = new TextEncoder().encode(value);
  const digest = await crypto.subtle.digest("SHA-256", data);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

function timingSafeEqualHex(a: string, b: string): boolean {
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) {
    diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  }
  return diff === 0;
}

function isAllowedGoogleAuthUrl(rawUrl: string): boolean {
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol !== "https:") return false;
    return ALLOWED_OAUTH_PREFIXES.some((prefix) => rawUrl.startsWith(prefix));
  } catch {
    return false;
  }
}

function kvKey(sessionId: string): string {
  return `sess:${sessionId}`;
}

function isValidSessionId(id: string): boolean {
  return /^[a-f0-9-]{16,64}$/i.test(id);
}

type WorkerEnv = Env & {
  RELAY_SHARED_SECRET?: string;
};

async function checkSharedSecret(request: Request, env: WorkerEnv): Promise<boolean> {
  const configured = env.RELAY_SHARED_SECRET?.trim();
  if (!configured) return true;
  const provided = request.headers.get("X-Relay-Secret")?.trim() ?? "";
  if (!provided) return false;
  const [a, b] = await Promise.all([sha256Hex(configured), sha256Hex(provided)]);
  return timingSafeEqualHex(a, b);
}

export default {
  async fetch(request: Request, env: WorkerEnv): Promise<Response> {
    const url = new URL(request.url);
    const { pathname } = url;

    if (request.method === "GET" && pathname === "/healthz") {
      return jsonResponse({ ok: true, service: "nova-oauth-qr" });
    }

    // 1. POST /api/session — Nova creates a short-lived QR auth session
    if (request.method === "POST" && pathname === "/api/session") {
      if (!(await checkSharedSecret(request, env))) {
        return jsonResponse({ error: "unauthorized" }, 401);
      }
      const contentLen = Number(request.headers.get("content-length") ?? "0");
      if (contentLen > MAX_JSON_BYTES) {
        return jsonResponse({ error: "payload_too_large" }, 413);
      }
      let body: Record<string, unknown>;
      try {
        body = (await request.json()) as Record<string, unknown>;
      } catch {
        return jsonResponse({ error: "invalid_json" }, 400);
      }

      const authUrl = typeof body.auth_url === "string" ? body.auth_url.trim() : "";
      const appLabel =
        typeof body.app_label === "string" && body.app_label.trim()
          ? body.app_label.trim().slice(0, 64)
          : "Google Workspace";

      if (!isAllowedGoogleAuthUrl(authUrl)) {
        return jsonResponse({ error: "invalid_auth_url" }, 400);
      }

      const sessionId = crypto.randomUUID();
      const pollSecret = randomHex(24);
      const pollSecretHash = await sha256Hex(pollSecret);

      // Rewrite state + redirect_uri to bind this session to the Worker's /callback
      const parsedAuth = new URL(authUrl);
      parsedAuth.searchParams.set("state", sessionId);
      parsedAuth.searchParams.set("redirect_uri", `${url.origin}/callback`);

      const record: SessionRecord = {
        status: "pending",
        auth_url: parsedAuth.toString(),
        app_label: appLabel,
        poll_secret_hash: pollSecretHash,
        created_at: Date.now(),
      };

      await env.OAUTH_SESSIONS.put(kvKey(sessionId), JSON.stringify(record), {
        expirationTtl: SESSION_TTL_S,
      });

      console.log(
        JSON.stringify({ event: "session_created", session_id: sessionId, app_label: appLabel })
      );

      return jsonResponse({
        session_id: sessionId,
        poll_secret: pollSecret,
        qr_url: `${url.origin}/go/${sessionId}`,
        callback_url: `${url.origin}/callback`,
        expires_in: SESSION_TTL_S,
      });
    }

    // 2. GET /go/:id — Mobile browser opens scanned QR code -> redirects to Google OAuth
    if (request.method === "GET" && pathname.startsWith("/go/")) {
      const sessionId = pathname.slice("/go/".length).trim();
      if (!isValidSessionId(sessionId)) {
        return htmlPage(
          "Invalid QR Code",
          "Invalid authorization link",
          "Please scan a fresh QR code from the Nova cockpit screen.",
          false,
          400
        );
      }
      const raw = await env.OAUTH_SESSIONS.get(kvKey(sessionId));
      if (!raw) {
        return htmlPage(
          "QR Code Expired",
          "This QR code has expired",
          "For your security, QR sign-in codes expire after 3 minutes. Tap Connect again on Nova for a fresh code.",
          false,
          410
        );
      }
      const record = JSON.parse(raw) as SessionRecord;
      if (record.status !== "pending") {
        return htmlPage(
          "Already Used",
          "Authorization already completed",
          "You can close this tab and return to Nova.",
          true,
          200
        );
      }
      return new Response(null, {
        status: 302,
        headers: {
          Location: record.auth_url,
          ...SECURITY_HEADERS,
        },
      });
    }

    // 3. GET /callback — Google redirects here after driver taps Allow
    if (request.method === "GET" && pathname === "/callback") {
      const sessionId = (url.searchParams.get("state") ?? "").trim();
      const code = (url.searchParams.get("code") ?? "").trim();
      const error = (url.searchParams.get("error") ?? "").trim();
      const errorDesc = (url.searchParams.get("error_description") ?? "").trim();

      if (!isValidSessionId(sessionId)) {
        return htmlPage(
          "Authorization Error",
          "Missing or invalid session",
          "Please scan a new QR code from the Nova cockpit screen.",
          false,
          400
        );
      }

      const raw = await env.OAUTH_SESSIONS.get(kvKey(sessionId));
      if (!raw) {
        return htmlPage(
          "Session Expired",
          "Sign-in session expired",
          "Please start Google sign-in again on Nova and scan the new QR code.",
          false,
          410
        );
      }

      const record = JSON.parse(raw) as SessionRecord;
      if (record.status !== "pending") {
        return htmlPage(
          "Already Completed",
          "Sign-in already received",
          "You can close this tab and return to Nova.",
          true,
          200
        );
      }

      const updated: SessionRecord = {
        ...record,
        status: "ready",
        ...(code ? { code } : {}),
        ...(error ? { error } : {}),
        ...(errorDesc ? { error_description: errorDesc } : {}),
      };

      await env.OAUTH_SESSIONS.put(kvKey(sessionId), JSON.stringify(updated), {
        expirationTtl: READY_TTL_S,
      });

      console.log(
        JSON.stringify({
          event: "callback_received",
          session_id: sessionId,
          ok: Boolean(code && !error),
        })
      );

      if (error || !code) {
        return htmlPage(
          "Sign-In Cancelled",
          "Authorization not completed",
          errorDesc || error || "Access was denied. You may close this tab.",
          false,
          200
        );
      }

      return htmlPage(
        "Nova Authorized",
        `${record.app_label} connected`,
        "Authorization succeeded. You can close this tab and return to Nova.",
        true,
        200
      );
    }

    // 4. GET /api/poll/:id — Nova polls for the 1-time authorization code (deletes on read)
    if (request.method === "GET" && pathname.startsWith("/api/poll/")) {
      const sessionId = pathname.slice("/api/poll/".length).trim();
      if (!isValidSessionId(sessionId)) {
        return jsonResponse({ error: "invalid_session_id" }, 400);
      }
      const authHeader = request.headers.get("Authorization") ?? "";
      const token = authHeader.startsWith("Bearer ") ? authHeader.slice(7).trim() : "";
      if (!token) {
        return jsonResponse({ error: "missing_bearer" }, 401);
      }

      const raw = await env.OAUTH_SESSIONS.get(kvKey(sessionId));
      if (!raw) {
        return jsonResponse({ status: "expired" }, 404);
      }

      const record = JSON.parse(raw) as SessionRecord;
      const providedHash = await sha256Hex(token);
      if (!timingSafeEqualHex(providedHash, record.poll_secret_hash)) {
        return jsonResponse({ error: "unauthorized" }, 401);
      }

      if (record.status === "pending") {
        return jsonResponse({ status: "pending" }, 200);
      }

      // 1-time consumption: delete immediately so code can never be replayed
      await env.OAUTH_SESSIONS.delete(kvKey(sessionId));
      console.log(JSON.stringify({ event: "session_consumed", session_id: sessionId }));

      return jsonResponse({
        status: "ready",
        code: record.code ?? "",
        error: record.error ?? "",
        error_description: record.error_description ?? "",
      });
    }

    return jsonResponse({ error: "not_found" }, 404);
  },
} satisfies ExportedHandler<WorkerEnv>;
