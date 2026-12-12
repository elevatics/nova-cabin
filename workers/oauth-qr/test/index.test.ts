import { describe, expect, it } from "vitest";
import worker from "../src/index";

class MemoryKV {
  private store = new Map<string, string>();
  async get(key: string): Promise<string | null> {
    return this.store.get(key) ?? null;
  }
  async put(key: string, value: string): Promise<void> {
    this.store.set(key, value);
  }
  async delete(key: string): Promise<void> {
    this.store.delete(key);
  }
}

function makeEnv(secret?: string) {
  return {
    OAUTH_SESSIONS: new MemoryKV() as unknown as KVNamespace,
    RELAY_SHARED_SECRET: secret,
  };
}

describe("nova-oauth-qr worker", () => {
  const googleAuthUrl =
    "https://accounts.google.com/o/oauth2/v2/auth?client_id=test.apps.googleusercontent.com&response_type=code&scope=openid";

  it("responds ok on /healthz", async () => {
    const res = await worker.fetch(new Request("https://relay.workers.dev/healthz"), makeEnv());
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual({ ok: true, service: "nova-oauth-qr" });
  });

  it("rejects non-Google redirect URLs", async () => {
    const res = await worker.fetch(
      new Request("https://relay.workers.dev/api/session", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ auth_url: "https://evil.example.com/phish" }),
      }),
      makeEnv()
    );
    expect(res.status).toBe(400);
  });

  it("completes full create -> QR redirect -> callback -> 1-time poll lifecycle", async () => {
    const env = makeEnv("super-secret-relay-key");

    // Unauthorized create fails
    const unauth = await worker.fetch(
      new Request("https://relay.workers.dev/api/session", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ auth_url: googleAuthUrl }),
      }),
      env
    );
    expect(unauth.status).toBe(401);

    // Authorized create succeeds
    const createRes = await worker.fetch(
      new Request("https://relay.workers.dev/api/session", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Relay-Secret": "super-secret-relay-key",
        },
        body: JSON.stringify({ auth_url: googleAuthUrl, app_label: "Gmail" }),
      }),
      env
    );
    expect(createRes.status).toBe(200);
    const created = (await createRes.json()) as {
      session_id: string;
      poll_secret: string;
      qr_url: string;
    };
    expect(created.qr_url).toBe(`https://relay.workers.dev/go/${created.session_id}`);

    // Scanning QR redirects to Google with Worker /callback + state=session_id
    const goRes = await worker.fetch(new Request(created.qr_url), env);
    expect(goRes.status).toBe(302);
    const loc = new URL(goRes.headers.get("Location")!);
    expect(loc.origin).toBe("https://accounts.google.com");
    expect(loc.searchParams.get("state")).toBe(created.session_id);
    expect(loc.searchParams.get("redirect_uri")).toBe("https://relay.workers.dev/callback");

    // Poll before callback -> pending
    const pendingRes = await worker.fetch(
      new Request(`https://relay.workers.dev/api/poll/${created.session_id}`, {
        headers: { Authorization: `Bearer ${created.poll_secret}` },
      }),
      env
    );
    expect(pendingRes.status).toBe(200);
    expect(await pendingRes.json()).toEqual({ status: "pending" });

    // Wrong poll secret -> 401
    const badPoll = await worker.fetch(
      new Request(`https://relay.workers.dev/api/poll/${created.session_id}`, {
        headers: { Authorization: "Bearer wrong-secret" },
      }),
      env
    );
    expect(badPoll.status).toBe(401);

    // Google callback arrives with 1-time code
    const cbRes = await worker.fetch(
      new Request(`https://relay.workers.dev/callback?state=${created.session_id}&code=auth-code-123`),
      env
    );
    expect(cbRes.status).toBe(200);
    expect(await cbRes.text()).toContain("Gmail connected");

    // Poll retrieves code once
    const readyRes = await worker.fetch(
      new Request(`https://relay.workers.dev/api/poll/${created.session_id}`, {
        headers: { Authorization: `Bearer ${created.poll_secret}` },
      }),
      env
    );
    expect(readyRes.status).toBe(200);
    expect(await readyRes.json()).toMatchObject({ status: "ready", code: "auth-code-123" });

    // Second poll fails (1-time deletion verified)
    const replayRes = await worker.fetch(
      new Request(`https://relay.workers.dev/api/poll/${created.session_id}`, {
        headers: { Authorization: `Bearer ${created.poll_secret}` },
      }),
      env
    );
    expect(replayRes.status).toBe(404);
  });
});
