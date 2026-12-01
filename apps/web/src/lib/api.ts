import { parseEvent, type AgentEvent } from "./events";
import { SSEParser } from "./sse";

export const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export class ApiError extends Error {
  constructor(public status: number, message: string, public retryAfter?: number, public code?: string) {
    super(message);
  }
}

async function asError(r: Response): Promise<ApiError> {
  let detail: { code?: string; message?: string; retry_after?: number } | string | undefined;
  try {
    detail = (await r.json()).detail;
  } catch {}
  const d = typeof detail === "object" ? detail : undefined;
  const retry = Number(r.headers.get("retry-after") ?? d?.retry_after ?? NaN);
  const message =
    d?.message ??
    (r.status === 409
      ? "This conversation is active in another tab."
      : r.status === 429
        ? "Too many messages — please wait a moment."
        : r.status === 422
          ? "That message can't be sent (empty or too long)."
          : `Request failed (${r.status}).`);
  return new ApiError(r.status, message, Number.isFinite(retry) ? retry : undefined, d?.code);
}

async function json<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(`${API}${path}`, init);
  if (!r.ok) throw await asError(r);
  return (await r.json()) as T;
}

export type Persona = { email: string; name: string; tier: string; contract_status: string; pin: string };

export const createSession = () => json<{ session_id: string }>("/sessions", { method: "POST" });
export const getPersonas = () => json<Persona[]>("/personas");
export const chaosEnabled = () => json<{ enabled: boolean }>("/chaos").then((r) => r.enabled).catch(() => false);
type ChaosFlags = Record<"fail_next_tool" | "llm_timeout_next" | "rate_limit_next", boolean>;
export const setChaos = (sessionId: string, flags: Partial<ChaosFlags>) =>
  json(`/chaos/${sessionId}`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(flags) });
// true while any fault is still waiting to fire for this session (each one clears itself once it fires)
export const chaosArmed = (sessionId: string) =>
  json<ChaosFlags>(`/chaos/${sessionId}`)
    .then((f) => Object.values(f).some(Boolean))
    .catch(() => false);

export type StoredMessage = { role: "user" | "assistant"; mode: "text" | "voice"; content: string; interrupted: boolean };
export const getMessages = (sessionId: string) => json<StoredMessage[]>(`/sessions/${sessionId}/messages`);
export const getVoiceToken = (sessionId: string) =>
  json<{ token: string; url: string; room: string }>("/voice/token", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ session_id: sessionId }),
  });

export const resetDemo = () => json<{ ok: boolean }>("/demo/reset", { method: "POST" });

/** Streams one chat turn. Retries once on a network error with the SAME turnId: the server replays a seen
 *  turn instead of re-running it, so a flaky connection can never execute a refund twice. */
export async function streamChat(
  sessionId: string,
  turnId: string,
  text: string,
  onEvent: (ev: AgentEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  for (let attempt = 0; attempt < 2; attempt++) {
    let res: Response;
    try {
      res = await fetch(`${API}/chat`, {
        method: "POST",
        headers: { "content-type": "application/json", accept: "text/event-stream" },
        body: JSON.stringify({ session_id: sessionId, turn_id: turnId, text }),
        signal,
      });
    } catch (e) {
      if (signal?.aborted || attempt === 1) throw e;
      await new Promise((r) => setTimeout(r, 400));
      continue;
    }
    if (!res.ok || !res.body) throw await asError(res);
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
    const parser = new SSEParser();
    let sawEnd = false;
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        for (const f of parser.push(value)) {
          const ev = parseEvent(f.event, f.data);
          if (ev) {
            if (ev.type === "turn_end") sawEnd = true;
            onEvent(ev);
          }
        }
      }
    } catch (e) {
      if (signal?.aborted || attempt === 1 || sawEnd) throw e;
      continue; // stream dropped mid-turn: re-send the same turn id → server replays the stored outcome
    }
    if (sawEnd || attempt === 1) return;
  }
}
