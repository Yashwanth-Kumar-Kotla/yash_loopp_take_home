// One reducer turns the AgentEvent stream (chat SSE now, voice data channel in Task 16) into UI state.
import { FAILURE_CODES, type AgentEvent, type Span, type VoiceEvent } from "@/lib/events";

export type StepStatus = "running" | "ok" | "failed" | "blocked" | "confirm";
export type Step = {
  name: string;
  label: string;
  status: StepStatus;
  durationMs?: number;
  summary?: string;
  errorCode?: string;
};
export type Citation = { tag: string; id: string };
export type GuardInfo = { layer: string; decision: string; score?: number | null; detail?: string | null };

export type UiMessage = {
  id: string;
  role: "user" | "assistant";
  turnId: string;
  text: string;
  mode: "text" | "voice";
  status: "streaming" | "done" | "error";
  steps: Step[];
  guards: GuardInfo[];
  citations: Citation[];
  statusLabel?: string;
  error?: string;
  retryable?: boolean;
  interrupted?: boolean;
  meta?: { ttftMs: number | null; latencyMs: number; costUsd: number };
  firstAudio?: { ms: number; filler: boolean }; // voice: customer stops talking -> first audio heard
};

export type Banner =
  | { id: string; kind: "escalated"; ticketId: string; reason: string }
  | { id: string; kind: "rate_limited"; retryAfter: number; until: number }
  | { id: string; kind: "busy"; message: string }
  | { id: string; kind: "budget"; message: string }
  | { id: string; kind: "error"; message: string }
  | { id: string; kind: "info"; message: string };

export type ConversationState = {
  messages: UiMessage[];
  banners: Banner[];
  spans: Span[];
  busy: boolean;
  mode: "text" | "voice";
  usage: { turns: number; costUsd: number; inputTokens: number; outputTokens: number; cachedTokens: number };
};

export type Action =
  | { type: "user_sent"; turnId: string; text: string }
  | { type: "event"; turnId: string; ev: AgentEvent }
  | { type: "request_failed"; turnId: string; status: number; message: string; retryAfter?: number }
  | { type: "dismiss_banner"; id: string }
  | { type: "mode"; mode: "text" | "voice" }
  | { type: "voice_event"; turnId: string | null; ev: VoiceEvent }
  | { type: "voice_failed"; message: string }
  | {
      type: "hydrate";
      messages: { role: "user" | "assistant"; mode: "text" | "voice"; content: string; interrupted: boolean }[];
    }
  | { type: "reset" };

export const initialState: ConversationState = {
  messages: [],
  banners: [],
  spans: [],
  busy: false,
  mode: "text",
  usage: { turns: 0, costUsd: 0, inputTokens: 0, outputTokens: 0, cachedTokens: 0 },
};

let seq = 0;
const nid = (p: string) => `${p}-${Date.now().toString(36)}-${(seq++).toString(36)}`;

function updateAgent(s: ConversationState, turnId: string, f: (m: UiMessage) => UiMessage): ConversationState {
  return {
    ...s,
    messages: s.messages.map((m) => (m.role === "assistant" && m.turnId === turnId ? f(m) : m)),
  };
}

function stepStatus(ok: boolean, code?: string | null): StepStatus {
  if (ok) return "ok";
  if (code === "needs_confirmation") return "confirm";
  if (!code || FAILURE_CODES.has(code)) return "failed";
  return "blocked";
}

function addBanner(s: ConversationState, b: Banner): ConversationState {
  // one banner per kind: a fresh rate limit replaces the old countdown
  return { ...s, banners: [...s.banners.filter((x) => x.kind !== b.kind), b] };
}

export function reduce(s: ConversationState, a: Action): ConversationState {
  switch (a.type) {
    case "user_sent": {
      const base = { turnId: a.turnId, mode: s.mode, steps: [], guards: [], citations: [] };
      return {
        ...s,
        busy: true,
        banners: s.banners.filter((b) => b.kind !== "busy" && b.kind !== "error"),
        messages: [
          ...s.messages,
          { ...base, id: nid("u"), role: "user", text: a.text, status: "done" },
          { ...base, id: nid("a"), role: "assistant", text: "", status: "streaming" },
        ],
      };
    }
    case "event":
      return onEvent(s, a.turnId, a.ev);
    case "request_failed": {
      const without = { ...s, busy: false, messages: s.messages.filter((m) => !(m.role === "assistant" && m.turnId === a.turnId)) };
      if (a.status === 409) return addBanner(without, { id: nid("b"), kind: "busy", message: a.message });
      if (a.status === 429) {
        const sec = a.retryAfter ?? 5;
        return addBanner(without, { id: nid("b"), kind: "rate_limited", retryAfter: sec, until: Date.now() + sec * 1000 });
      }
      return addBanner(without, { id: nid("b"), kind: "error", message: a.message });
    }
    case "dismiss_banner":
      return { ...s, banners: s.banners.filter((b) => b.id !== a.id) };
    case "mode":
      return { ...s, mode: a.mode };
    case "reset":
      return { ...initialState, mode: s.mode };
    case "voice_failed":
      return addBanner({ ...s, mode: "text", busy: false }, { id: nid("b"), kind: "error", message: a.message });
    case "hydrate":
      return {
        ...s,
        messages: a.messages.map((m, i) => ({
          id: nid("h"),
          role: m.role,
          turnId: `hydrated-${i}`,
          text: m.content,
          mode: m.mode,
          status: "done",
          steps: [],
          guards: [],
          citations: [],
          interrupted: m.interrupted || undefined,
        })),
      };
    case "voice_event":
      return onVoice(s, a.turnId, a.ev);
  }
}

function onEvent(s: ConversationState, turnId: string, ev: AgentEvent): ConversationState {
  switch (ev.type) {
    case "token":
      return updateAgent(s, turnId, (m) => ({ ...m, text: m.text + ev.text, statusLabel: undefined }));
    case "status":
      return updateAgent(s, turnId, (m) => ({ ...m, statusLabel: ev.label }));
    case "tool_start":
      return updateAgent(s, turnId, (m) => ({
        ...m,
        steps: [...m.steps, { name: ev.name, label: ev.label, status: "running" }],
      }));
    case "tool_end":
      return updateAgent(s, turnId, (m) => {
        const steps = [...m.steps];
        const i = steps.findLastIndex((x) => x.name === ev.name && x.status === "running");
        const done: Step = {
          name: ev.name,
          label: i >= 0 ? steps[i].label : ev.name,
          status: stepStatus(ev.ok, ev.error_code),
          durationMs: ev.duration_ms,
          summary: ev.summary,
          errorCode: ev.error_code ?? undefined,
        };
        if (i >= 0) steps[i] = done;
        else steps.push(done);
        return { ...m, steps };
      });
    case "guard":
      return updateAgent(s, turnId, (m) => ({
        ...m,
        guards: [...m.guards, { layer: ev.layer, decision: ev.decision, score: ev.score, detail: ev.detail ?? undefined }],
      }));
    case "citation":
      return updateAgent(s, turnId, (m) => {
        const add = ev.chunk_ids.map((id, i) => ({ tag: ev.tags[i] ?? `c${i + 1}`, id }));
        const known = new Set(m.citations.map((c) => c.tag));
        return { ...m, citations: [...m.citations, ...add.filter((c) => !known.has(c.tag))] };
      });
    case "escalated":
      return addBanner(s, { id: nid("b"), kind: "escalated", ticketId: ev.ticket_id, reason: ev.reason_code });
    case "error": {
      const marked = updateAgent(s, turnId, (m) => ({
        ...m,
        status: "error",
        error: ev.user_message,
        retryable: ev.retryable,
        statusLabel: undefined,
      }));
      if (ev.kind === "rate_limited") {
        const sec = ev.retry_after ?? 2;
        return addBanner(marked, { id: nid("b"), kind: "rate_limited", retryAfter: sec, until: Date.now() + sec * 1000 });
      }
      if (ev.kind === "budget") return addBanner(marked, { id: nid("b"), kind: "budget", message: ev.user_message });
      return marked;
    }
    case "span":
      return s.spans.some((x) => x.id === ev.span.id) ? s : { ...s, spans: [...s.spans, ev.span] };
    case "turn_end": {
      const u = ev.usage;
      const next = updateAgent({ ...s, busy: false }, turnId, (m) => ({
        ...m,
        text: m.text || ev.text,
        status: m.status === "error" ? "error" : "done",
        statusLabel: undefined,
        meta: { ttftMs: ev.ttft_ms, latencyMs: ev.latency_ms, costUsd: ev.cost_usd },
      }));
      return {
        ...next,
        usage: {
          turns: s.usage.turns + 1,
          costUsd: s.usage.costUsd + ev.cost_usd,
          inputTokens: s.usage.inputTokens + (u?.input_tokens ?? 0),
          outputTokens: s.usage.outputTokens + (u?.output_tokens ?? 0),
          cachedTokens: s.usage.cachedTokens + (u?.cached_tokens ?? 0),
        },
      };
    }
  }
}

function onVoice(s: ConversationState, turnId: string | null, ev: VoiceEvent): ConversationState {
  switch (ev.type) {
    case "turn_start": {
      const tid = turnId ?? nid("v");
      const base = { turnId: tid, mode: "voice" as const, steps: [], guards: [], citations: [] };
      return {
        ...s,
        busy: true,
        messages: [
          ...s.messages,
          { ...base, id: nid("u"), role: "user", text: ev.text, status: "done" },
          { ...base, id: nid("a"), role: "assistant", text: "", status: "streaming" },
        ],
      };
    }
    case "first_audio":
      if (!turnId) return s;
      return updateAgent(s, turnId, (m) => ({ ...m, firstAudio: { ms: ev.ms, filler: ev.filler } }));
    case "interrupted":
      if (!turnId) return s;
      return updateAgent({ ...s, busy: false }, turnId, (m) => ({
        ...m,
        text: ev.spoken.trim() || m.text,
        interrupted: true,
        status: "done",
        statusLabel: undefined,
      }));
    case "voice_ended":
      return addBanner({ ...s, mode: "text", busy: false }, { id: nid("b"), kind: "info", message: ev.reason });
    default:
      if (turnId === null) {
        // session-level failure (e.g. STT/TTS provider down): fall back to chat, keep the conversation
        if (ev.type === "error")
          return addBanner({ ...s, mode: "text", busy: false }, { id: nid("b"), kind: "error", message: ev.user_message });
        return s;
      }
      return onEvent(s, turnId, ev);
  }
}
