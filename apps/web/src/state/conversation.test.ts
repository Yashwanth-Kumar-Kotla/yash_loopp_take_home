import { describe, expect, it } from "vitest";
import type { AgentEvent, VoiceEvent } from "@/lib/events";
import { initialState, reduce, type ConversationState } from "./conversation";

const T = "turn-1";

function sent(state = initialState): ConversationState {
  return reduce(state, { type: "user_sent", turnId: T, text: "refund please" });
}

function apply(state: ConversationState, ...events: AgentEvent[]): ConversationState {
  return events.reduce((s, ev) => reduce(s, { type: "event", turnId: T, ev }), state);
}

const agent = (s: ConversationState) => s.messages.find((m) => m.role === "assistant" && m.turnId === T)!;

describe("conversation reducer", () => {
  it("user_sent adds the user message and an empty streaming assistant message", () => {
    const s = sent();
    expect(s.messages.map((m) => m.role)).toEqual(["user", "assistant"]);
    expect(agent(s).status).toBe("streaming");
    expect(s.busy).toBe(true);
  });

  it("tool_start then tool_end ok → step ok with durationMs", () => {
    const s = apply(
      sent(),
      { type: "tool_start", name: "verify_customer", label: "Verifying account tier…", args: {} },
      { type: "tool_end", name: "verify_customer", ok: true, duration_ms: 42, summary: "Verified Priya · pro plan" },
    );
    expect(agent(s).steps).toEqual([
      {
        name: "verify_customer",
        label: "Verifying account tier…",
        status: "ok",
        durationMs: 42,
        summary: "Verified Priya · pro plan",
        errorCode: undefined,
      },
    ]);
  });

  it("tool_end error_code over_cap → blocked; needs_confirmation → confirm; tool_failure → failed", () => {
    const s = apply(
      sent(),
      { type: "tool_start", name: "issue_refund", label: "Processing refund…", args: {} },
      { type: "tool_end", name: "issue_refund", ok: false, duration_ms: 5, summary: "", error_code: "over_cap" },
      { type: "tool_start", name: "issue_refund", label: "Processing refund…", args: {} },
      { type: "tool_end", name: "issue_refund", ok: false, duration_ms: 5, summary: "", error_code: "needs_confirmation" },
      { type: "tool_start", name: "search_policies", label: "Searching knowledge base…", args: {} },
      { type: "tool_end", name: "search_policies", ok: false, duration_ms: 3000, summary: "", error_code: "tool_failure" },
    );
    expect(agent(s).steps.map((x) => x.status)).toEqual(["blocked", "confirm", "failed"]);
  });

  it("token events concatenate into the assistant message", () => {
    const s = apply(sent(), { type: "token", text: "Hel" }, { type: "token", text: "lo" });
    expect(agent(s).text).toBe("Hello");
  });

  it("citation attaches chunk ids with the tag the answer used", () => {
    const s = apply(sent(), {
      type: "citation",
      chunk_ids: ["data-privacy#exporting-data", "cancellation#after"],
      tags: ["c1", "c4"],
    });
    expect(agent(s).citations).toEqual([
      { tag: "c1", id: "data-privacy#exporting-data" },
      { tag: "c4", id: "cancellation#after" },
    ]);
  });

  it("guard events are kept on the message for the drawer", () => {
    const s = apply(sent(), { type: "guard", layer: "G2", decision: "answer", score: 0.93 });
    expect(agent(s).guards).toEqual([{ layer: "G2", decision: "answer", score: 0.93, detail: undefined }]);
  });

  it("escalated → banner with ticket id", () => {
    const s = apply(sent(), { type: "escalated", ticket_id: "T-1042", reason_code: "low_confidence" });
    expect(s.banners).toContainEqual(expect.objectContaining({ kind: "escalated", ticketId: "T-1042" }));
  });

  it("error rate_limited → banner with countdown = retry_after, message marked error", () => {
    const s = apply(sent(), {
      type: "error",
      kind: "rate_limited",
      retryable: true,
      user_message: "We're getting a lot of requests — retrying in 2s.",
      retry_after: 2,
    });
    expect(s.banners).toContainEqual(expect.objectContaining({ kind: "rate_limited", retryAfter: 2 }));
    expect(agent(s).status).toBe("error");
    expect(agent(s).error).toContain("retrying in 2s");
  });

  it("turn_end finishes the turn and accumulates session usage", () => {
    const end: AgentEvent = {
      type: "turn_end",
      turn_id: T,
      text: "Done.",
      usage: { model: "m", input_tokens: 900, output_tokens: 40, cached_tokens: 512 },
      cost_usd: 0.0012,
      latency_ms: 1800,
      ttft_ms: 950,
    };
    const s = apply(sent(), { type: "token", text: "Done." }, end);
    expect(s.busy).toBe(false);
    expect(agent(s).status).toBe("done");
    expect(agent(s).meta).toEqual({ ttftMs: 950, latencyMs: 1800, costUsd: 0.0012 });
    expect(s.usage).toEqual({ turns: 1, costUsd: 0.0012, inputTokens: 900, outputTokens: 40, cachedTokens: 512 });
  });

  it("a replayed turn_end fills the text when no tokens streamed", () => {
    const s = apply(sent(), {
      type: "turn_end", turn_id: T, text: "Refund issued.", usage: null, cost_usd: 0, latency_ms: 0, ttft_ms: null,
      replayed: true,
    });
    expect(agent(s).text).toBe("Refund issued.");
  });

  it("HTTP 409 → busy banner and the empty assistant placeholder is removed", () => {
    const s = reduce(sent(), { type: "request_failed", turnId: T, status: 409, message: "busy" });
    expect(s.banners).toContainEqual(expect.objectContaining({ kind: "busy" }));
    expect(s.messages.filter((m) => m.role === "assistant")).toEqual([]);
    expect(s.busy).toBe(false);
  });

  it("HTTP 429 → rate_limited banner with retry-after seconds", () => {
    const s = reduce(sent(), { type: "request_failed", turnId: T, status: 429, message: "slow down", retryAfter: 7 });
    expect(s.banners).toContainEqual(expect.objectContaining({ kind: "rate_limited", retryAfter: 7 }));
  });

  it("dismiss_banner removes it", () => {
    const s1 = apply(sent(), { type: "escalated", ticket_id: "T-1", reason_code: "customer_request" });
    const s2 = reduce(s1, { type: "dismiss_banner", id: s1.banners[0].id });
    expect(s2.banners).toEqual([]);
  });

  it("spans are collected per session for the drawer", () => {
    const s = apply(sent(), {
      type: "span",
      span: {
        id: "s1", trace_id: T, session_id: "x", parent_id: null, kind: "llm", name: "llm step 1",
        started_at: "2026-11-24T00:00:00Z", duration_ms: 500, attrs: {},
      },
    });
    expect(s.spans.map((x) => x.id)).toEqual(["s1"]);
  });
});

describe("voice events", () => {
  const V = "voice-turn-1";
  const voice = (s: ConversationState, ev: VoiceEvent) => reduce(s, { type: "voice_event", turnId: V, ev });

  it("turn_start creates a voice user message + streaming agent message", () => {
    const s = voice({ ...initialState, mode: "voice" }, { type: "turn_start", text: "refund my order" });
    expect(s.messages.map((m) => [m.role, m.mode, m.text])).toEqual([
      ["user", "voice", "refund my order"],
      ["assistant", "voice", ""],
    ]);
    expect(s.busy).toBe(true);
  });

  it("first_audio is kept on the agent message, and the later exact value replaces the first estimate", () => {
    let s = voice({ ...initialState, mode: "voice" }, { type: "turn_start", text: "what's my plan?" });
    s = voice(s, { type: "first_audio", ms: 1180, filler: true });
    s = voice(s, { type: "first_audio", ms: 1290, filler: true });
    const a = s.messages.find((m) => m.role === "assistant")!;
    expect(a.firstAudio).toEqual({ ms: 1290, filler: true });
  });

  it("agent events flow through the same reducer as chat", () => {
    let s = voice({ ...initialState, mode: "voice" }, { type: "turn_start", text: "hi" });
    s = voice(s, { type: "tool_start", name: "verify_customer", label: "Verifying account tier…", args: {} });
    s = voice(s, { type: "token", text: "Hello Priya." });
    const a = s.messages.find((m) => m.role === "assistant")!;
    expect(a.steps[0].status).toBe("running");
    expect(a.text).toBe("Hello Priya.");
  });

  it("interrupted keeps only what was heard and flags the message", () => {
    let s = voice({ ...initialState, mode: "voice" }, { type: "turn_start", text: "hi" });
    s = voice(s, { type: "token", text: "Your refund of seventy-nine dollars is on its way." });
    s = voice(s, { type: "interrupted", spoken: "Your refund of seventy-nine" });
    const a = s.messages.find((m) => m.role === "assistant")!;
    expect(a.text).toBe("Your refund of seventy-nine");
    expect(a.interrupted).toBe(true);
    expect(a.status).toBe("done");
    expect(s.busy).toBe(false);
  });

  it("voice upstream error → mode switches to text with banner", () => {
    const s = reduce(
      { ...initialState, mode: "voice" },
      {
        type: "voice_event",
        turnId: null,
        ev: { type: "error", kind: "upstream", retryable: false, user_message: "Voice unavailable — continuing in chat." },
      },
    );
    expect(s.mode).toBe("text");
    expect(s.banners).toContainEqual(expect.objectContaining({ kind: "error", message: "Voice unavailable — continuing in chat." }));
  });

  it("voice_ended → back to chat with an info banner", () => {
    const s = reduce({ ...initialState, mode: "voice" }, { type: "voice_event", turnId: null, ev: { type: "voice_ended", reason: "time limit" } });
    expect(s.mode).toBe("text");
    expect(s.banners).toContainEqual(expect.objectContaining({ kind: "info", message: "time limit" }));
  });

  it("mic permission denied → banner with fix, mode stays text", () => {
    const s = reduce({ ...initialState, mode: "voice" }, { type: "voice_failed", message: "Microphone blocked" });
    expect(s.mode).toBe("text");
    expect(s.banners).toContainEqual(expect.objectContaining({ kind: "error", message: "Microphone blocked" }));
  });

  it("hydrate restores the conversation after a reload, voice turns included", () => {
    const s = reduce(initialState, {
      type: "hydrate",
      messages: [
        { role: "user", mode: "text", content: "hi", interrupted: false },
        { role: "assistant", mode: "voice", content: "Hello!", interrupted: true },
      ],
    });
    expect(s.messages.map((m) => [m.role, m.mode, m.text, m.interrupted ?? false])).toEqual([
      ["user", "text", "hi", false],
      ["assistant", "voice", "Hello!", true],
    ]);
  });
});
