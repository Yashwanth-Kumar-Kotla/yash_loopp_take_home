// Runtime-validated mirror of core/orchestrator/events.py (the AgentEvent union).
// Chat receives these as SSE frames; voice (Task 16) receives the same JSON over the LiveKit data channel.
import { z } from "zod";

const Usage = z.object({
  model: z.string(),
  input_tokens: z.number().default(0),
  output_tokens: z.number().default(0),
  cached_tokens: z.number().default(0),
});

export const SpanSchema = z.object({
  id: z.string(),
  trace_id: z.string(),
  session_id: z.string(),
  parent_id: z.string().nullable(),
  kind: z.enum(["turn", "stt", "eou", "llm", "tool", "retrieval", "guard", "tts"]),
  name: z.string(),
  started_at: z.string(),
  duration_ms: z.number(),
  attrs: z.record(z.string(), z.unknown()),
});
export type Span = z.infer<typeof SpanSchema>;

export const AgentEventSchema = z.discriminatedUnion("type", [
  z.object({ type: z.literal("status"), label: z.string() }),
  z.object({
    type: z.literal("tool_start"),
    name: z.string(),
    label: z.string(),
    args: z.record(z.string(), z.unknown()).default({}),
  }),
  z.object({
    type: z.literal("tool_end"),
    name: z.string(),
    ok: z.boolean(),
    duration_ms: z.number(),
    summary: z.string().default(""),
    error_code: z.string().nullable().optional(),
  }),
  z.object({
    type: z.literal("guard"),
    layer: z.enum(["G1", "G2", "G3", "G4", "G5"]),
    decision: z.string(),
    score: z.number().nullable().optional(),
    detail: z.string().nullable().optional(),
  }),
  z.object({ type: z.literal("token"), text: z.string() }),
  z.object({ type: z.literal("citation"), chunk_ids: z.array(z.string()), tags: z.array(z.string()).default([]) }),
  z.object({ type: z.literal("escalated"), ticket_id: z.string(), reason_code: z.string() }),
  z.object({
    type: z.literal("error"),
    kind: z.enum(["timeout", "rate_limited", "upstream", "tool_failure", "budget"]),
    retryable: z.boolean(),
    user_message: z.string(),
    retry_after: z.number().nullable().optional(),
  }),
  z.object({ type: z.literal("span"), span: SpanSchema }),
  z.object({
    type: z.literal("turn_end"),
    turn_id: z.string(),
    text: z.string(),
    usage: Usage.nullable(),
    cost_usd: z.number(),
    latency_ms: z.number(),
    ttft_ms: z.number().nullable(),
    replayed: z.boolean().optional(),
  }),
]);
export type AgentEvent = z.infer<typeof AgentEventSchema>;

export function parseEvent(type: string, data: unknown): AgentEvent | null {
  const r = AgentEventSchema.safeParse({ ...(data as object), type });
  return r.success ? r.data : null;
}

// Gate codes = deliberate policy decisions (shown amber), not failures (shown red).
export const FAILURE_CODES = new Set(["tool_failure", "verification_failed", "invalid_args", "unknown_tool"]);

// ---- voice: the worker sends {turn_id, event} envelopes over the LiveKit data channel ("agent-events").
// Same AgentEvents as chat, plus voice-only events: turn lifecycle, and when the first audio reached the
// caller (from the moment they stopped talking; filler = that first audio was a filler while work ran).
const VoiceOnly = z.discriminatedUnion("type", [
  z.object({ type: z.literal("turn_start"), text: z.string() }),
  z.object({ type: z.literal("interrupted"), spoken: z.string() }),
  z.object({ type: z.literal("voice_ended"), reason: z.string() }),
  z.object({ type: z.literal("first_audio"), ms: z.number(), filler: z.boolean() }),
]);
export type VoiceOnlyEvent = z.infer<typeof VoiceOnly>;
export type VoiceEvent = AgentEvent | VoiceOnlyEvent;

export function parseVoiceEnvelope(payload: Uint8Array): { turnId: string | null; ev: VoiceEvent } | null {
  try {
    const raw = JSON.parse(new TextDecoder().decode(payload)) as { turn_id: string | null; event: unknown };
    const v = VoiceOnly.safeParse(raw.event);
    if (v.success) return { turnId: raw.turn_id, ev: v.data };
    const a = AgentEventSchema.safeParse(raw.event);
    return a.success ? { turnId: raw.turn_id, ev: a.data } : null;
  } catch {
    return null;
  }
}
