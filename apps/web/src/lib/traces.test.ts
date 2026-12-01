import { describe, expect, it } from "vitest";
import type { Span } from "./events";
import { groupByTurn } from "./traces";

const T0 = Date.parse("2026-11-27T18:00:00.000Z");
let n = 0;
function span(trace: string, kind: Span["kind"], name: string, startMs: number, durationMs: number,
  attrs: Record<string, unknown> = {}, parent: string | null = null): Span {
  return {
    id: `s${n++}`, trace_id: trace, session_id: "sess", parent_id: parent, kind, name,
    started_at: new Date(T0 + startMs).toISOString(), duration_ms: durationMs, attrs,
  };
}

describe("groupByTurn", () => {
  it("shows the last search when a turn searched twice (its citations come from the second one)", () => {
    const first = { confidence: 0.35, band: "escalate", chunks: [{ id: "billing-cycle", cite: "c2", cosine: 0.3 }] };
    const second = { confidence: 0.44, band: "verify", chunks: [{ id: "payment-methods", cite: "c2", cosine: 0.4 }] };
    const [t] = groupByTurn([
      span("t", "turn", "turn", 0, 2000),
      span("t", "tool", "search_policies", 100, 300, { retrieval: first }),
      span("t", "tool", "search_policies", 900, 300, { retrieval: second }),
    ]);
    expect(t.retrieval?.chunks[0].id).toBe("payment-methods");
  });

  it("groups spans by trace_id, orders turns by start, computes offsets and total", () => {
    const spans = [
      span("t2", "turn", "turn", 5000, 900),
      span("t1", "turn", "turn", 0, 1500),
      span("t1", "guard", "G1", 10, 600),
      span("t1", "llm", "llm step 1", 620, 800),
    ];
    const turns = groupByTurn(spans);
    expect(turns.map((t) => t.turnId)).toEqual(["t1", "t2"]);
    const t1 = turns[0];
    expect(t1.totalMs).toBe(1500);
    expect(t1.bars.map((b) => [b.name, b.offsetMs, b.durationMs])).toEqual([
      ["turn", 0, 1500],
      ["G1", 10, 600],
      ["llm step 1", 620, 800],
    ]);
  });

  it("sums tokens and cost across model steps, guards and voice spans", () => {
    const turns = groupByTurn([
      span("t", "turn", "turn", 0, 2000),
      span("t", "guard", "G1", 0, 500, { input_tokens: 300, output_tokens: 10, cached_tokens: 0, cost_usd: 0.0001 }),
      span("t", "llm", "llm step 1", 500, 700, { input_tokens: 1200, output_tokens: 40, cached_tokens: 1024, cost_usd: 0.0005 }),
      span("t", "tts", "text-to-speech", 1300, 600, { characters: 80, cost_usd: 0.0032 }),
    ]);
    const t = turns[0];
    expect(t.tokens).toEqual({ input: 1500, output: 50, cached: 1024 });
    expect(t.costUsd).toBeCloseTo(0.0038, 6);
    expect(t.voiceCostUsd).toBeCloseTo(0.0032, 6);
  });

  it("a voice turn's end-of-turn bar starts before the server turn", () => {
    const turns = groupByTurn([
      span("v", "eou", "end of turn", 0, 460),
      span("v", "turn", "turn", 460, 1200),
      span("v", "tts", "text-to-speech", 1500, 700, { ttfb_ms: 230 }),
    ]);
    const bars = turns[0].bars.map((b) => [b.kind, b.offsetMs]);
    expect(bars).toEqual([["eou", 0], ["turn", 460], ["tts", 1500]]);
    expect(turns[0].isVoice).toBe(true);
    expect(turns[0].totalMs).toBe(2200);
  });

  it("extracts prompts per model step and every guard decision", () => {
    const turns = groupByTurn([
      span("t", "turn", "turn", 0, 3000),
      span("t", "guard", "G1", 0, 500, { intent: "in_scope", needs_account: false, needs_kb: true }),
      span("t", "tool", "search_policies", 500, 200, {
        ok: true, retrieval: { confidence: 0.93, band: "answer", chunks: [{ id: "refunds#x", cite: "c1", cosine: 0.66 }] },
      }),
      span("t", "tool", "issue_refund", 900, 10, { ok: false, error_code: "over_cap" }),
      span("t", "llm", "llm step 2", 1000, 600, { prompt: [{ role: "system", content: "You are…" }] }),
      span("t", "llm", "llm step 1", 700, 200, { prompt: [{ role: "system", content: "first" }] }),
      span("t", "guard", "G3", 1700, 500, { supported: true }),
    ]);
    const t = turns[0];
    expect(t.prompts.map((p) => p.step)).toEqual(["llm step 1", "llm step 2"]);
    expect(t.guards).toEqual([
      { layer: "G1", decision: "in_scope", detail: "needs knowledge base" },
      { layer: "G2", decision: "answer", detail: "confidence 0.93" },
      { layer: "G5", decision: "blocked: over cap", detail: "issue_refund" },
      { layer: "G3", decision: "supported", detail: undefined },
    ]);
    expect(t.retrieval?.chunks[0].id).toBe("refunds#x");
  });

  it("a voice answer's grounding check after speaking shows as G3, marked as such", () => {
    const turns = groupByTurn([
      span("v", "turn", "turn", 0, 1500),
      span("v", "guard", "G3 after speaking", 1600, 700, { supported: false }),
    ]);
    expect(turns[0].guards).toEqual([{ layer: "G3", decision: "unsupported", detail: "checked after speaking" }]);
  });

  it("speech-to-text slices are a cost, not part of a voice turn's timing", () => {
    // the mic streams the whole call: one ~5 s slice started before the customer finished, two came after
    const turns = groupByTurn([
      span("v", "stt", "speech-to-text", -4000, 5000, { cost_usd: 0.0004 }),
      span("v", "eou", "end of turn", 0, 500),
      span("v", "turn", "turn", 500, 1500, { ttft_ms: 900 }),
      span("v", "stt", "speech-to-text", 1000, 5000, { cost_usd: 0.0004 }),
      span("v", "stt", "speech-to-text", 6000, 5000, { cost_usd: 0.0004 }),
    ]);
    const t = turns[0];
    expect(t.bars.map((b) => [b.kind, b.offsetMs])).toEqual([["eou", 0], ["turn", 500]]);
    expect(t.totalMs).toBe(2000); // end of turn → reply done, not the 15 s the slices span
    expect(t.stt).toEqual({ slices: 3, seconds: 15, costUsd: expect.closeTo(0.0012, 6) });
    expect(t.costUsd).toBeCloseTo(0.0012, 6); // still counted in the cost
  });

  it("spans with no root turn (early voice metrics) still form a group", () => {
    const turns = groupByTurn([span("voice-abc", "stt", "speech-to-text", 0, 5000, { cost_usd: 0.0006 })]);
    expect(turns).toHaveLength(1);
    expect(turns[0].costUsd).toBeCloseTo(0.0006, 6);
  });
});

describe("firstAudio", () => {
  it("counts from end of speech to the first audio, filler included", async () => {
    const { firstAudio } = await import("./traces");
    const [t] = groupByTurn([
      span("v", "eou", "end of turn", 0, 500),
      span("v", "turn", "turn", 500, 1800),
      span("v", "tts", "first speech", 500, 350, { filler: true }),
      span("v", "tts", "text-to-speech", 850, 600, { ttfb_ms: 100 }),
    ]);
    expect(firstAudio(t)).toEqual({ ms: 950, filler: true }); // 500 end of turn + 350 filler + 100 synth
  });

  it("is undefined for chat turns", async () => {
    const { firstAudio } = await import("./traces");
    const [t] = groupByTurn([span("c", "turn", "turn", 0, 900, { ttft_ms: 700 })]);
    expect(firstAudio(t)).toBeUndefined();
  });
});
