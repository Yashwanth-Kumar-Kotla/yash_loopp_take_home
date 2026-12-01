// Turns the raw span stream (/traces SSE: chat and voice) into what the observability drawer shows:
// a waterfall per turn, tokens and cost, the exact prompt per model step, and every guard decision.
import { FAILURE_CODES, type Span } from "./events";

export type Bar = {
  id: string;
  kind: Span["kind"];
  name: string;
  offsetMs: number;
  durationMs: number;
  depth: number;
  attrs: Record<string, unknown>;
};

export type PromptMessage = {
  role: string;
  content?: string;
  tool_calls?: { name: string; args: string }[];
  tool_call_id?: string;
};

export type GuardRow = { layer: string; decision: string; detail?: string };

export type Retrieval = {
  confidence: number;
  band: string;
  chunks: { id: string; cite: string; cosine: number }[];
};

export type TurnTrace = {
  turnId: string;
  startedAt: number;
  totalMs: number;
  isVoice: boolean;
  bars: Bar[];
  tokens: { input: number; output: number; cached: number };
  costUsd: number;
  voiceCostUsd: number;
  guards: GuardRow[];
  prompts: { step: string; model?: string; ttftMs?: number; messages: PromptMessage[] }[];
  retrieval?: Retrieval;
  // Speech-to-text streams the whole call and reports usage in ~5 s slices: a cost, not a wait.
  stt?: { slices: number; seconds: number; costUsd: number };
};

const VOICE_KINDS = new Set(["stt", "eou", "tts"]);
const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : 0);

function depthOf(s: Span, byId: Map<string, Span>): number {
  let d = 0;
  let cur = s.parent_id ? byId.get(s.parent_id) : undefined;
  while (cur && d < 10) {
    d++;
    cur = cur.parent_id ? byId.get(cur.parent_id) : undefined;
  }
  return d;
}

function guardRows(spans: Span[]): GuardRow[] {
  const rows: { at: number; row: GuardRow }[] = [];
  for (const s of spans) {
    const at = Date.parse(s.started_at);
    const a = s.attrs;
    if (s.kind === "guard" && s.name === "G1") {
      const flags = [a.needs_account ? "needs account" : null, a.needs_kb ? "needs knowledge base" : null]
        .filter(Boolean)
        .join(" · ");
      rows.push({ at, row: { layer: "G1", decision: String(a.intent ?? "?"), detail: flags || undefined } });
    } else if (s.kind === "guard" && (s.name === "G3" || s.name === "G3 after speaking")) {
      // voice checks a middle-band answer after it is spoken (holding it cost seconds of silence)
      const after = s.name !== "G3";
      rows.push({
        at,
        row: { layer: "G3", decision: a.supported ? "supported" : "unsupported", detail: after ? "checked after speaking" : undefined },
      });
    } else if (s.kind === "tool" && s.name === "search_policies" && a.retrieval) {
      const r = a.retrieval as Retrieval;
      rows.push({ at, row: { layer: "G2", decision: r.band, detail: `confidence ${r.confidence.toFixed(2)}` } });
    } else if (s.kind === "tool" && typeof a.error_code === "string" && !FAILURE_CODES.has(a.error_code)) {
      const code = a.error_code;
      const decision = code === "needs_confirmation" ? "needs confirmation" : `blocked: ${code.replace(/_/g, " ")}`;
      rows.push({ at, row: { layer: "G5", decision, detail: s.name } });
    }
  }
  return rows.sort((x, y) => x.at - y.at).map((r) => r.row);
}

export function groupByTurn(spans: Span[]): TurnTrace[] {
  const groups = new Map<string, Span[]>();
  for (const s of spans) {
    const g = groups.get(s.trace_id);
    if (g) g.push(s);
    else groups.set(s.trace_id, [s]);
  }

  const turns: TurnTrace[] = [];
  for (const [turnId, group] of groups) {
    const byId = new Map(group.map((s) => [s.id, s]));
    // Speech-to-text slices are left out of the timing: they cover the whole call (one per ~5 s, filed under
    // whichever turn is current), so they started before the customer finished and stretched every voice
    // turn. Without them a voice turn starts at its end-of-turn bar: when the customer stopped talking.
    const sttSpans = group.filter((s) => s.kind === "stt");
    const timed = sttSpans.length < group.length ? group.filter((s) => s.kind !== "stt") : group;
    const start = Math.min(...timed.map((s) => Date.parse(s.started_at)));
    const end = Math.max(...timed.map((s) => Date.parse(s.started_at) + s.duration_ms));
    const bars: Bar[] = timed
      .map((s) => ({
        id: s.id,
        kind: s.kind,
        name: s.name,
        offsetMs: Date.parse(s.started_at) - start,
        durationMs: s.duration_ms,
        depth: depthOf(s, byId),
        attrs: s.attrs,
      }))
      .sort((a, b) => a.offsetMs - b.offsetMs || a.depth - b.depth);

    const tokenSpans = group.filter((s) => s.kind === "llm" || s.kind === "guard");
    const tokens = {
      input: tokenSpans.reduce((t, s) => t + num(s.attrs.input_tokens), 0),
      output: tokenSpans.reduce((t, s) => t + num(s.attrs.output_tokens), 0),
      cached: tokenSpans.reduce((t, s) => t + num(s.attrs.cached_tokens), 0),
    };
    const costUsd = group.filter((s) => s.kind !== "turn").reduce((t, s) => t + num(s.attrs.cost_usd), 0);
    const voiceCostUsd = group.filter((s) => VOICE_KINDS.has(s.kind)).reduce((t, s) => t + num(s.attrs.cost_usd), 0);

    const prompts = group
      .filter((s) => s.kind === "llm" && Array.isArray(s.attrs.prompt))
      .sort((a, b) => Date.parse(a.started_at) - Date.parse(b.started_at))
      .map((s) => ({
        step: s.name,
        model: typeof s.attrs.model === "string" ? s.attrs.model : undefined,
        ttftMs: typeof s.attrs.ttft_ms === "number" ? s.attrs.ttft_ms : undefined,
        messages: s.attrs.prompt as PromptMessage[],
      }));

    // The last search: when a turn searches twice, the answer's citations come from the second one.
    const search = group.findLast((s) => s.kind === "tool" && s.name === "search_policies" && s.attrs.retrieval);
    turns.push({
      turnId,
      startedAt: start,
      totalMs: end - start,
      isVoice: group.some((s) => VOICE_KINDS.has(s.kind)),
      bars,
      tokens,
      costUsd,
      voiceCostUsd,
      guards: guardRows(group),
      prompts,
      retrieval: search ? (search.attrs.retrieval as Retrieval) : undefined,
      stt:
        timed !== group
          ? {
              slices: sttSpans.length,
              seconds: sttSpans.reduce((t, s) => t + s.duration_ms, 0) / 1000,
              costUsd: sttSpans.reduce((t, s) => t + num(s.attrs.cost_usd), 0),
            }
          : undefined,
    });
  }
  return turns.sort((a, b) => a.startedAt - b.startedAt);
}

// Voice: from the moment the customer stopped speaking to the moment the agent's voice starts, filler or
// answer. "first speech" is when the first words went to text-to-speech; add text-to-speech's own first-byte
// time. Measured from the end-of-turn bar, which starts when speech ended.
export function firstAudio(t: TurnTrace): { ms: number; filler: boolean } | undefined {
  const speech = t.bars.find((b) => b.kind === "tts" && b.name === "first speech");
  if (!speech) return undefined;
  const handedOff = speech.offsetMs + speech.durationMs;
  const synth = t.bars.find(
    (b) => b.kind === "tts" && b.name !== "first speech" && typeof b.attrs.ttfb_ms === "number" && b.offsetMs >= speech.offsetMs,
  );
  const start = t.bars.find((b) => b.kind === "eou")?.offsetMs ?? t.bars.find((b) => b.kind === "turn")?.offsetMs ?? 0;
  const ttfb = synth ? (synth.attrs.ttfb_ms as number) : 0;
  return { ms: handedOff + ttfb - start, filler: speech.attrs.filler === true };
}
