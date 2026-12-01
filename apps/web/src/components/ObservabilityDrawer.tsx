"use client";
// Observability drawer: per-turn waterfall, the exact prompt each model step saw, tokens and estimated cost,
// and every guardrail decision. Fed live by /traces (chat and voice turns alike).
import { useEffect, useMemo, useState } from "react";
import type { Span } from "@/lib/events";
import { firstAudio, groupByTurn, type Bar, type PromptMessage, type TurnTrace } from "@/lib/traces";

const KIND_COLOR: Record<Bar["kind"], string> = {
  turn: "var(--ink)",
  llm: "var(--signal)",
  tool: "var(--ok)",
  retrieval: "var(--ok)",
  guard: "var(--amber)",
  stt: "#3f5f8f",
  eou: "#3f5f8f",
  tts: "#3f5f8f",
};
const KIND_LABEL: Record<Bar["kind"], string> = {
  turn: "turn",
  llm: "model",
  tool: "tool",
  retrieval: "search",
  guard: "guard",
  stt: "stt",
  eou: "end of turn",
  tts: "tts",
};

const LEGEND: Bar["kind"][] = ["llm", "tool", "guard", "turn"];
const LEGEND_VOICE: Bar["kind"][] = [...LEGEND, "tts"];

type Tab = "timeline" | "prompt" | "cost" | "guards";
const TABS: { id: Tab; label: string }[] = [
  { id: "timeline", label: "Timeline" },
  { id: "prompt", label: "Prompt trace" },
  { id: "cost", label: "Tokens & cost" },
  { id: "guards", label: "Guardrails" },
];

const ms = (v: number) => (v >= 1000 ? `${(v / 1000).toFixed(2)} s` : `${Math.round(v)} ms`);
const usd = (v: number) => `$${v < 0.01 ? v.toFixed(5) : v.toFixed(4)}`;
// The first word the customer sees: the turn span's ttft_ms (same number as the message footer). A voice turn's
// end-of-turn bar starts before the server turn, so add the turn's own offset.
const firstTokenMs = (t: TurnTrace) => {
  const turn = t.bars.find((b) => b.kind === "turn" && typeof b.attrs.ttft_ms === "number");
  return turn ? turn.offsetMs + (turn.attrs.ttft_ms as number) : undefined;
};

export function ObservabilityDrawer({ spans, live, onClose }: { spans: Span[]; live: boolean; onClose: () => void }) {
  const turns = useMemo(() => groupByTurn(spans), [spans]);
  const [tab, setTab] = useState<Tab>("timeline");
  const [picked, setPicked] = useState<string | null>(null); // null = follow the latest turn
  const turn = turns.find((t) => t.turnId === picked) ?? turns[turns.length - 1];
  const idx = turn ? turns.indexOf(turn) : -1;

  return (
    <aside
      className="fixed inset-0 z-40 flex flex-col bg-card md:static md:z-auto md:h-full md:w-[min(500px,100vw)] md:shrink-0 md:border-l md:border-rule"
      aria-label="Observability"
    >
      <div className="flex items-center gap-2 border-b border-rule px-4 py-2.5">
        <span className="font-mono text-[11px] uppercase tracking-[0.18em] text-ink">Observability</span>
        <span
          className={`h-1.5 w-1.5 rounded-full ${live ? "bg-ok" : "bg-muted"}`}
          title={live ? "Live: new spans stream in" : "Reconnecting…"}
        />
        {turns.length > 0 && (
          <div className="ml-auto flex items-center gap-1 font-mono text-[11px] text-muted">
            <button
              className="rounded px-1.5 py-0.5 hover:bg-paper-2 disabled:opacity-30"
              disabled={idx <= 0}
              onClick={() => setPicked(turns[idx - 1].turnId)}
              aria-label="Previous turn"
            >
              ‹
            </button>
            <span className="tabular-nums">
              turn {idx + 1}/{turns.length}
            </span>
            <button
              className="rounded px-1.5 py-0.5 hover:bg-paper-2 disabled:opacity-30"
              disabled={idx >= turns.length - 1}
              onClick={() => setPicked(idx + 1 === turns.length - 1 ? null : turns[idx + 1].turnId)}
              aria-label="Next turn"
            >
              ›
            </button>
            {picked && (
              <button
                className="ml-1 rounded border border-rule px-1.5 py-0.5 hover:border-ink/30"
                onClick={() => setPicked(null)}
              >
                latest
              </button>
            )}
          </div>
        )}
        <button
          onClick={onClose}
          className={`${turns.length ? "ml-2" : "ml-auto"} rounded px-1.5 font-mono text-[13px] text-muted hover:text-ink`}
          aria-label="Close observability drawer"
        >
          ×
        </button>
      </div>

      {!turn ? (
        <p className="p-6 text-[13px] text-muted">
          Send a message or start a call: each turn&apos;s trace appears here as it runs.
        </p>
      ) : (
        <>
          <Summary t={turn} />
          <div className="flex gap-1 border-b border-rule px-3" role="tablist">
            {TABS.map((x) => (
              <button
                key={x.id}
                role="tab"
                aria-selected={tab === x.id}
                onClick={() => setTab(x.id)}
                className={`-mb-px border-b-2 px-2.5 py-2 font-mono text-[11px] uppercase tracking-wider ${
                  tab === x.id ? "border-signal text-ink" : "border-transparent text-muted hover:text-ink-2"
                }`}
              >
                {x.label}
              </button>
            ))}
          </div>
          <div className="flex-1 overflow-y-auto px-4 py-3">
            {tab === "timeline" && <Timeline t={turn} />}
            {tab === "prompt" && <Prompts t={turn} />}
            {tab === "cost" && <Cost t={turn} turns={turns} />}
            {tab === "guards" && <Guards t={turn} />}
          </div>
        </>
      )}
    </aside>
  );
}

function Summary({ t }: { t: TurnTrace }) {
  const ttft = firstTokenMs(t);
  const audio = firstAudio(t);
  const cells: [string, string][] = [
    // voice: when the customer first hears the agent (a filler counts), next to when the answer itself starts
    audio ? [audio.filler ? "first audio · filler" : "first audio", ms(audio.ms)] : ["end to end", ms(t.totalMs)],
    [audio ? "first answer word" : "first token", ttft !== undefined ? ms(ttft) : "–"],
    ["tokens", `${t.tokens.input + t.tokens.output}`],
    ["est. cost", usd(t.costUsd)],
  ];
  return (
    <div className="grid grid-cols-4 border-b border-rule">
      {cells.map(([k, v]) => (
        <div key={k} className="border-r border-rule px-3 py-2 last:border-r-0">
          <div className="font-mono text-[9.5px] uppercase tracking-wider text-muted">{k}</div>
          <div className="mt-0.5 font-mono text-[14px] tabular-nums text-ink">{v}</div>
        </div>
      ))}
    </div>
  );
}

function Timeline({ t }: { t: TurnTrace }) {
  const [open, setOpen] = useState<string | null>(null);
  useEffect(() => setOpen(null), [t.turnId]);
  const total = Math.max(t.totalMs, 1);
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  return (
    <div>
      <div className="mb-1 flex items-center gap-3 font-mono text-[10px] text-muted">
        {t.isVoice && <span className="rounded bg-paper-2 px-1.5 py-0.5">🎙 voice turn</span>}
        {(t.isVoice ? LEGEND_VOICE : LEGEND).map((k) => (
          <span key={k} className="flex items-center gap-1">
            <span className="h-2 w-2 rounded-sm" style={{ background: KIND_COLOR[k] }} />
            {k === "tts" ? "voice" : KIND_LABEL[k]}
          </span>
        ))}
      </div>
      <div className="relative ml-[136px] mr-[58px] h-4 font-mono text-[9.5px] text-muted">
        {ticks.map((f) => (
          <span
            key={f}
            // phones: start, middle and end only (five labels collide at that width)
            className={`absolute whitespace-nowrap ${f === 0 ? "" : f === 1 ? "-translate-x-full" : "-translate-x-1/2"} ${
              f === 0.25 || f === 0.75 ? "hidden sm:inline" : ""
            }`}
            style={{ left: `${f * 100}%` }}
          >
            {ms(f * total)}
          </span>
        ))}
      </div>
      <ul className="flex flex-col">
        {t.bars.map((b) => {
          const left = (b.offsetMs / total) * 100;
          const width = Math.max((b.durationMs / total) * 100, 0.6);
          const ttft = b.kind === "llm" && typeof b.attrs.ttft_ms === "number" ? (b.attrs.ttft_ms as number) : undefined;
          return (
            <li key={b.id}>
              <button
                onClick={() => setOpen(open === b.id ? null : b.id)}
                className={`group flex w-full items-center py-[3px] text-left hover:bg-paper-2/60 ${open === b.id ? "bg-paper-2/60" : ""}`}
              >
                <span
                  className="w-[136px] shrink-0 truncate pr-2 font-mono text-[11px] text-ink-2"
                  style={{ paddingLeft: `${Math.min(b.depth, 3) * 10}px` }}
                  title={b.name}
                >
                  {b.name}
                </span>
                <span className="relative h-3.5 flex-1">
                  {ticks.slice(1, -1).map((f) => (
                    <span key={f} className="absolute inset-y-0 w-px bg-rule/70" style={{ left: `${f * 100}%` }} />
                  ))}
                  <span
                    className="absolute inset-y-0 rounded-[2px]"
                    style={{
                      left: `${left}%`,
                      width: `${width}%`,
                      background: KIND_COLOR[b.kind],
                      opacity: b.kind === "turn" ? 0.18 : 0.85,
                    }}
                  />
                  {ttft !== undefined && b.durationMs > 0 && (
                    <span
                      className="absolute -inset-y-0.5 w-[2px] bg-ink"
                      title={`first token at ${ms(ttft)}`}
                      style={{
                        left: `${((b.offsetMs + ttft) / total) * 100}%`,
                      }}
                    />
                  )}
                </span>
                <span className="w-[58px] shrink-0 text-right font-mono text-[10.5px] tabular-nums text-muted">
                  {ms(b.durationMs)}
                </span>
              </button>
              {open === b.id && <Attrs attrs={b.attrs} />}
            </li>
          );
        })}
      </ul>
      {t.stt && (
        <p className="mt-3 font-mono text-[10.5px] text-ink-2">
          Speech-to-text streamed for {Math.round(t.stt.seconds)} s ({t.stt.slices} × ~5 s) · ${t.stt.costUsd.toFixed(4)}
          <span className="text-muted"> · cost, not waiting time</span>
        </p>
      )}
      <p className="mt-3 font-mono text-[10px] leading-relaxed text-muted">
        Bars are offsets from the turn&apos;s first span (in voice, from when the customer stopped talking). The black tick on a model step marks its first token. Click a row for
        its attributes.
      </p>
    </div>
  );
}

const HIDDEN_ATTRS = new Set(["prompt", "retrieval"]);
function Attrs({ attrs }: { attrs: Record<string, unknown> }) {
  const rows = Object.entries(attrs).filter(([k]) => !HIDDEN_ATTRS.has(k));
  if (!rows.length) return <div className="mb-1 ml-[136px] font-mono text-[10.5px] text-muted">no attributes</div>;
  return (
    <dl className="mb-1.5 ml-[136px] grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 rounded border border-rule bg-paper/60 px-2 py-1.5 font-mono text-[10.5px]">
      {rows.map(([k, v]) => (
        <div key={k} className="contents">
          <dt className="text-muted">{k}</dt>
          <dd className="break-all text-ink-2">{typeof v === "object" ? JSON.stringify(v) : String(v)}</dd>
        </div>
      ))}
    </dl>
  );
}

function Prompts({ t }: { t: TurnTrace }) {
  if (!t.prompts.length)
    return <p className="text-[13px] text-muted">No model step in this turn (answered by a fixed reply or a guard).</p>;
  return (
    <div className="flex flex-col gap-2">
      {t.prompts.map((p, i) => (
        <details key={i} open={i === t.prompts.length - 1} className="rounded border border-rule bg-paper/40">
          <summary className="flex cursor-pointer items-center gap-2 px-3 py-2 font-mono text-[11px] text-ink">
            <span>{p.step}</span>
            {p.model && <span className="text-muted">{p.model}</span>}
            <span className="ml-auto text-muted">
              {p.messages.length} messages
              {p.ttftMs !== undefined ? ` · first token ${ms(p.ttftMs)}` : ""}
            </span>
          </summary>
          <ol className="flex flex-col gap-1.5 border-t border-rule px-3 py-2">
            {p.messages.map((m, j) => (
              <PromptLine key={j} m={m} />
            ))}
          </ol>
        </details>
      ))}
      <p className="font-mono text-[10px] text-muted">
        Exactly what each model call received. Long messages are truncated; PINs and emails are redacted before storage.
      </p>
    </div>
  );
}

function PromptLine({ m }: { m: PromptMessage }) {
  const tone = m.role === "system" ? "text-muted" : m.role === "user" ? "text-ink" : m.role === "tool" ? "text-ok" : "text-ink-2";
  return (
    <li className="font-mono text-[11px] leading-relaxed">
      <span className="mr-2 inline-block w-[62px] uppercase tracking-wider text-muted">{m.role}</span>
      {m.content &&
        (m.content.length > 220 ? (
          // long messages (the system prompt) fold to a preview so the conversation part stays in view
          <details className="inline">
            <summary className={`inline cursor-pointer ${tone}`}>
              {m.content.slice(0, 140).replace(/\s+/g, " ")}… <span className="text-muted">({m.content.length} chars)</span>
            </summary>
            <span className={`block whitespace-pre-wrap break-words ${tone}`}>{m.content}</span>
          </details>
        ) : (
          <span className={`whitespace-pre-wrap break-words ${tone}`}>{m.content}</span>
        ))}
      {m.tool_calls?.map((c, k) => (
        <div key={k} className="ml-[70px] text-signal">
          → {c.name}({c.args})
        </div>
      ))}
    </li>
  );
}

function Cost({ t, turns }: { t: TurnTrace; turns: TurnTrace[] }) {
  const rows = t.bars.filter((b) => typeof b.attrs.cost_usd === "number" || typeof b.attrs.input_tokens === "number");
  const session = turns.reduce(
    (a, x) => ({
      cost: a.cost + x.costUsd,
      voice: a.voice + x.voiceCostUsd,
      inp: a.inp + x.tokens.input,
      out: a.out + x.tokens.output,
      cached: a.cached + x.tokens.cached,
    }),
    { cost: 0, voice: 0, inp: 0, out: 0, cached: 0 },
  );
  const cachedPct = t.tokens.input ? Math.round((t.tokens.cached / t.tokens.input) * 100) : 0;
  return (
    <div className="flex flex-col gap-4">
      <table className="w-full font-mono text-[11px]">
        <thead className="text-left text-[9.5px] uppercase tracking-wider text-muted">
          <tr>
            <th className="pb-1 font-normal">step</th>
            <th className="pb-1 text-right font-normal">in</th>
            <th className="pb-1 text-right font-normal">cached</th>
            <th className="pb-1 text-right font-normal">out</th>
            <th className="pb-1 text-right font-normal">est. $</th>
          </tr>
        </thead>
        <tbody className="tabular-nums">
          {rows.map((b) => (
            <tr key={b.id} className="border-t border-rule/70">
              <td className="py-1 text-ink-2">
                {b.name}
                <span className="ml-1 text-muted">
                  {typeof b.attrs.model === "string"
                    ? b.attrs.model
                    : typeof b.attrs.characters === "number"
                      ? `${b.attrs.characters} chars`
                      : ""}
                </span>
              </td>
              <td className="py-1 text-right">{typeof b.attrs.input_tokens === "number" ? b.attrs.input_tokens : "–"}</td>
              <td className="py-1 text-right text-muted">
                {typeof b.attrs.cached_tokens === "number" ? b.attrs.cached_tokens : "–"}
              </td>
              <td className="py-1 text-right">{typeof b.attrs.output_tokens === "number" ? b.attrs.output_tokens : "–"}</td>
              <td className="py-1 text-right">{typeof b.attrs.cost_usd === "number" ? usd(b.attrs.cost_usd) : "–"}</td>
            </tr>
          ))}
          <tr className="border-t border-ink/40 text-ink">
            <td className="py-1">
              this turn <span className="text-muted">({cachedPct}% input cached)</span>
            </td>
            <td className="py-1 text-right">{t.tokens.input}</td>
            <td className="py-1 text-right text-muted">{t.tokens.cached}</td>
            <td className="py-1 text-right">{t.tokens.output}</td>
            <td className="py-1 text-right">{usd(t.costUsd)}</td>
          </tr>
        </tbody>
      </table>
      <div className="rounded border border-rule bg-paper/50 px-3 py-2 font-mono text-[11px] text-ink-2">
        <div className="text-[9.5px] uppercase tracking-wider text-muted">session · {turns.length} turns</div>
        <div className="mt-1 tabular-nums">
          {usd(session.cost)} total
          {session.voice > 0 ? ` (voice ${usd(session.voice)})` : ""} · {session.inp} in / {session.out} out ·{" "}
          {session.inp ? Math.round((session.cached / session.inp) * 100) : 0}% cached
        </div>
      </div>
      <p className="font-mono text-[10px] text-muted">
        Estimated from list prices in pricing.yaml × the token and character counts the providers report.
      </p>
    </div>
  );
}

const DECISION_TONE = (d: string) =>
  /blocked|unsupported|escalate|out_of_scope|declin|injection|refuse/.test(d)
    ? "bg-danger-soft text-danger"
    : /confirm|verify|clarify/.test(d)
      ? "bg-amber-soft text-amber"
      : "bg-paper-2 text-ok";

const LAYER_NAME: Record<string, string> = {
  G1: "scope + intent",
  G2: "retrieval confidence",
  G3: "grounding check",
  G5: "action policy gate",
};

function Guards({ t }: { t: TurnTrace }) {
  return (
    <div className="flex flex-col gap-4">
      {t.guards.length === 0 ? (
        <p className="text-[13px] text-muted">No guard decisions recorded for this turn.</p>
      ) : (
        <ul className="flex flex-col divide-y divide-rule/70">
          {t.guards.map((g, i) => (
            <li key={i} className="flex items-center gap-3 py-1.5 font-mono text-[11px]">
              <span className="w-7 text-ink">{g.layer}</span>
              <span className="w-[140px] text-muted">{LAYER_NAME[g.layer] ?? ""}</span>
              <span className={`rounded px-1.5 py-0.5 ${DECISION_TONE(g.decision)}`}>{g.decision}</span>
              {g.detail && <span className="truncate text-muted">{g.detail}</span>}
            </li>
          ))}
        </ul>
      )}
      {t.retrieval && (
        <div>
          <div className="mb-1 font-mono text-[9.5px] uppercase tracking-wider text-muted">
            retrieved chunks · confidence {t.retrieval.confidence.toFixed(2)} → {t.retrieval.band}
          </div>
          <ul className="flex flex-col gap-1">
            {t.retrieval.chunks.map((c) => (
              <li key={c.id} className="flex items-center gap-2 font-mono text-[11px]">
                <span className="w-7 text-muted">{c.cite}</span>
                <span className="flex-1 truncate text-ink-2" title={c.id}>
                  {c.id}
                </span>
                <span className="relative h-1.5 w-16 rounded bg-paper-2">
                  <span
                    className="absolute inset-y-0 left-0 rounded bg-ok"
                    style={{
                      width: `${Math.max(0, Math.min(1, c.cosine)) * 100}%`,
                    }}
                  />
                </span>
                <span className="w-9 text-right tabular-nums text-muted">{c.cosine.toFixed(2)}</span>
              </li>
            ))}
          </ul>
          <p className="mt-2 font-mono text-[10px] text-muted">
            Confidence bands: below 0.40 escalate to a human, 0.40–0.70 answer only after the grounding check, above 0.70 answer.
          </p>
        </div>
      )}
    </div>
  );
}
