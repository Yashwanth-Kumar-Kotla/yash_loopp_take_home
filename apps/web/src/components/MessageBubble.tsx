import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { GuardInfo, UiMessage } from "@/state/conversation";
import { StepRail } from "./StepRail";

// "[c1]" → markdown link "#cite-1", rendered below as a small superscript tag
const withCiteLinks = (t: string) => t.replace(/\[c(\d+)\]/g, "[$1](#cite-$1)");

function prettyChunk(id: string) {
  const [doc, anchor = ""] = id.split("#");
  return `${doc.replace(/-/g, " ")} › ${anchor.replace(/~\d+$/, "").replace(/[-/]/g, " ")}`;
}

function guardLabel(g: GuardInfo): string | null {
  if (g.layer === "G1" && g.decision === "decline") return `G1 declined · ${g.detail ?? "off-topic"}`;
  if (g.layer === "G2") return `G2 ${g.decision} · ${g.score?.toFixed(2)}`;
  if (g.layer === "G3") return `G3 ${g.decision}`;
  if (g.layer === "G4") return `G4 ${g.decision.replace(/_/g, " ")}`;
  if (g.layer === "G5") return `G5 ${g.decision.replace("blocked:", "blocked · ").replace(/_/g, " ")}`;
  return null;
}

const GUARD_TONE: Record<string, string> = {
  G1: "border-ink/20 text-ink-2",
  G2: "border-rule text-muted",
  G3: "border-rule text-muted",
  G4: "border-amber/40 text-amber",
  G5: "border-amber/40 text-amber",
};

export function MessageBubble({
  m,
  tracedCostUsd,
  onRetry,
}: {
  m: UiMessage;
  tracedCostUsd?: number; // the turn's full traced cost, the same number the drawer shows
  onRetry?: () => void;
}) {
  if (m.role === "user") {
    return (
      <div className="rise flex justify-end">
        <div className="max-w-[78%] whitespace-pre-wrap rounded-[14px] rounded-br-[4px] bg-ink px-4 py-2.5 text-[14.5px] leading-relaxed text-paper">
          {m.mode === "voice" && <span className="mr-1.5 font-mono text-[11px] text-signal">●mic</span>}
          {m.text}
        </div>
      </div>
    );
  }

  const streaming = m.status === "streaming";
  const guards = m.guards.map((g) => [g, guardLabel(g)] as const).filter(([, l]) => l);
  return (
    <div className="rise flex gap-3">
      <div className="mt-1 flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-rule bg-card font-display text-[15px] italic text-ink">
        n
      </div>
      <div className="min-w-0 flex-1">
        <StepRail steps={m.steps} />
        {m.statusLabel && <div className="sweep mb-2 font-mono text-[12px]">{m.statusLabel}</div>}
        {streaming && !m.text && !m.steps.length && !m.statusLabel && (
          <div className="sweep font-mono text-[12px]">Understanding your question…</div>
        )}
        {m.text && (
          <div className={`prose-agent text-[14.5px] leading-[1.65] text-ink-2 ${streaming ? "caret" : ""}`}>
            <ReactMarkdown
              remarkPlugins={[remarkGfm]}
              components={{
                a: ({ href, children }) =>
                  href?.startsWith("#cite-") ? (
                    <sup className="mx-[1px] rounded-[3px] border border-rule bg-card px-[3px] font-mono text-[9.5px] text-muted">
                      c{children}
                    </sup>
                  ) : (
                    <a href={href} className="underline decoration-rule underline-offset-2" target="_blank" rel="noreferrer">
                      {children}
                    </a>
                  ),
              }}
            >
              {withCiteLinks(m.text)}
            </ReactMarkdown>
          </div>
        )}
        {m.error && (
          <div className="mt-2 flex items-center gap-3 rounded-md border border-danger/30 bg-danger-soft px-3 py-2 font-mono text-[12px] text-danger">
            <span>{m.error}</span>
            {m.retryable && onRetry && (
              <button onClick={onRetry} className="ml-auto rounded border border-danger/40 px-2 py-0.5 hover:bg-danger hover:text-paper">
                Retry
              </button>
            )}
          </div>
        )}
        {(m.citations.length > 0 || m.meta || guards.length > 0) && (
          <div className="mt-2.5 flex flex-wrap items-center gap-x-2 gap-y-1.5 font-mono text-[10.5px] text-muted">
            {m.citations.map((c) => (
              <span key={c.tag} className="rounded-[3px] border border-rule bg-card px-1.5 py-[1px]" title={c.id}>
                <span className="text-ink-2">{c.tag}</span> {prettyChunk(c.id)}
              </span>
            ))}
            {guards.map(([g, label], i) => (
              <span key={i} className={`rounded-[3px] border px-1.5 py-[1px] ${GUARD_TONE[g.layer]}`}>
                {label}
              </span>
            ))}
            {m.meta && (
              // When the customer first heard (voice) or saw (chat) something, and the cost. Totals and
              // per-stage timing are in the observability drawer.
              <span className="ml-auto tabular-nums">
                {m.mode === "voice" && m.firstAudio ? (
                  <span title="From when you stopped talking to the first audio you heard">
                    first audio {secs(m.firstAudio.ms)}
                    {m.firstAudio.filler && (
                      <span title="The first audio was a filler while a tool or check ran"> · filler</span>
                    )}
                  </span>
                ) : (
                  <span title="From sending the message to the first word on screen">
                    first word {m.meta.ttftMs != null ? secs(m.meta.ttftMs) : "–"}
                  </span>
                )}
                {` · $${Math.max(tracedCostUsd ?? 0, m.meta.costUsd).toFixed(5)}`}
              </span>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

function secs(ms: number): string {
  return ms < 1000 ? `${Math.round(ms)}ms` : `${(ms / 1000).toFixed(2)}s`;
}
