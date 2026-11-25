// The execution rail: every tool call in a turn as a station on a vertical line, with live status and timing.
import type { Step } from "@/state/conversation";

const TOOL_GLYPH: Record<string, string> = {
  verify_customer: "ID",
  get_account_overview: "AC",
  search_policies: "KB",
  issue_refund: "$",
  update_account_field: "ED",
  create_escalation_ticket: "↗",
};

const STATUS: Record<Step["status"], { dot: string; text: string; tag?: string }> = {
  running: { dot: "bg-signal pulse-dot", text: "text-ink" },
  ok: { dot: "bg-ok", text: "text-ink-2" },
  failed: { dot: "bg-danger", text: "text-danger", tag: "failed" },
  blocked: { dot: "bg-amber", text: "text-amber", tag: "blocked by policy" },
  confirm: { dot: "bg-amber", text: "text-amber", tag: "awaiting your confirmation" },
};

function ms(n?: number) {
  if (n == null) return "";
  return n >= 1000 ? `${(n / 1000).toFixed(1)}s` : `${Math.round(n)}ms`;
}

export function StepRail({ steps }: { steps: Step[] }) {
  if (!steps.length) return null;
  return (
    <ol className="relative mb-3 ml-[7px] border-l border-rule pl-4">
      {steps.map((s, i) => {
        const st = STATUS[s.status];
        return (
          <li key={i} className="rise relative py-[5px]" style={{ animationDelay: `${i * 40}ms` }}>
            <span className={`absolute -left-[21.5px] top-[11px] h-[9px] w-[9px] rounded-full ring-2 ring-card ${st.dot}`} />
            <div className="flex items-baseline gap-2 font-mono text-[12px] leading-5">
              <span className="w-6 shrink-0 text-center text-[10px] tracking-wider text-muted">{TOOL_GLYPH[s.name] ?? "··"}</span>
              <span className={`${s.status === "running" ? "sweep" : st.text}`}>
                {s.status === "running" ? s.label : s.label.replace("…", "")}
              </span>
              {st.tag && <span className="rounded-sm bg-amber-soft px-1.5 text-[10px] uppercase tracking-wide text-amber">{st.tag}</span>}
              <span className="ml-auto pl-3 tabular-nums text-muted">{ms(s.durationMs)}</span>
            </div>
            {s.summary && s.status !== "running" && (
              <div className={`ml-8 truncate font-mono text-[11px] ${s.status === "ok" ? "text-muted" : st.text}`}>{s.summary}</div>
            )}
          </li>
        );
      })}
    </ol>
  );
}
