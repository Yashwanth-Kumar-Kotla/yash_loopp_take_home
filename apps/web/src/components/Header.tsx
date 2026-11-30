"use client";

import { useEffect, useRef, useState } from "react";
import type { Persona } from "@/lib/api";

function useClickOutside(open: boolean, close: () => void) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const h = (e: MouseEvent) => ref.current && !ref.current.contains(e.target as Node) && close();
    document.addEventListener("mousedown", h);
    return () => document.removeEventListener("mousedown", h);
  }, [open, close]);
  return ref;
}

const TIER_TONE: Record<string, string> = { free: "text-muted", pro: "text-ink", enterprise: "text-signal" };

export function PersonaPicker({ personas, onUse }: { personas: Persona[]; onUse: (p: Persona) => void }) {
  const [open, setOpen] = useState(false);
  const ref = useClickOutside(open, () => setOpen(false));
  return (
    <div ref={ref} className="relative">
      <button
        onClick={() => setOpen((o) => !o)}
        className="whitespace-nowrap rounded-md border border-rule bg-card px-3 py-1.5 font-mono text-[12px] text-ink-2 hover:border-ink/30"
      >
        <span className="sm:hidden">Customers ▾</span>
        <span className="hidden sm:inline">Demo customers ▾</span>
      </button>
      {open && (
        <div className="rise fixed inset-x-3 top-[104px] z-40 rounded-lg md:absolute md:inset-x-auto md:right-0 md:top-auto md:z-20 md:mt-2 md:w-[380px] border border-rule bg-card p-1.5 shadow-[0_12px_40px_-12px_rgba(22,20,15,0.25)]">
          <div className="px-2.5 pb-1.5 pt-1 font-mono text-[10.5px] uppercase tracking-wider text-muted">
            Seeded accounts · click to introduce yourself
          </div>
          {personas.map((p) => (
            <button
              key={p.email}
              onClick={() => {
                onUse(p);
                setOpen(false);
              }}
              className="flex w-full items-center gap-3 rounded-md px-2.5 py-2 text-left hover:bg-paper"
            >
              <div className="min-w-0 flex-1">
                <div className="text-[13px] text-ink">{p.name}</div>
                <div className="truncate font-mono text-[11px] text-muted">{p.email}</div>
              </div>
              <div className="text-right font-mono text-[11px]">
                <div className={TIER_TONE[p.tier]}>{p.tier}</div>
                <div className={p.contract_status === "active" ? "text-muted" : "text-danger"}>{p.contract_status}</div>
              </div>
              <div className="rounded border border-rule px-1.5 font-mono text-[11px] text-ink-2">PIN {p.pin}</div>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

const CHAOS: { key: "fail_next_tool" | "llm_timeout_next" | "rate_limit_next"; label: string; hint: string }[] = [
  { key: "fail_next_tool", label: "Fail next tool", hint: "reads retry once; writes never retry" },
  { key: "llm_timeout_next", label: "Model timeout", hint: "next model call times out" },
  { key: "rate_limit_next", label: "Provider 429", hint: "next model call is rate limited" },
];

export function ChaosMenu({
  onArm,
  onReset,
}: {
  onArm: (key: (typeof CHAOS)[number]["key"]) => Promise<void>;
  onReset: () => Promise<void>;
}) {
  const [open, setOpen] = useState(false);
  const [armed, setArmed] = useState<string | null>(null);
  const ref = useClickOutside(open, () => setOpen(false));
  return (
    <div ref={ref} className="relative">
      <button
        onClick={() => setOpen((o) => !o)}
        className={`whitespace-nowrap rounded-md border px-3 py-1.5 font-mono text-[12px] ${armed ? "border-signal/50 bg-signal-soft text-signal" : "border-rule bg-card text-ink-2 hover:border-ink/30"}`}
      >
        {armed ? "Chaos armed" : "Chaos"} ▾
      </button>
      {open && (
        <div className="rise fixed inset-x-3 top-[104px] z-40 rounded-lg md:absolute md:inset-x-auto md:right-0 md:top-auto md:z-20 md:mt-2 md:w-[300px] border border-rule bg-card p-1.5 shadow-[0_12px_40px_-12px_rgba(22,20,15,0.25)]">
          <div className="px-2.5 pb-1.5 pt-1 font-mono text-[10.5px] uppercase tracking-wider text-muted">
            Demo failure injection · fires once
          </div>
          {CHAOS.map((c) => (
            <button
              key={c.key}
              onClick={async () => {
                await onArm(c.key);
                setArmed(c.label);
                setOpen(false);
              }}
              className="w-full rounded-md px-2.5 py-2 text-left hover:bg-paper"
            >
              <div className="text-[13px] text-ink">{c.label}</div>
              <div className="font-mono text-[11px] text-muted">{c.hint}</div>
            </button>
          ))}
          <div className="mx-2.5 my-1 border-t border-rule" />
          <button
            onClick={async () => {
              await onReset();
              setArmed(null);
              setOpen(false);
            }}
            className="w-full rounded-md px-2.5 py-2 text-left hover:bg-paper"
          >
            <div className="text-[13px] text-ink">Reset demo data</div>
            <div className="font-mono text-[11px] text-muted">clears refunds + tickets, starts a new chat</div>
          </button>
        </div>
      )}
    </div>
  );
}

export function ModeToggle({ mode, onChange, voiceReady }: { mode: "text" | "voice"; onChange: (m: "text" | "voice") => void; voiceReady: boolean }) {
  return (
    <div className="flex rounded-md border border-rule bg-card p-0.5 font-mono text-[12px]">
      {(["text", "voice"] as const).map((m) => (
        <button
          key={m}
          disabled={m === "voice" && !voiceReady}
          onClick={() => onChange(m)}
          title={m === "voice" && !voiceReady ? "Available when the agent is idle" : undefined}
          className={`rounded-[5px] px-3 py-1 ${mode === m ? "bg-ink text-paper" : "text-ink-2 hover:text-ink"} disabled:cursor-not-allowed disabled:opacity-40`}
        >
          {m === "text" ? "Chat" : "Voice"}
        </button>
      ))}
    </div>
  );
}

export function SessionMeter({ turns, costUsd, inputTokens, cachedTokens }: { turns: number; costUsd: number; inputTokens: number; cachedTokens: number }) {
  const cachedPct = inputTokens ? Math.round((cachedTokens / inputTokens) * 100) : 0;
  return (
    <div className="hidden items-center gap-3 font-mono text-[11px] text-muted md:flex" title="Estimated session cost (pricing.yaml)">
      <span>{turns} turns</span>
      <span className="text-ink-2">${costUsd.toFixed(4)}</span>
      <span>{cachedPct}% cached</span>
    </div>
  );
}
