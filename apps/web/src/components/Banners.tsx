"use client";

import { useEffect, useState } from "react";
import type { Banner } from "@/state/conversation";

function Countdown({ until, onDone }: { until: number; onDone: () => void }) {
  const [left, setLeft] = useState(() => Math.max(0, Math.ceil((until - Date.now()) / 1000)));
  useEffect(() => {
    const t = setInterval(() => {
      const l = Math.max(0, Math.ceil((until - Date.now()) / 1000));
      setLeft(l);
      if (l === 0) {
        clearInterval(t);
        onDone();
      }
    }, 250);
    return () => clearInterval(t);
  }, [until, onDone]);
  return <span className="tabular-nums">{left}s</span>;
}

export function Banners({ banners, onDismiss }: { banners: Banner[]; onDismiss: (id: string) => void }) {
  if (!banners.length) return null;
  return (
    <div className="pointer-events-none sticky top-0 z-10 flex flex-col gap-2 pb-2">
      {banners.map((b) => {
        const base = "rise pointer-events-auto flex items-center gap-3 rounded-lg border px-4 py-2.5 text-[13px] shadow-[0_1px_0_rgba(0,0,0,0.03)]";
        const close = (
          <button onClick={() => onDismiss(b.id)} className="ml-auto font-mono text-[12px] opacity-60 hover:opacity-100" aria-label="Dismiss">
            ✕
          </button>
        );
        switch (b.kind) {
          case "escalated":
            return (
              <div key={b.id} className={`${base} border-signal/40 bg-signal-soft text-ink`}>
                <span className="font-mono text-[11px] uppercase tracking-wider text-signal">Human handoff</span>
                <span>
                  Ticket <b className="font-mono">{b.ticketId}</b> opened · {b.reason.replace(/_/g, " ")}. A specialist will follow up by email.
                </span>
                {close}
              </div>
            );
          case "rate_limited":
            return (
              <div key={b.id} className={`${base} border-amber/40 bg-amber-soft text-amber`}>
                <span className="font-mono text-[11px] uppercase tracking-wider">Rate limited</span>
                <span>
                  High demand. You can send again in <Countdown until={b.until} onDone={() => onDismiss(b.id)} />.
                </span>
              </div>
            );
          case "busy":
            return (
              <div key={b.id} className={`${base} border-rule bg-card text-ink-2`}>
                <span className="font-mono text-[11px] uppercase tracking-wider text-muted">Session busy</span>
                <span>{b.message}</span>
                {close}
              </div>
            );
          case "info":
            return (
              <div key={b.id} className={`${base} border-rule bg-card text-ink-2`}>
                <span className="font-mono text-[11px] uppercase tracking-wider text-muted">Voice ended</span>
                <span>{b.message}</span>
                {close}
              </div>
            );
          case "budget":
          case "error":
            return (
              <div key={b.id} className={`${base} border-danger/30 bg-danger-soft text-danger`}>
                <span className="font-mono text-[11px] uppercase tracking-wider">{b.kind === "budget" ? "Limit reached" : "Error"}</span>
                <span>{b.message}</span>
                {close}
              </div>
            );
        }
      })}
    </div>
  );
}
