"use client";

import { useEffect, useRef } from "react";

const MAX = 2000;

export function Composer({
  value,
  onChange,
  onSend,
  disabled,
  reason,
}: {
  value: string;
  onChange: (v: string) => void;
  onSend: () => void;
  disabled: boolean;
  reason?: string;
}) {
  const ref = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "0px";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, [value]);
  useEffect(() => {
    if (!disabled) ref.current?.focus();
  }, [disabled]);

  const tooLong = value.length > MAX;
  const canSend = !disabled && value.trim().length > 0 && !tooLong;
  return (
    <div className="rounded-xl border border-rule bg-card p-2 shadow-[0_10px_30px_-18px_rgba(22,20,15,0.35)] focus-within:border-ink/30">
      <textarea
        ref={ref}
        rows={1}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            if (canSend) onSend();
          }
        }}
        placeholder={reason ?? "Ask about billing, refunds, your plan, login or sync…"}
        disabled={disabled}
        className="block w-full resize-none bg-transparent px-2 py-1.5 text-[14.5px] leading-relaxed text-ink outline-none placeholder:text-muted disabled:cursor-not-allowed"
      />
      <div className="flex items-center gap-3 px-2 pt-1">
        <span className="hidden font-mono text-[10.5px] text-muted sm:inline">Enter to send · Shift+Enter for a new line</span>
        <span className={`ml-auto font-mono text-[10.5px] tabular-nums ${tooLong ? "text-danger" : "text-muted"}`}>
          {value.length > MAX * 0.8 ? `${value.length}/${MAX}` : ""}
        </span>
        <button
          onClick={onSend}
          disabled={!canSend}
          className="rounded-md bg-ink px-3.5 py-1.5 font-mono text-[12px] text-paper transition-colors hover:bg-signal disabled:bg-rule disabled:text-muted"
        >
          Send ↵
        </button>
      </div>
    </div>
  );
}
