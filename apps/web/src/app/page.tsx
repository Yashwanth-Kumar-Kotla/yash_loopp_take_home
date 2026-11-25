"use client";

import { useCallback, useEffect, useReducer, useRef, useState } from "react";
import { Banners } from "@/components/Banners";
import { Composer } from "@/components/Composer";
import { ChaosMenu, ModeToggle, PersonaPicker, SessionMeter } from "@/components/Header";
import { MessageBubble } from "@/components/MessageBubble";
import { ApiError, chaosEnabled, createSession, getPersonas, resetDemo, setChaos, streamChat, type Persona } from "@/lib/api";
import { initialState, reduce } from "@/state/conversation";

const SESSION_KEY = "nimbus.session";

const STARTERS = [
  { label: "Policy question", text: "How much can I get refunded on the Pro plan?" },
  { label: "Refund chain", text: "Hi, I'm pro.priya@example.com, PIN 2222. Please refund my most recent order." },
  { label: "Over the cap", text: "I'm ent.eli@example.com, PIN 3333. Please refund $900 on order ORD-2150." },
  { label: "Off-topic", text: "Explain RAG to me" },
  { label: "Human, please", text: "I want to talk to a human" },
];

export default function Console() {
  const [state, dispatch] = useReducer(reduce, initialState);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [personas, setPersonas] = useState<Persona[]>([]);
  const [chaos, setChaosOn] = useState(false);
  const [draft, setDraft] = useState("");
  const [bootError, setBootError] = useState<string | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const abort = useRef<AbortController | null>(null);

  const newSession = useCallback(async () => {
    const { session_id } = await createSession();
    sessionStorage.setItem(SESSION_KEY, session_id);
    setSessionId(session_id);
    dispatch({ type: "reset" });
  }, []);

  useEffect(() => {
    (async () => {
      try {
        const saved = sessionStorage.getItem(SESSION_KEY);
        if (saved) setSessionId(saved);
        else await newSession();
        setPersonas(await getPersonas());
        setChaosOn(await chaosEnabled());
      } catch {
        setBootError("Can't reach the agent API. Is it running?");
      }
    })();
  }, [newSession]);

  useEffect(() => {
    scroller.current?.scrollTo({ top: scroller.current.scrollHeight, behavior: "smooth" });
  }, [state.messages]);

  const send = useCallback(
    async (text: string) => {
      if (!sessionId || state.busy || !text.trim()) return;
      const turnId = crypto.randomUUID();
      dispatch({ type: "user_sent", turnId, text: text.trim() });
      setDraft("");
      abort.current = new AbortController();
      try {
        await streamChat(sessionId, turnId, text.trim(), (ev) => dispatch({ type: "event", turnId, ev }), abort.current.signal);
      } catch (e) {
        if (e instanceof ApiError && e.status === 404) {
          await newSession(); // the stored session no longer exists (e.g. DB reset): start fresh
          return;
        }
        const err = e instanceof ApiError ? e : new ApiError(0, "Connection lost. Please try again.");
        dispatch({ type: "request_failed", turnId, status: err.status, message: err.message, retryAfter: err.retryAfter });
      }
    },
    [sessionId, state.busy, newSession],
  );

  const rateLimited = state.banners.some((b) => b.kind === "rate_limited");
  const lastUser = [...state.messages].reverse().find((m) => m.role === "user");

  return (
    <div className="paper-bg flex h-screen flex-col">
      <header className="flex items-center gap-4 border-b border-rule bg-paper/80 px-6 py-3 backdrop-blur">
        <div className="flex items-baseline gap-2.5">
          <span className="font-display text-[26px] leading-none tracking-tight text-ink">Nimbus</span>
          <span className="font-mono text-[11px] uppercase tracking-[0.18em] text-muted">support agent</span>
          <span className={`ml-1 h-1.5 w-1.5 self-center rounded-full ${state.busy ? "bg-signal pulse-dot" : "bg-ok"}`} />
        </div>
        <div className="ml-auto flex items-center gap-2.5">
          <SessionMeter {...state.usage} />
          <PersonaPicker personas={personas} onUse={(p) => setDraft(`Hi, I'm ${p.email}, PIN ${p.pin}. `)} />
          {chaos && sessionId && (
            <ChaosMenu
              onArm={async (k) => void (await setChaos(sessionId, { [k]: true }))}
              onReset={async () => {
                await resetDemo();
                await newSession();
              }}
            />
          )}
          <ModeToggle mode={state.mode} onChange={(mode) => dispatch({ type: "mode", mode })} voiceReady={false} />
          <button
            onClick={() => void newSession()}
            disabled={state.busy}
            className="rounded-md border border-rule bg-card px-3 py-1.5 font-mono text-[12px] text-ink-2 hover:border-ink/30 disabled:opacity-40"
            title="Start a new conversation"
          >
            New
          </button>
        </div>
      </header>

      <main ref={scroller} className="flex-1 overflow-y-auto">
        <div className="mx-auto flex min-h-full max-w-[760px] flex-col px-6 pb-6 pt-6">
          <Banners banners={state.banners} onDismiss={(id) => dispatch({ type: "dismiss_banner", id })} />

          {state.messages.length === 0 ? (
            <div className="rise my-auto py-16">
              <p className="font-mono text-[11px] uppercase tracking-[0.2em] text-signal">Agent console</p>
              <h1 className="mt-3 font-display text-[44px] leading-[1.05] text-ink">
                Support that <em>checks</em> before it acts.
              </h1>
              <p className="mt-4 max-w-[520px] text-[15px] leading-relaxed text-ink-2">
                Every answer is grounded in Nimbus policy, every action passes a policy gate, and you watch each step happen
                on the rail. Try a scenario:
              </p>
              <div className="mt-7 grid gap-2 sm:grid-cols-2">
                {STARTERS.map((s, i) => (
                  <button
                    key={s.label}
                    onClick={() => void send(s.text)}
                    disabled={!sessionId}
                    className="rise group rounded-lg border border-rule bg-card px-4 py-3 text-left transition hover:-translate-y-px hover:border-ink/30"
                    style={{ animationDelay: `${80 + i * 50}ms` }}
                  >
                    <div className="font-mono text-[10.5px] uppercase tracking-wider text-muted group-hover:text-signal">{s.label}</div>
                    <div className="mt-1 text-[13.5px] text-ink-2">{s.text}</div>
                  </button>
                ))}
              </div>
              {bootError && <p className="mt-6 font-mono text-[12px] text-danger">{bootError}</p>}
            </div>
          ) : (
            <div className="flex flex-col gap-6">
              {state.messages.map((m) => (
                <MessageBubble key={m.id} m={m} onRetry={m.role === "assistant" && lastUser ? () => void send(lastUser.text) : undefined} />
              ))}
            </div>
          )}
        </div>
      </main>

      <footer className="border-t border-rule bg-paper/80 px-6 pb-5 pt-3 backdrop-blur">
        <div className="mx-auto max-w-[760px]">
          <Composer
            value={draft}
            onChange={setDraft}
            onSend={() => void send(draft)}
            disabled={!sessionId || state.busy || rateLimited || state.mode === "voice"}
            reason={state.mode === "voice" ? "Voice is live: chat input is paused" : rateLimited ? "Rate limited: wait for the countdown" : undefined}
          />
        </div>
      </footer>
    </div>
  );
}
