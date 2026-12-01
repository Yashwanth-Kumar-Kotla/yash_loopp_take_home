"use client";

import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";
import { Banners } from "@/components/Banners";
import { Composer } from "@/components/Composer";
import { ChaosMenu, ModeToggle, PersonaPicker, SessionMeter } from "@/components/Header";
import { MessageBubble } from "@/components/MessageBubble";
import { ObservabilityDrawer } from "@/components/ObservabilityDrawer";
import { groupByTurn } from "@/lib/traces";
import { useTraces } from "@/lib/useTraces";
import {
  ApiError,
  chaosArmed,
  chaosEnabled,
  createSession,
  getMessages,
  getPersonas,
  getVoiceToken,
  resetDemo,
  setChaos,
  streamChat,
  type Persona,
} from "@/lib/api";
import { VoicePanel, type VoiceConn } from "@/components/VoicePanel";
import { initialState, reduce } from "@/state/conversation";

const SESSION_KEY = "nimbus.session";
const DRAWER_KEY = "nimbus.drawer";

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
  const [voiceConn, setVoiceConn] = useState<VoiceConn | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const abort = useRef<AbortController | null>(null);
  const [drawerOpen, setDrawerOpen] = useState(false);
  useEffect(() => setDrawerOpen(localStorage.getItem(DRAWER_KEY) === "1" && window.innerWidth >= 768), []);
  const toggleDrawer = useCallback(() => {
    setDrawerOpen((o) => {
      localStorage.setItem(DRAWER_KEY, o ? "0" : "1");
      return !o;
    });
  }, []);
  // the feed stays connected while the drawer is closed, so the header badge always shows the last turn's time
  const traces = useTraces(sessionId, true);
  const lastTurnMs = traces.spans.findLast((s) => s.kind === "turn")?.duration_ms;
  // One cost per turn everywhere: the traced total, which also counts the checks that finish after the answer
  // (the background scope check, the voice grounding check, speech). turn_end only knows the answer path, so
  // the bubble used to show less than the drawer for the same turn.
  const turnCosts = useMemo(
    () => new Map(groupByTurn(traces.spans).map((t) => [t.turnId, t.costUsd])),
    [traces.spans],
  );
  const sessionCost = useMemo(() => {
    let traced = 0;
    for (const c of turnCosts.values()) traced += c;
    return Math.max(traced, state.usage.costUsd);
  }, [turnCosts, state.usage.costUsd]);

  // "Chaos armed" follows the server: a fault clears itself once it fires, and a new chat starts with none.
  // Re-checked whenever the conversation changes or a turn finishes.
  const [armed, setArmed] = useState(false);
  useEffect(() => {
    if (!chaos || !sessionId) return setArmed(false);
    let live = true;
    void chaosArmed(sessionId).then((a) => live && setArmed(a));
    return () => {
      live = false;
    };
  }, [chaos, sessionId, state.usage.turns]);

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
        if (saved) {
          try {
            dispatch({ type: "hydrate", messages: await getMessages(saved) }); // reload keeps the conversation
            setSessionId(saved);
          } catch {
            await newSession(); // stored session no longer exists (e.g. DB reset)
          }
        } else await newSession();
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

  // voice ended from the server side (time limit, idle, provider failure) → drop the room
  useEffect(() => {
    if (state.mode === "text") setVoiceConn(null);
  }, [state.mode]);

  const switchMode = useCallback(
    async (mode: "text" | "voice") => {
      if (mode === "text") {
        setVoiceConn(null);
        dispatch({ type: "mode", mode });
        return;
      }
      if (!sessionId) return;
      try {
        const conn = await getVoiceToken(sessionId);
        setVoiceConn({ token: conn.token, url: conn.url });
        dispatch({ type: "mode", mode: "voice" });
      } catch (e) {
        const err = e instanceof ApiError ? e : null;
        const message =
          err?.status === 429
            ? `Voice limit reached for this session. Try again in ${err.retryAfter ?? 60}s, or keep chatting.`
            : err?.status === 503
              ? "Voice isn't configured on this server. Chat is fully available."
              : "Couldn't start voice. Chat is still available.";
        dispatch({ type: "voice_failed", message });
      }
    },
    [sessionId],
  );

  const rateLimited = state.banners.some((b) => b.kind === "rate_limited");
  const lastUser = [...state.messages].reverse().find((m) => m.role === "user");

  return (
    <div className="paper-bg flex h-[100dvh] flex-col">
      {/* relative z-30: the header (and its dropdowns) must stack above the chat, whose animated messages
          create their own stacking layers and would otherwise paint over the menus */}
      {/* phones: two rows (brand + Chat/Voice, then the controls); desktop: one row */}
      <header className="relative z-30 flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-rule bg-paper/80 px-4 py-2.5 backdrop-blur md:flex-nowrap md:px-6 md:py-3">
        <div className="order-1 flex items-baseline gap-2.5">
          <span className="font-display text-[26px] leading-none tracking-tight text-ink">Nimbus</span>
          <span className="hidden font-mono text-[11px] uppercase tracking-[0.18em] text-muted sm:inline">support agent</span>
          <span className={`ml-1 h-1.5 w-1.5 self-center rounded-full ${state.busy ? "bg-signal pulse-dot" : "bg-ok"}`} />
        </div>
        <div className="order-2 ml-auto md:order-3 md:ml-0">
          <ModeToggle mode={state.mode} onChange={(mode) => void switchMode(mode)} voiceReady={!!sessionId && !state.busy} />
        </div>
        <div className="order-3 flex w-full items-center gap-1.5 md:order-2 md:ml-auto md:w-auto md:gap-2.5">
          <SessionMeter {...state.usage} costUsd={sessionCost} />
          <PersonaPicker personas={personas} onUse={(p) => setDraft(`Hi, I'm ${p.email}, PIN ${p.pin}. `)} />
          {chaos && sessionId && (
            <ChaosMenu
              armed={armed}
              onArm={async (k) => {
                await setChaos(sessionId, { [k]: true });
                setArmed(true);
              }}
              onReset={async () => {
                await resetDemo();
                await newSession();
              }}
            />
          )}
          <button
            onClick={toggleDrawer}
            aria-pressed={drawerOpen}
            className={`flex items-center gap-1.5 rounded-md border px-3 py-1.5 font-mono text-[12px] hover:border-ink/30 ${
              drawerOpen ? "border-ink bg-ink text-paper" : "border-rule bg-card text-ink-2"
            }`}
            title="Traces, latency, tokens, cost and guardrail decisions for every turn"
          >
            Traces
            {lastTurnMs !== undefined && (
              <span className={`hidden tabular-nums sm:inline ${drawerOpen ? "text-paper/70" : "text-muted"}`}>
                {lastTurnMs >= 1000 ? `${(lastTurnMs / 1000).toFixed(1)}s` : `${Math.round(lastTurnMs)}ms`}
              </span>
            )}
          </button>
          <button
            onClick={() => void newSession()}
            disabled={state.busy}
            className="ml-auto rounded-md border border-rule bg-card px-3 py-1.5 font-mono text-[12px] text-ink-2 hover:border-ink/30 disabled:opacity-40 md:ml-0"
            title="Start a new conversation"
          >
            New
          </button>
        </div>
      </header>

      <div className="flex min-h-0 flex-1">
      <div className="flex min-w-0 flex-1 flex-col">
      <main ref={scroller} className="flex-1 overflow-y-auto">
        <div className="mx-auto flex min-h-full max-w-[760px] flex-col px-4 pb-6 pt-5 md:px-6 md:pt-6">
          <Banners banners={state.banners} onDismiss={(id) => dispatch({ type: "dismiss_banner", id })} />

          {state.messages.length === 0 ? (
            <div className="rise my-auto py-8 md:py-16">
              <p className="font-mono text-[11px] uppercase tracking-[0.2em] text-signal">Agent console</p>
              <h1 className="mt-3 font-display text-[34px] leading-[1.05] text-ink md:text-[44px]">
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
                <MessageBubble key={m.id} m={m} tracedCostUsd={turnCosts.get(m.turnId)} onRetry={m.role === "assistant" && lastUser ? () => void send(lastUser.text) : undefined} />
              ))}
            </div>
          )}
        </div>
      </main>

      <footer className="border-t border-rule bg-paper/80 px-3 pb-3 pt-2 backdrop-blur md:px-6 md:pb-5 md:pt-3">
        <div className="mx-auto max-w-[760px]">
          {voiceConn ? (
            <VoicePanel
              conn={voiceConn}
              onEvent={(turnId, ev) => dispatch({ type: "voice_event", turnId, ev })}
              onEnd={() => void switchMode("text")}
              onFail={(message) => dispatch({ type: "voice_failed", message })}
            />
          ) : (
            <Composer
              value={draft}
              onChange={setDraft}
              onSend={() => void send(draft)}
              disabled={!sessionId || state.busy || rateLimited}
              reason={rateLimited ? "Rate limited: wait for the countdown" : undefined}
            />
          )}
        </div>
      </footer>
      </div>
      {drawerOpen && <ObservabilityDrawer spans={traces.spans} live={traces.live} onClose={toggleDrawer} />}
      </div>
    </div>
  );
}
