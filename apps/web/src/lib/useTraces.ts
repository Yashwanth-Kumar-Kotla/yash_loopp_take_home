"use client";
// Live span feed for the observability drawer: GET /traces/{session}?follow=true is an SSE stream that replays
// every stored span, then pushes new ones as chat (api) and voice (worker) turns write them.
import { useEffect, useState } from "react";
import { API } from "./api";
import { SpanSchema, type Span } from "./events";

export function useTraces(sessionId: string | null, enabled: boolean): { spans: Span[]; live: boolean } {
  const [spans, setSpans] = useState<Span[]>([]);
  const [live, setLive] = useState(false);

  useEffect(() => {
    setSpans([]);
    if (!sessionId || !enabled) return;
    const seen = new Set<string>();
    let pending: Span[] = [];
    let frame = 0;
    // batch the initial replay (can be hundreds of spans) into one render per animation frame
    const flush = () => {
      frame = 0;
      const batch = pending;
      pending = [];
      setSpans((prev) => [...prev, ...batch]);
    };
    const es = new EventSource(`${API}/traces/${sessionId}?follow=true`);
    es.onopen = () => setLive(true);
    es.onerror = () => setLive(false); // EventSource reconnects by itself; ids dedupe the replay
    es.addEventListener("span", (e) => {
      try {
        const parsed = SpanSchema.safeParse(JSON.parse((e as MessageEvent<string>).data).span);
        if (!parsed.success || seen.has(parsed.data.id)) return;
        seen.add(parsed.data.id);
        pending.push(parsed.data);
        if (!frame) frame = requestAnimationFrame(flush);
      } catch {
        /* a malformed frame never breaks the drawer */
      }
    });
    return () => {
      es.close();
      if (frame) cancelAnimationFrame(frame);
      setLive(false);
    };
  }, [sessionId, enabled]);

  return { spans, live };
}
