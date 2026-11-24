"use client";

// Walking-skeleton page (Task 2): one "Talk" button that joins the echo voice agent.
// Replaced by the full chat + voice UI in Tasks 14 and 16.
import { useState } from "react";
import { LiveKitRoom, RoomAudioRenderer, useVoiceAssistant, BarVisualizer } from "@livekit/components-react";

const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type Conn = { token: string; url: string };

function AgentState() {
  const { state, audioTrack } = useVoiceAssistant();
  return (
    <div className="flex flex-col items-center gap-3">
      <div className="h-24 w-64">
        <BarVisualizer state={state} track={audioTrack} barCount={7} />
      </div>
      <p className="text-sm text-neutral-500">Agent: {state}</p>
    </div>
  );
}

export default function Home() {
  const [conn, setConn] = useState<Conn | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function talk() {
    setError(null);
    try {
      const res = await fetch(`${API}/voice/token`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: crypto.randomUUID() }),
      });
      if (!res.ok) throw new Error(`token request failed: ${res.status}`);
      const body = (await res.json()) as Conn;
      setConn({ token: body.token, url: body.url });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  return (
    <main className="flex min-h-screen flex-col items-center justify-center gap-6 p-8">
      <h1 className="text-2xl font-semibold">Loopp Support Agent: voice echo test</h1>
      {!conn ? (
        <button onClick={talk} className="rounded-full bg-black px-6 py-3 text-white">
          Talk
        </button>
      ) : (
        <LiveKitRoom serverUrl={conn.url} token={conn.token} connect audio video={false}
          onDisconnected={() => setConn(null)}>
          <RoomAudioRenderer />
          <AgentState />
          <button onClick={() => setConn(null)} className="mt-4 rounded-full border px-4 py-2">
            Hang up
          </button>
        </LiveKitRoom>
      )}
      {error && <p className="text-red-600">{error}</p>}
    </main>
  );
}
