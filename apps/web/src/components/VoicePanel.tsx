"use client";

// The call bar: replaces the composer while voice is live. Audio runs over WebRTC (LiveKit); the agent's
// events arrive over the data channel and go into the SAME reducer as chat, so the execution rail, citations
// and banners work identically in voice.
import {
  BarVisualizer,
  LiveKitRoom,
  RoomAudioRenderer,
  StartAudio,
  useAudioPlayback,
  useDataChannel,
  useConnectionState,
  useLocalParticipant,
  useTrackVolume,
  useTranscriptions,
  useVoiceAssistant,
} from "@livekit/components-react";
import { ConnectionState, type LocalAudioTrack, type RemoteAudioTrack } from "livekit-client";
import { useEffect, useMemo, useRef } from "react";
import { parseVoiceEnvelope, type VoiceEvent } from "@/lib/events";

export type VoiceConn = { token: string; url: string };

const STATE_COPY: Record<string, string> = {
  connecting: "Connecting…",
  initializing: "Starting agent…",
  listening: "Listening",
  thinking: "Thinking",
  speaking: "Speaking",
  idle: "Ready",
  disconnected: "Disconnected",
};

export function VoicePanel({
  conn,
  onEvent,
  onEnd,
  onFail,
}: {
  conn: VoiceConn;
  onEvent: (turnId: string | null, ev: VoiceEvent) => void;
  onEnd: () => void;
  onFail: (message: string) => void;
}) {
  return (
    <LiveKitRoom
      serverUrl={conn.url}
      token={conn.token}
      connect
      // Mic is NOT published on connect: CallBar enables it once the room reports "connected", so a
      // publish can never race a connection that is still negotiating (or being torn down).
      audio={false}
      video={false}
      onDisconnected={onEnd}
      onMediaDeviceFailure={() =>
        onFail("Microphone unavailable. Allow microphone access in your browser's site settings, then switch to Voice again.")
      }
      onError={(e) => {
        // Our own teardown (after a mic failure or "End call") surfaces as an error too; don't let it
        // replace the real reason with a generic one.
        if (/client initiated disconnect/i.test(e.message)) return;
        onFail(`Voice connection failed: ${e.message}`);
      }}
    >
      <RoomAudioRenderer />
      <CallBar onEvent={onEvent} onEnd={onEnd} onFail={onFail} />
    </LiveKitRoom>
  );
}

function CallBar({
  onEvent,
  onEnd,
  onFail,
}: {
  onEvent: (turnId: string | null, ev: VoiceEvent) => void;
  onEnd: () => void;
  onFail: (message: string) => void;
}) {
  const { state, audioTrack, agent } = useVoiceAssistant();
  const { localParticipant, microphoneTrack, isMicrophoneEnabled } = useLocalParticipant();
  const connection = useConnectionState();
  const micRequested = useRef(false);

  useEffect(() => {
    if (connection !== ConnectionState.Connected || micRequested.current) return;
    micRequested.current = true;
    // Asked for explicitly: on laptop speakers the agent's own voice reached the mic and was transcribed as
    // the customer. voiceIsolation is used where the browser supports it.
    const capture = { echoCancellation: true, noiseSuppression: true, autoGainControl: true, voiceIsolation: true };
    localParticipant.setMicrophoneEnabled(true, capture).catch((e: Error) => {
      const blocked = /permission|notallowed|denied/i.test(`${e.name} ${e.message}`);
      onFail(
        blocked
          ? "Microphone blocked. Allow microphone access for this site (the icon in the address bar), then switch to Voice again."
          : `Couldn't start the microphone: ${e.message}`,
      );
    });
  }, [connection, localParticipant, onFail]);
  const micVolume = useTrackVolume(microphoneTrack?.track as LocalAudioTrack | undefined);
  // Playback health: the live test had replies that were synthesized and sent but never heard. Show whether
  // agent audio is actually arriving, and offer a one-click unblock when the browser has paused playback.
  const agentVolume = useTrackVolume(audioTrack?.publication?.track as RemoteAudioTrack | undefined);
  const { canPlayAudio } = useAudioPlayback();
  const transcriptions = useTranscriptions();

  useDataChannel("agent-events", (msg) => {
    const parsed = parseVoiceEnvelope(msg.payload);
    if (parsed) onEvent(parsed.turnId, parsed.ev);
  });

  // live captions: the latest line from each side (user lines are interim while you speak)
  const captions = useMemo(() => {
    const mine = localParticipant.identity;
    const last = (pred: (id: string) => boolean) =>
      [...transcriptions].reverse().find((t) => pred(t.participantInfo.identity))?.text ?? "";
    return { user: last((id) => id === mine), agent: last((id) => id === agent?.identity) };
  }, [transcriptions, localParticipant.identity, agent?.identity]);

  const live = state === "speaking" || state === "thinking";
  const status = connection !== ConnectionState.Connected ? (connection === ConnectionState.Reconnecting ? "Reconnecting…" : "Connecting…") : STATE_COPY[state] ?? state;
  return (
    // phones: waveform + controls on one row, captions on their own row below
    <div className="rise flex flex-wrap items-center gap-x-4 gap-y-2.5 rounded-xl border border-ink/15 bg-ink px-3.5 py-3 text-paper shadow-[0_18px_40px_-20px_rgba(22,20,15,0.6)] md:flex-nowrap md:gap-5 md:px-5 md:py-3.5">
      <div className="flex w-[110px] shrink-0 flex-col items-start gap-1.5 md:w-[150px]">
        <div className="voice-bars h-9 w-full">
          <BarVisualizer state={state} track={audioTrack} barCount={9} options={{ minHeight: 3 }} />
        </div>
        <div className="flex items-center gap-1.5 font-mono text-[10.5px] uppercase tracking-[0.16em]">
          <span className={`h-1.5 w-1.5 rounded-full ${live ? "bg-signal pulse-dot" : "bg-ok"}`} />
          {status}
        </div>
      </div>

      <div className="order-last w-full min-w-0 space-y-1 md:order-none md:w-auto md:flex-1">
        <p className="truncate text-[13px] text-paper/90" title={captions.agent}>
          <span className="mr-2 font-mono text-[10.5px] uppercase tracking-wider text-signal">agent</span>
          {captions.agent || <span className="text-paper/40">…</span>}
        </p>
        <p className="truncate text-[13px] text-paper/70" title={captions.user}>
          <span className="mr-2 font-mono text-[10.5px] uppercase tracking-wider text-paper/50">you</span>
          {captions.user || <span className="text-paper/40">Speak any time. Interrupt whenever you like.</span>}
        </p>
      </div>

      <div className="ml-auto flex shrink-0 items-center gap-2.5 md:ml-0">
        {!canPlayAudio ? (
          <StartAudio
            label="🔈 Click to enable audio"
            className="rounded-md bg-signal px-3 py-1.5 font-mono text-[11.5px] text-paper"
          />
        ) : (
          <span
            className="flex items-center gap-1.5 font-mono text-[10.5px] uppercase tracking-wider text-paper/60"
            title="Agent audio arriving in this browser"
          >
            <span className={`h-1.5 w-1.5 rounded-full ${agentVolume > 0.02 ? "bg-signal" : "bg-paper/25"}`} />
            audio
          </span>
        )}
        <div className="hidden h-8 items-end gap-[3px] sm:flex" aria-label="Your microphone level" title="Your microphone level">
          {[0.08, 0.2, 0.35, 0.5, 0.7].map((t) => (
            <span
              key={t}
              className={`w-[3px] rounded-full transition-all duration-75 ${isMicrophoneEnabled && micVolume > t ? "bg-paper" : "bg-paper/20"}`}
              style={{ height: `${8 + t * 28}px` }}
            />
          ))}
        </div>
        <button
          onClick={() => void localParticipant.setMicrophoneEnabled(!isMicrophoneEnabled)}
          className="rounded-md border border-paper/20 px-2.5 py-1.5 font-mono text-[11.5px] hover:border-paper/50"
        >
          {isMicrophoneEnabled ? "Mute" : "Unmute"}
        </button>
        <button onClick={onEnd} className="rounded-md bg-signal px-3 py-1.5 font-mono text-[11.5px] text-paper hover:brightness-110">
          End call
        </button>
      </div>
    </div>
  );
}
