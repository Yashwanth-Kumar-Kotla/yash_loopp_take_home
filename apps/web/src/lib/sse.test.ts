import { describe, expect, it } from "vitest";
import { SSEParser } from "./sse";

describe("SSEParser", () => {
  it("parses complete frames", () => {
    const p = new SSEParser();
    const out = p.push('event: token\ndata: {"text":"Hi"}\n\n');
    expect(out).toEqual([{ event: "token", data: { text: "Hi" } }]);
  });

  it("reassembles frames split across network chunks", () => {
    const p = new SSEParser();
    expect(p.push("event: tok")).toEqual([]);
    expect(p.push('en\ndata: {"te')).toEqual([]);
    expect(p.push('xt":"Hel"}\n\nevent: token\ndata: {"text":"lo"}\r\n\r\n')).toEqual([
      { event: "token", data: { text: "Hel" } },
      { event: "token", data: { text: "lo" } },
    ]);
  });

  it("ignores heartbeat comments and malformed data", () => {
    const p = new SSEParser();
    expect(p.push(": ping\n\nevent: x\ndata: {not json\n\n")).toEqual([]);
  });
});
