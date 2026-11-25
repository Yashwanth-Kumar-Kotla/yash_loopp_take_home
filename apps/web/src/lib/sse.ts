// Incremental Server-Sent Events parser. EventSource can't POST, so chat uses fetch + ReadableStream and
// feeds raw chunks here. Frames may arrive split across network chunks.
export type SSEFrame = { event: string; data: unknown };

export class SSEParser {
  private buf = "";

  push(chunk: string): SSEFrame[] {
    this.buf += chunk.replace(/\r\n/g, "\n");
    const out: SSEFrame[] = [];
    let idx: number;
    while ((idx = this.buf.indexOf("\n\n")) !== -1) {
      const block = this.buf.slice(0, idx);
      this.buf = this.buf.slice(idx + 2);
      let event = "message";
      const data: string[] = [];
      for (const line of block.split("\n")) {
        if (line.startsWith(":")) continue; // heartbeat comment
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
      }
      if (!data.length) continue;
      try {
        out.push({ event, data: JSON.parse(data.join("\n")) });
      } catch {
        // malformed frame: skip it rather than break the whole stream
      }
    }
    return out;
  }
}
