/** Plain-text tables and values for the terminal. */

export function table(headers: string[], rows: Array<Array<string | number | null | undefined>>): string {
  const cells = rows.map((r) => r.map((c) => (c === null || c === undefined || c === "" ? "-" : String(c))));
  const widths = headers.map((h, i) => Math.max(h.length, ...cells.map((r) => (r[i] ?? "").length)));
  const line = (r: string[]) =>
    r
      .map((c, i) => (i === r.length - 1 ? c : c.padEnd(widths[i])))
      .join("  ")
      .trimEnd();
  return [line(headers), ...cells.map(line)].join("\n") + "\n";
}

export function percent(rate: unknown): string {
  return typeof rate === "number" && Number.isFinite(rate) ? `${(rate * 100).toFixed(1)}%` : "-";
}

/** The date of a timestamp: a list has no room for the time. `--json` prints it whole. */
export function day(value: unknown): string {
  return typeof value === "string" ? value.slice(0, 10) : "";
}

export function short(value: unknown, max = 60): string {
  let text: string;
  if (typeof value === "string") text = value;
  else if (value === null || value === undefined) return "-";
  else {
    const messages = Array.isArray(value) ? value : (value as { messages?: unknown }).messages;
    const last = Array.isArray(messages) ? messages[messages.length - 1] : undefined;
    const content = last && typeof last === "object" ? (last as { content?: unknown }).content : undefined;
    if (typeof content === "string") text = content;
    else if (typeof (value as { text?: unknown }).text === "string") text = (value as { text: string }).text;
    else {
      try {
        text = JSON.stringify(value);
      } catch {
        text = String(value);
      }
    }
  }
  text = text.replace(/\s+/g, " ").trim();
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

export function json(value: unknown): string {
  return `${JSON.stringify(value, null, 2)}\n`;
}
