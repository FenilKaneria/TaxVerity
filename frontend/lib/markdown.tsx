import { Calculator, ExternalLink, Info, Lightbulb } from "lucide-react";
import type { ReactNode } from "react";
import type { ClickedCitation } from "@/components/citation-dialog";

export type LineType =
  | "heading"
  | "content"
  | "computation"
  | "no_basis"
  | "application"
  | "unknown"
  | "example"
  | "guidance";

const NO_BASIS_OPENERS = ["The Act does not", "The Act is silent on", "Nothing in the Act"];
const UNKNOWN_OPENERS = ["This can't yet be determined", "This cannot yet be determined"];
const CALC_MARKER = "[calc]";
const FACT_MARKER = "[fact]";
const EXAMPLE_MARKER = "[eg]";
const GUIDE_MARKER = "[guide]";
// Only these fixed resources can become links, including in historical messages.
export const EFILING_PORTAL_URL = "https://www.incometax.gov.in/iec/foportal/";
const ESTIMATOR_URL = EFILING_PORTAL_URL + "help/all-topics/e-filing-services/income-and-tax-estimator-um";
const OFFICIAL_RESOURCES = new Map([
  ["e-Filing portal", EFILING_PORTAL_URL],
  ["Income and Tax Estimator", ESTIMATOR_URL],
]);

export function OfficialHelpText({ text }: { text: string }) {
  return text.split(/(e-Filing portal|Income and Tax Estimator)/).map((part, index) => {
    const url = OFFICIAL_RESOURCES.get(part);
    if (!url) return part;
    return (
      <a key={index} href={url} target="_blank" rel="noopener noreferrer"
        className="text-seal underline underline-offset-2">
        {part}<ExternalLink className="ml-1 inline size-3" />
      </a>
    );
  });
}

const HEADING_RE = /^#{1,6}\s+\S/;
const BULLET_RE = /^[-*•]\s+/;
const LIST_NUMBER_RE = /^\d{1,2}[.)]\s+/;
const CITATION_RE = /\[\d+\]/;
// `[fact]`/`[eg]` only tell the verifier what kind of line this is; they
// carry nothing for a reader, so they are matched here to be dropped.
const MARKER_RE = /\[(\d+)\]|\[calc\]|\[fact\]|\[eg\]|\[guide\]/g;

function lineBody(text: string): string {
  return text.trim().replace(LIST_NUMBER_RE, "").replace(BULLET_RE, "");
}

export function classifyLine(text: string): LineType {
  if (HEADING_RE.test(text)) return "heading";
  if (text.includes(GUIDE_MARKER)) return "guidance";
  const body = lineBody(text);
  if (NO_BASIS_OPENERS.some((o) => body.startsWith(o)) && !CITATION_RE.test(text)) return "no_basis";
  if (UNKNOWN_OPENERS.some((o) => body.startsWith(o))) return "unknown";
  if (text.includes(EXAMPLE_MARKER)) return "example";
  if (text.includes(CALC_MARKER)) return "computation";
  if (text.includes(FACT_MARKER)) return "application";
  return "content";
}

export type LineForm = "label" | "bullet" | "step" | "plain";

export function lineForm(text: string): LineForm {
  const trimmed = text.trim();
  if (HEADING_RE.test(trimmed)) return "label";
  if (LIST_NUMBER_RE.test(trimmed)) return "step";
  if (BULLET_RE.test(trimmed)) return "bullet";
  return "plain";
}

export interface MarkerCitation {
  marker: number | null;
  path: string;
  quote: string | null;
}

export interface AnswerLine {
  type: LineType;
  text: string;
  citations: MarkerCitation[];
}

export type Block =
  | { kind: "label"; line: AnswerLine }
  | { kind: "paragraph"; lines: AnswerLine[] }
  | { kind: "bullets"; lines: AnswerLine[] }
  | { kind: "steps"; lines: AnswerLine[] }
  | { kind: "example"; lines: AnswerLine[] }
  | { kind: "guidance"; lines: AnswerLine[] }
  | { kind: "note"; line: AnswerLine };

function blockKind(line: AnswerLine): Block["kind"] {
  if (line.type === "heading") return "label";
  if (line.type === "example") return "example";
  if (line.type === "guidance") return "guidance";
  if (line.type === "no_basis" || line.type === "unknown") return "note";
  const form = lineForm(line.text);
  if (form === "step") return "steps";
  if (form === "bullet") return "bullets";
  return "paragraph";
}

const NUMBER_MARKER_RE = /\[(\d+)\]/g;

function markerSet(text: string): string {
  return [...new Set([...text.matchAll(NUMBER_MARKER_RE)].map((m) => m[1]))]
    .sort()
    .join(",");
}

// A run of lines citing exactly the same passages shows that passage's
// chip once, on the run's last line, instead of on every line. Display only:
// every line was verified with its own markers, and `citations` is untouched.
export function collapseRepeatedChips(lines: AnswerLine[]): AnswerLine[] {
  return lines.map((line, i) => {
    const next = lines[i + 1];
    const own = markerSet(line.text);
    if (!next || own === "" || own !== markerSet(next.text)) return line;
    return { ...line, text: line.text.replace(/\s*\[\d+\]/g, "") };
  });
}

// Consecutive lines of the same kind form one block; a label or a note always
// stands alone.
export function groupBlocks(lines: AnswerLine[]): Block[] {
  const blocks: Block[] = [];
  for (const line of lines) {
    const kind = blockKind(line);
    if (kind === "label" || kind === "note") {
      blocks.push({ kind, line });
      continue;
    }
    const last = blocks[blocks.length - 1];
    if (last && last.kind === kind) {
      last.lines.push(line);
    } else {
      blocks.push({ kind, lines: [line] });
    }
  }
  for (const block of blocks) {
    if (block.kind === "paragraph" || block.kind === "bullets" || block.kind === "steps") {
      block.lines = collapseRepeatedChips(block.lines);
    }
  }
  return blocks;
}

function stripPrefix(text: string, type: LineType): string {
  if (type === "heading") return text.replace(/^#{1,6}\s+/, "");
  return lineBody(text);
}

// Splits on `[n]`/`[calc]` tokens and renders the text between them plus a
// chip/badge for each token. `citations` is looked up by marker number, not
// by position — a line may cite markers out of numeric order ("[3][1]").
function renderInline(
  text: string,
  citations: MarkerCitation[],
  onCiteClick?: (citation: ClickedCitation) => void,
): ReactNode[] {
  const byMarker = new Map(
    citations.filter((c) => c.marker !== null).map((c) => [c.marker as number, c]),
  );
  const nodes: ReactNode[] = [];
  let cursor = 0;
  let key = 0;
  for (const match of text.matchAll(MARKER_RE)) {
    const index = match.index ?? 0;
    if (index > cursor) nodes.push(text.slice(cursor, index));
    if (match[0] === "[fact]" || match[0] === "[eg]" || match[0] === "[guide]") {
      // Line-kind markers: nothing to show.
    } else if (match[0] === "[calc]") {
      nodes.push(
        <span
          key={key++}
          className="ml-1 inline-flex items-center gap-0.5 rounded-full bg-muted px-1.5 py-0.5 text-[10px] text-muted-foreground"
          title="Restated from the computation, not a passage"
        >
          <Calculator className="size-2.5" />
          computed
        </span>,
      );
    } else {
      const marker = Number(match[1]);
      const citation = byMarker.get(marker);
      nodes.push(
        <button
          key={key++}
          type="button"
          disabled={!citation}
          onClick={() => citation && onCiteClick?.(citation)}
          title={citation ? `Section ${citation.path} — tap to read` : undefined}
          className="ml-0.5 align-super font-serif text-[10px] leading-none text-seal hover:underline disabled:opacity-50"
        >
          §{citation?.path ?? marker}
        </button>,
      );
    }
    cursor = index + match[0].length;
  }
  if (cursor < text.length) nodes.push(text.slice(cursor));
  return nodes;
}

function Inline({
  line,
  onCiteClick,
}: {
  line: AnswerLine;
  onCiteClick?: (citation: ClickedCitation) => void;
}) {
  if (line.type === "content" && !CITATION_RE.test(line.text)) {
    return <OfficialHelpText text={line.text} />;
  }
  return <>{renderInline(stripPrefix(line.text, line.type), line.citations, onCiteClick)}</>;
}

function BlockView({
  block,
  onCiteClick,
}: {
  block: Block;
  onCiteClick?: (citation: ClickedCitation) => void;
}) {
  switch (block.kind) {
    case "label":
      return (
        <h3 className="mt-2 font-serif text-base font-semibold text-foreground first:mt-0">
          <Inline line={block.line} onCiteClick={onCiteClick} />
        </h3>
      );
    case "note":
      return (
        <p className="text-[16.5px] leading-relaxed text-muted-foreground italic">
          <Inline line={block.line} onCiteClick={onCiteClick} />
        </p>
      );
    case "paragraph":
      return (
        <p className="text-[16.5px] leading-relaxed text-foreground">
          {block.lines.map((line, i) => (
            <span key={i}>
              {i > 0 && " "}
              <Inline line={line} onCiteClick={onCiteClick} />
            </span>
          ))}
        </p>
      );
    case "bullets":
      return (
        <ul className="ml-5 list-disc space-y-1 text-[16.5px] leading-relaxed text-foreground marker:text-muted-foreground">
          {block.lines.map((line, i) => (
            <li key={i}>
              <Inline line={line} onCiteClick={onCiteClick} />
            </li>
          ))}
        </ul>
      );
    case "steps":
      return (
        <ol className="ml-5 list-decimal space-y-1 text-[16.5px] leading-relaxed text-foreground marker:text-muted-foreground">
          {block.lines.map((line, i) => (
            <li key={i}>
              <Inline line={line} onCiteClick={onCiteClick} />
            </li>
          ))}
        </ol>
      );
    case "example":
      return (
        <div className="my-1 flex gap-2 rounded-md border-l-2 border-seal/40 bg-muted/40 px-3 py-2 dark:rounded-lg dark:border dark:border-seal/30 dark:border-l-2 dark:border-l-seal dark:bg-seal/12 text-[16.5px] leading-relaxed text-foreground">
          <Lightbulb className="mt-1 size-3.5 shrink-0 text-seal" aria-label="Example" />
          <div className="flex flex-col gap-1.5">
            {block.lines.map((line, i) => (
              <p key={i}>
                <Inline line={line} onCiteClick={onCiteClick} />
              </p>
            ))}
          </div>
        </div>
      );
    case "guidance":
      // Older messages could contain unverified instructions. Keep the
      // official destination available without replaying those instructions.
      return (
        <p className="flex gap-2 text-sm text-muted-foreground">
          <Info className="size-4 shrink-0" />
          <span><OfficialHelpText text="I couldn’t verify these steps. Check the e-Filing portal for instructions." /></span>
        </p>
      );
  }
}

// One renderer for a live turn's claim events and a persisted message alike,
// so the two read the same way.
export function AnswerBlocks({
  lines,
  onCiteClick,
}: {
  lines: AnswerLine[];
  onCiteClick?: (citation: ClickedCitation) => void;
}) {
  return (
    <div className="flex flex-col gap-2">
      {groupBlocks(lines).map((block, i) => (
        <BlockView key={i} block={block} onCiteClick={onCiteClick} />
      ))}
    </div>
  );
}

export function MarkdownAnswer({
  content,
  citations,
  hasCalculation = false,
  onCiteClick,
}: {
  content: string;
  citations: MarkerCitation[];
  hasCalculation?: boolean;
  onCiteClick?: (citation: ClickedCitation) => void;
}) {
  const lines: AnswerLine[] = [];
  // Older turns stored model-written totals without their field labels.
  // Leave the stored transcript untouched and preserve the other cited lines.
  let warned = false;
  for (const text of content.split("\n")) {
    if (!text.trim()) continue;
    const type = classifyLine(text);
    if (text.includes(CALC_MARKER) && !hasCalculation) {
      if (!warned) {
        lines.push({
          type: "content", citations: [],
          text: "I can’t verify this earlier calculation. Check the Income and Tax Estimator.",
        });
        warned = true;
      }
    } else if (type === "no_basis") {
      lines.push({
        type: "content", citations: [],
        text: "I couldn’t verify this point. Check the e-Filing portal before acting.",
      });
    } else {
      lines.push({ type, text, citations });
    }
  }
  return <AnswerBlocks lines={lines} onCiteClick={onCiteClick} />;
}
