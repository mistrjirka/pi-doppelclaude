import type { SettingSource } from "@anthropic-ai/claude-agent-sdk";
import { getSystemMessageText, type SystemMessage } from "@earendil-works/pi-ai";
import type { SystemPromptReplacements } from "./settings.js";

// "pi" mode isolates Claude Code's filesystem settings ([] = no setting sources);
// every other mode keeps Claude Code's defaults (undefined).
export function settingSourcesFor(systemPromptMode: string): SettingSource[] | undefined {
  return systemPromptMode === "pi" ? [] : undefined;
}

// Keep the exact wording of supported Pi releases. The rewrite must not silently
// leak Pi's own identity when a Pi update changes its system prompt.
const PI_IDENTITY_PROMPTS = [
  "You are an expert coding assistant operating inside pi, a coding agent harness. You help users by reading files, executing commands, editing code, and writing new files.",
  "You are a coding assistant running inside pi, a coding agent harness. Help users inspect files, run commands, and modify code.",
] as const;

const PI_DOCS_HEADINGS = [
  "Pi documentation (read only when the user asks about pi itself, its SDK, extensions, themes, skills, or TUI):",
  "Pi documentation (read only when the user asks about the harness itself, its SDK, extensions, themes, skills, or TUI):",
] as const;

// The docs section's paths are discovered from the running install, so they are kept as-is
// while the prose around them is replaced.
const PI_DOCS_PATH_PREFIXES = ["- Main documentation:", "- Additional docs:", "- Examples:"];

/** Required default sections still fail on upstream layout drift. Pi's newer
 *  default prompt intentionally omits the duplicate tool directory: the SDK
 *  receives the actual MCP tools independently of systemPrompt. */
function requireSection(sections: Record<string, string | null>, name: string): string {
  const section = sections[name];
  if (!section) {
    throw new Error(
      `doppelclaude: pi built its default system prompt without a "${name}" section, so this pi version restructured the prompt the rewrite replaces; update system-prompt.ts to match`,
    );
  }
  return section;
}

function survivingPiWordingError(wording: string): Error {
  return new Error(
    `doppelclaude: pi's system prompt still contains "${wording.slice(0, 60)}…" after the rewrite, so sending it would leak the wording the rewrite exists to replace. Either this session was recorded before pi 0.87, whose stored flat system prompt pi replays ahead of the sections it builds now — start a new session to use that conversation with this pi version — or an extension forced a system prompt built from \`event.systemPrompt\`, which is pi's own prompt already rendered; have it add its wording through \`systemPromptOptions.sections\` or \`appendSystemPrompt\` instead, which the rewrite can reach`,
  );
}

function rewriteDocsSection(
  section: string,
  documentation: SystemPromptReplacements["documentation"],
): string {
  // An extension can replace pi's docs section by name; its own docs carry no pi wording.
  if (!PI_DOCS_HEADINGS.some((heading) => section.includes(heading))) {
    if (section.includes("Pi documentation (read only when")) {
      throw new Error(
        "doppelclaude: pi changed its documentation heading; update PI_DOCS_HEADINGS in system-prompt.ts",
      );
    }
    return section;
  }
  const pathLines = section
    .split("\n")
    .filter((line) => PI_DOCS_PATH_PREFIXES.some((prefix) => line.startsWith(prefix)));
  // Pi writes all three paths unconditionally, so a missing one means it relabelled them and
  // the replacement docs would ship without the paths they are written to introduce.
  if (pathLines.length !== PI_DOCS_PATH_PREFIXES.length) {
    throw new Error(
      `doppelclaude: pi's docs section listed ${pathLines.length} of the ${PI_DOCS_PATH_PREFIXES.length} expected documentation paths, so this pi version relabelled them; update PI_DOCS_PATH_PREFIXES in system-prompt.ts to match`,
    );
  }
  return [
    "<docs>",
    documentation.heading,
    ...pathLines,
    ...documentation.instructions,
    "</docs>",
  ].join("\n");
}

// These shipped/configured notes describe the old short-name list. Keep custom
// instructions, but do not send obsolete naming advice with the qualified list.
const LEGACY_TOOL_NAME_NOTES = new Set([
  "Tool calls can use namespace prefixes. Match these to the tool descriptions that follow.",
  "The tool descriptions below use short names.",
  "Tool names arrive with a prefix when you call them, but the instructions below refer to them bare. Calling `mcp__custom-tools__bash` is what the `bash` tool means.",
]);

function rewriteToolsSection(
  section: string,
  note: string,
  toolNames: ReadonlyMap<string, string>,
): string {
  // Change only generated list labels. Descriptions may contain shell commands,
  // code, or instructions that refer to tools by their short names.
  const qualified = section.replace(/^(- )([A-Za-z0-9_-]+)(:)/gm, (line, bullet, name, colon) => {
    const registered = toolNames.get(name);
    return registered ? `${bullet}${registered}${colon}` : line;
  });
  return LEGACY_TOOL_NAME_NOTES.has(note.trim()) ? qualified : `${note}\n\n${qualified}`;
}

function replacePiSections(
  sections: Record<string, string | null>,
  replacements: SystemPromptReplacements,
  toolNames: ReadonlyMap<string, string>,
): Record<string, string | null> {
  // The newer Pi preamble is also used by versions that still emit a tool list.
  // Rewrite an explicit list when present; don't recreate one when it was
  // intentionally removed (including a null section in replayed prompt state).
  const omitToolDirectory = sections.preamble === PI_IDENTITY_PROMPTS[1] && sections.tools == null;
  return {
    ...sections,
    preamble: replacements.identity,
    ...(omitToolDirectory
      ? {}
      : {
          tools: rewriteToolsSection(
            requireSection(sections, "tools"),
            replacements.toolNameNote,
            toolNames,
          ),
        }),
    docs: rewriteDocsSection(requireSection(sections, "docs"), replacements.documentation),
  };
}

export type ClaudeSystemPrompt =
  | string
  | {
      type: "preset";
      preset: "claude_code";
      append?: string;
    };

/** Replace the wording that identifies pi, rendering the result as prompt text.
 *
 *  Pi builds its prompt as named sections — an untagged `preamble` plus one `<name>…</name>`
 *  section each — and the transcript carries them structurally, so each replacement patches
 *  the section that owns it instead of matching the rendered text. */
export function rewritePiSystemPrompt(
  message: SystemMessage,
  replacements: SystemPromptReplacements,
  toolNames: ReadonlyMap<string, string> = new Map(),
): string {
  // The recognized default preambles cover both layouts, including the newer
  // prompt with native tool declarations but no textual tools section.
  // A custom/forced prompt can have no default sections; keep it unchanged.
  const sections = message.sections;
  const piBuilt =
    !!sections &&
    (PI_IDENTITY_PROMPTS.some((prompt) => prompt === sections.preamble) ||
      ("rules" in sections &&
        "docs" in sections &&
        ("tools" in sections ||
          PI_DOCS_HEADINGS.some((heading) => sections.docs?.includes(heading)))));
  if (piBuilt && !PI_IDENTITY_PROMPTS.some((prompt) => prompt === sections.preamble)) {
    throw new Error(
      `doppelclaude: pi built its default system prompt with a preamble the rewrite does not recognise, so this pi version reworded it; update PI_IDENTITY_PROMPTS in system-prompt.ts to match`,
    );
  }
  const rewritten = piBuilt
    ? getSystemMessageText({
        ...message,
        sections: replacePiSections(sections, replacements, toolNames),
      })
    : getSystemMessageText(message);

  // Sections are not the only place pi's wording can ride in. `content` carries the whole flat
  // prompt of a session recorded before pi 0.87, and an extension that forces a prompt built
  // from `event.systemPrompt` forces pi's own prompt already rendered — neither is reachable by
  // replacing sections. Leaking pi's wording is the failure this rewrite exists to prevent, so
  // every prompt is checked on the way out rather than trusted for having the expected shape.
  for (const wording of [...PI_IDENTITY_PROMPTS, ...PI_DOCS_HEADINGS]) {
    if (rewritten.includes(wording)) throw survivingPiWordingError(wording);
  }
  return rewritten;
}

export function buildClaudeSystemPrompt(
  piSystemMessage: SystemMessage | undefined,
  mode: "claude-code" | "pi" | "append",
  replacements: SystemPromptReplacements | undefined,
  toolNames: ReadonlyMap<string, string> = new Map(),
): ClaudeSystemPrompt {
  if (mode === "claude-code") return { type: "preset", preset: "claude_code" };
  if (!replacements) {
    throw new Error("doppelclaude: system prompt replacements are required");
  }

  const rewrittenPiPrompt = piSystemMessage
    ? rewritePiSystemPrompt(piSystemMessage, replacements, toolNames)
    : "";
  // Claude Code puts its own identity in a separate system block right before ours and
  // joins nothing between them, so without this the two run together as "…Agent SDK.You are".
  // A call with no prompt of its own, like working-vibes, must stay empty: a lone space becomes a
  // whitespace-only system block, which the API rejects.
  const separatedPiPrompt = rewrittenPiPrompt.trim() ? ` ${rewrittenPiPrompt}` : "";
  return mode === "pi"
    ? separatedPiPrompt
    : { type: "preset", preset: "claude_code", append: separatedPiPrompt };
}
