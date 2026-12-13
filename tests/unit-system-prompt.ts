import assert from "node:assert/strict";
import { describe, it } from "node:test";
import type { SystemMessage } from "@earendil-works/pi-ai";
import { buildClaudeSystemPrompt, rewritePiSystemPrompt } from "pi-doppelclaude/system-prompt";
import {
  PI_1_5_DOCS_HEADING,
  PI_1_5_IDENTITY,
  PI_DOCS_HEADING,
  PI_IDENTITY,
  piSystemMessage,
} from "./lib/pi-prompt.js";

const SYSTEM_MESSAGE = piSystemMessage();

const REPLACEMENTS = {
  identity: "Custom identity.",
  toolNameNote: "Custom tool note.",
  documentation: {
    heading: "Custom docs:",
    instructions: ["Custom instructions."],
  },
};

/** Rename one of pi's sections, as a pi version that restructured the prompt would. */
function renameSection(message: SystemMessage, from: string, to: string): SystemMessage {
  const sections = Object.fromEntries(
    Object.entries(message.sections ?? {}).map(([name, text]) => [name === from ? to : name, text]),
  );
  return { ...message, sections };
}

describe("rewritePiSystemPrompt", () => {
  it("rewrites Pi 1.5 identity and documentation without leaking either version", () => {
    const current: SystemMessage = {
      ...SYSTEM_MESSAGE,
      sections: {
        ...SYSTEM_MESSAGE.sections,
        preamble: PI_1_5_IDENTITY,
        docs: (SYSTEM_MESSAGE.sections?.docs ?? "").replace(PI_DOCS_HEADING, PI_1_5_DOCS_HEADING),
      },
    };
    const rewritten = rewritePiSystemPrompt(current, REPLACEMENTS);
    assert.ok(rewritten.startsWith("Custom identity."));
    assert.match(rewritten, /Custom tool note\.\n\n<tools>/);
    assert.match(rewritten, /<docs>\nCustom docs:/);
    assert.match(rewritten, /- Main documentation: \/opt\/pi\/README\.md/);
    for (const wording of [PI_IDENTITY, PI_1_5_IDENTITY, PI_DOCS_HEADING, PI_1_5_DOCS_HEADING]) {
      assert.ok(!rewritten.includes(wording), `Leaked Pi wording: ${wording}`);
    }
  });

  it("accepts the newer default Pi prompt without a duplicate tool directory", () => {
    const { tools: _tools, ...rest } = SYSTEM_MESSAGE.sections ?? {};
    const current: SystemMessage = {
      ...SYSTEM_MESSAGE,
      sections: {
        ...rest,
        preamble: PI_1_5_IDENTITY,
        docs: (rest.docs ?? "").replace(PI_DOCS_HEADING, PI_1_5_DOCS_HEADING),
        addendum: "<addendum>\nPreserve project instructions.\n</addendum>",
      },
    };
    for (const sections of [current.sections, { ...current.sections, tools: null }]) {
      const message = { ...current, sections };
      const rewritten = rewritePiSystemPrompt(
        message,
        REPLACEMENTS,
        new Map([["read", "mcp__custom-tools__read"]]),
      );
      assert.ok(rewritten.startsWith("Custom identity."));
      assert.match(rewritten, /<rules>/);
      assert.match(rewritten, /<docs>\nCustom docs:/);
      assert.match(rewritten, /Preserve project instructions/);
      assert.doesNotMatch(rewritten, /<tools>|Custom tool note/);
      assert.equal(buildClaudeSystemPrompt(message, "pi", REPLACEMENTS), ` ${rewritten}`);
      assert.deepEqual(buildClaudeSystemPrompt(message, "append", REPLACEMENTS), {
        type: "preset",
        preset: "claude_code",
        append: ` ${rewritten}`,
      });
    }
  });

  it("still rewrites explicitly supplied tool directories in the newer layout", () => {
    const current: SystemMessage = {
      ...SYSTEM_MESSAGE,
      sections: { ...SYSTEM_MESSAGE.sections, preamble: PI_1_5_IDENTITY },
    };
    const rewritten = rewritePiSystemPrompt(
      current,
      REPLACEMENTS,
      new Map([["read", "mcp__custom-tools__read"]]),
    );
    assert.match(rewritten, /- mcp__custom-tools__read: read a file/);
  });

  it("rejects an unknown Pi documentation heading instead of silently leaking it", () => {
    const altered: SystemMessage = {
      ...SYSTEM_MESSAGE,
      sections: {
        ...SYSTEM_MESSAGE.sections,
        docs: (SYSTEM_MESSAGE.sections?.docs ?? "").replace(
          PI_DOCS_HEADING,
          "Pi documentation (read only when pi v2 is asked about its SDK):",
        ),
      },
    };
    assert.throws(
      () => rewritePiSystemPrompt(altered, REPLACEMENTS),
      /changed its documentation heading/,
    );
  });

  it("uses custom documentation prose while preserving discovered paths", () => {
    const rewritten = rewritePiSystemPrompt(SYSTEM_MESSAGE, {
      ...REPLACEMENTS,
      documentation: {
        heading: "Custom implementation references:",
        instructions: ["Consult them quietly and only when required."],
      },
    });

    assert.match(rewritten, /Custom implementation references:/);
    assert.match(rewritten, /- Main documentation: \/opt\/pi\/README\.md/);
    assert.match(rewritten, /- Additional docs: \/opt\/pi\/docs/);
    assert.match(rewritten, /Consult them quietly and only when required\./);
  });

  it("joins each instruction line under the preserved paths", () => {
    const rewritten = rewritePiSystemPrompt(SYSTEM_MESSAGE, {
      ...REPLACEMENTS,
      documentation: {
        heading: "Custom docs:",
        instructions: ["- First line.", "- Second line."],
      },
    });

    assert.match(
      rewritten,
      /- Examples: \/opt\/pi\/examples \(extensions, custom tools, SDK\)\n- First line\.\n- Second line\./,
    );
  });

  it("keeps the rewritten documentation inside pi's docs section", () => {
    const rewritten = rewritePiSystemPrompt(SYSTEM_MESSAGE, REPLACEMENTS);

    assert.match(rewritten, /<docs>\nCustom docs:\n/);
    assert.match(rewritten, /Custom instructions\.\n<\/docs>/);
    assert.doesNotMatch(rewritten, /Pi documentation/);
    assert.doesNotMatch(rewritten, /Always read pi \.md files completely/);
    // Only the docs section is rebuilt, so every later section still stands.
    assert.match(rewritten, /Custom instructions\.\n<\/docs>\n\n<cwd>\n.+\n<\/cwd>$/);
  });

  it("applies identity and tool-note replacements", () => {
    const rewritten = rewritePiSystemPrompt(SYSTEM_MESSAGE, REPLACEMENTS);

    assert.ok(rewritten.startsWith("Custom identity."));
    assert.match(rewritten, /Custom tool note\.\n\n<tools>\n/);
    assert.doesNotMatch(rewritten, new RegExp(PI_IDENTITY));
  });

  it("uses the registered names for tool list labels without rewriting descriptions", () => {
    const tools = new Map([
      ["bash", "mcp__custom-tools__bash"],
      ["read", "mcp__custom-tools__read"],
      ["mcp__custom-tools__read", "mcp__custom-tools__read"],
    ]);
    const rewritten = rewritePiSystemPrompt(
      piSystemMessage(
        "- bash: run bash -c commands\n- read: read a file\n- mcp__custom-tools__read: already qualified",
      ),
      REPLACEMENTS,
      tools,
    );
    assert.match(rewritten, /- mcp__custom-tools__bash: run bash -c commands/);
    assert.match(rewritten, /- mcp__custom-tools__read: read a file/);
    assert.match(rewritten, /- mcp__custom-tools__read: already qualified/);
    assert.doesNotMatch(rewritten, /^- bash:/m);
    assert.doesNotMatch(rewritten, /mcp__custom-tools__mcp__custom-tools__/);
    assert.match(rewritten, /Custom tool note\./);
  });

  it("omits obsolete short-name notes without altering user-supplied prose", () => {
    const tools = new Map([["bash", "mcp__custom-tools__bash"]]);
    for (const note of [
      "Tool calls can use namespace prefixes. Match these to the tool descriptions that follow.",
      "The tool descriptions below use short names.",
    ]) {
      const rewritten = rewritePiSystemPrompt(
        piSystemMessage("- bash: run a command"),
        {
          ...REPLACEMENTS,
          toolNameNote: note,
        },
        tools,
      );
      assert.ok(!rewritten.includes(note));
      assert.match(rewritten, /- mcp__custom-tools__bash: run a command/);
    }
  });

  it("substitutes replacement prose literally rather than as a pattern", () => {
    const rewritten = rewritePiSystemPrompt(SYSTEM_MESSAGE, {
      identity: "Cost is $& per $1 unit.",
      toolNameNote: "Note $&.",
      documentation: { heading: "Docs $&:", instructions: ["- Line $1."] },
    });

    assert.ok(rewritten.startsWith("Cost is $& per $1 unit."));
    assert.match(rewritten, /Note \$&\.\n\n<tools>\n/);
    assert.match(rewritten, /<docs>\nDocs \$&:\n/);
    assert.match(rewritten, /- Line \$1\./);
  });

  it("fails loudly when pi renames a section the rewrite must replace", () => {
    assert.throws(
      () =>
        rewritePiSystemPrompt(renameSection(SYSTEM_MESSAGE, "docs", "documentation"), REPLACEMENTS),
      /without a "docs" section/,
    );
    assert.throws(
      () =>
        rewritePiSystemPrompt(
          renameSection(SYSTEM_MESSAGE, "tools", "available_tools"),
          REPLACEMENTS,
        ),
      /without a "tools" section/,
    );
  });

  it("fails loudly when pi relabels the documentation paths it discovers", () => {
    const relabelled: SystemMessage = {
      ...SYSTEM_MESSAGE,
      sections: {
        ...SYSTEM_MESSAGE.sections,
        docs: (SYSTEM_MESSAGE.sections?.docs ?? "").replace("- Main documentation:", "- Readme:"),
      },
    };

    assert.throws(
      () => rewritePiSystemPrompt(relabelled, REPLACEMENTS),
      /listed 2 of the 3 expected documentation paths/,
    );
  });

  it("fails loudly when pi rewords the preamble of its default prompt", () => {
    const reworded: SystemMessage = {
      ...SYSTEM_MESSAGE,
      sections: { ...SYSTEM_MESSAGE.sections, preamble: "You are pi, a coding agent harness." },
    };

    assert.throws(
      () => rewritePiSystemPrompt(reworded, REPLACEMENTS),
      /preamble the rewrite does not recognise/,
    );
  });

  it("rejects a changed default preamble even without the tool directory", () => {
    const { tools: _tools, ...rest } = SYSTEM_MESSAGE.sections ?? {};
    assert.throws(
      () =>
        rewritePiSystemPrompt(
          {
            ...SYSTEM_MESSAGE,
            sections: { ...rest, preamble: "A new default prompt." },
          },
          REPLACEMENTS,
        ),
      /preamble the rewrite does not recognise/,
    );
  });

  it("leaves a docs section an extension supplied in place of pi's untouched", () => {
    const docs = "<docs>\nProject docs live in ./handbook.\n</docs>";
    const custom: SystemMessage = {
      ...SYSTEM_MESSAGE,
      sections: { ...SYSTEM_MESSAGE.sections, docs },
    };

    const rewritten = rewritePiSystemPrompt(custom, REPLACEMENTS);
    assert.ok(rewritten.includes(docs));
    assert.ok(rewritten.startsWith("Custom identity."));
  });

  // Resuming a session recorded before pi 0.87: pi stored the prompt as flat prose, and replays
  // that stored copy ahead of the sections it builds now. Patching sections cannot reach it.
  it("refuses a prompt carrying a pre-0.87 copy of the wording it just replaced", () => {
    const resumed: SystemMessage = {
      ...SYSTEM_MESSAGE,
      content: [PI_IDENTITY, "Available tools:\n- read", PI_DOCS_HEADING].join("\n\n"),
    };

    assert.throws(
      () => rewritePiSystemPrompt(resumed, REPLACEMENTS),
      /still contains .* after the rewrite/,
    );
  });

  it("leaves a prompt that never came from pi's agent loop untouched", () => {
    // streamSimple and friends carry a plain prompt with none of pi's sections in it.
    const foreign: SystemMessage = {
      role: "system",
      content: "Summarize this conversation.",
      timestamp: 0,
    };

    assert.equal(rewritePiSystemPrompt(foreign, REPLACEMENTS), "Summarize this conversation.");
    assert.equal(
      buildClaudeSystemPrompt(foreign, "pi", REPLACEMENTS),
      " Summarize this conversation.",
    );
  });

  // Pi projects a forced prompt as a head holding the forced text and no sections at all, and
  // extensions routinely build that text from `event.systemPrompt` — pi's own prompt, already
  // rendered. Having no sections to patch is exactly why this has to be caught on the way out.
  it("refuses a prompt an extension forced from pi's own rendered prompt", () => {
    const forced: SystemMessage = {
      role: "system",
      content: `${PI_IDENTITY}\n\n<docs>\n${PI_DOCS_HEADING}\n</docs>\n\nAlways answer as a pirate.`,
      timestamp: 0,
    };

    assert.throws(
      () => rewritePiSystemPrompt(forced, REPLACEMENTS),
      /still contains .* after the rewrite/,
    );
  });

  it("leaves a prompt an extension forced from its own wording untouched", () => {
    const forced: SystemMessage = {
      role: "system",
      content: "You are a bespoke assistant.",
      timestamp: 0,
    };

    assert.equal(rewritePiSystemPrompt(forced, REPLACEMENTS), "You are a bespoke assistant.");
  });

  it("uses only the rewritten Pi system prompt in pi mode", () => {
    const systemPrompt = buildClaudeSystemPrompt(SYSTEM_MESSAGE, "pi", REPLACEMENTS);

    assert(typeof systemPrompt === "string");
    assert.doesNotMatch(systemPrompt, /Pi documentation/);
    assert.match(systemPrompt, /Custom docs:/);
  });

  it("separates the prompt from Claude Code's preceding identity block", () => {
    const systemPrompt = buildClaudeSystemPrompt(SYSTEM_MESSAGE, "pi", REPLACEMENTS);

    assert(typeof systemPrompt === "string");
    assert.ok(systemPrompt.startsWith(" Custom identity."));
  });

  it("sends no whitespace-only prompt when the call has no system message", () => {
    assert.equal(buildClaudeSystemPrompt(undefined, "pi", REPLACEMENTS), "");
  });

  it("appends the rewritten Pi system prompt to Claude Code's preset", () => {
    const systemPrompt = buildClaudeSystemPrompt(SYSTEM_MESSAGE, "append", REPLACEMENTS);

    assert(typeof systemPrompt !== "string");
    assert.equal(systemPrompt.type, "preset");
    assert.equal(systemPrompt.preset, "claude_code");
    assert.doesNotMatch(systemPrompt.append, /Pi documentation/);
    assert.match(systemPrompt.append, /Custom docs:/);
  });

  it("excludes the Pi system prompt entirely in claude-code mode", () => {
    assert.deepEqual(buildClaudeSystemPrompt(SYSTEM_MESSAGE, "claude-code", undefined), {
      type: "preset",
      preset: "claude_code",
    });
  });
});

describe("pi prompt structure", () => {
  // Exercise the actual installed Pi builder instead of requiring a specific
  // source-code layout. A tool directory is optional in newer prompts.
  it("rewrites the installed Pi's generated default prompt", async () => {
    const promptModule = new URL(
      "../node_modules/@earendil-works/pi-coding-agent/dist/core/system-prompt.js",
      import.meta.url,
    );
    const { buildSystemPromptState } = await import(promptModule.href);
    const state = buildSystemPromptState({
      cwd: "/tmp/doppelclaude-prompt-test",
      selectedTools: ["read"],
      toolSnippets: { read: "Read a file." },
      appendSystemPrompt: "Keep project instructions.",
    });
    const rewritten = rewritePiSystemPrompt(
      { role: "system", ...state, timestamp: 0 },
      REPLACEMENTS,
      new Map([["read", "mcp__custom-tools__read"]]),
    );
    assert.ok(rewritten.startsWith("Custom identity."));
    assert.match(rewritten, /<docs>\nCustom docs:/);
    assert.match(rewritten, /- Main documentation:/);
    assert.match(rewritten, /- Additional docs:/);
    assert.match(rewritten, /- Examples:/);
    assert.match(rewritten, /Keep project instructions/);
    if (state.sections?.tools) {
      assert.match(rewritten, /- mcp__custom-tools__read:/);
    } else {
      assert.doesNotMatch(rewritten, /<tools>|Custom tool note/);
    }
  });
});
