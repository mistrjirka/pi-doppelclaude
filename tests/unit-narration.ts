/** Narration: Claude's words to the user between tool calls, sent by the server as signed
 * thinking blocks that Claude Code lists in `narration_block_indexes`. Pi must show them as
 * text, and a rebuild must send them back as the same signed thinking block. */
import assert from "node:assert/strict";
import { describe, it } from "node:test";
import type { Query, SDKMessage } from "@anthropic-ai/claude-agent-sdk";
import type { Api, AssistantMessage, AssistantMessageEvent, Model } from "@earendil-works/pi-ai";
import { Doppel } from "doppelclaude/doppel";
import { convertPiMessages } from "pi-doppelclaude/convert";
import { projectCatalogModels } from "pi-doppelclaude/models";
import { createPiBridgeRuntime } from "pi-doppelclaude/pi-runtime";
import { beginProjectedCommand } from "./lib/native-response.js";

const [model] = projectCatalogModels(
  [
    {
      id: "claude-haiku-4-5",
      api: "anthropic-messages",
      provider: "anthropic",
      baseUrl: "https://api.anthropic.com",
      contextWindow: 200_000,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    } as Model<Api>,
  ],
  new Set(["claude-haiku-4-5"]),
);
const runtime = createPiBridgeRuntime({ providerSettings: { systemPromptMode: "claude-code" } });

const NARRATION = "Build passed. Now wiring the demo.";
const SIGNATURE = "narration-signature";
const sdk = (event: unknown) => ({ type: "stream_event", event }) as SDKMessage;
let sequence = 0;
const envelope = (content: unknown[], narration?: unknown) =>
  ({
    type: "assistant",
    uuid: `envelope-${++sequence}`,
    parent_tool_use_id: null,
    message: { id: "msg-1", model: model.id, content },
    ...(narration === undefined ? {} : { narration_block_indexes: narration }),
  }) as SDKMessage;
const thinking = (text: string) => ({ type: "thinking", thinking: text, signature: SIGNATURE });
const toolBlock = { type: "tool_use", id: "toolu_1", name: "mcp__custom-tools__read", input: {} };
const streamedThinking = (text: string, narration?: unknown) => [
  sdk({ type: "content_block_start", index: 0, content_block: { ...thinking(""), signature: "" } }),
  sdk({ type: "content_block_delta", index: 0, delta: { type: "thinking_delta", thinking: text } }),
  sdk({
    type: "content_block_delta",
    index: 0,
    delta: { type: "signature_delta", signature: SIGNATURE },
  }),
  envelope([thinking(text)], narration),
  sdk({ type: "content_block_stop", index: 0 }),
];
const streamedTool = [
  sdk({ type: "content_block_start", index: 1, content_block: toolBlock }),
  envelope([toolBlock]),
  sdk({ type: "content_block_stop", index: 1 }),
  sdk({
    type: "message_delta",
    delta: { stop_reason: "tool_use", stop_sequence: null },
    usage: {},
  }),
  sdk({ type: "message_stop" }),
];
const streamed = (text: string, narration?: unknown) => [
  sdk({ type: "message_start", message: { id: "msg-1", model: model.id, usage: {} } }),
  ...streamedThinking(text, narration),
  ...streamedTool,
];

async function project(messages: SDKMessage[]) {
  const context = new Doppel("narration", "guest").context;
  const stream = beginProjectedCommand(context, model);
  const events: AssistantMessageEvent[] = [];
  const projected = (async () => {
    for await (const event of stream) events.push(event);
  })();
  async function* source() {
    yield* messages;
  }
  await runtime.test.consumeQuery(
    source() as unknown as Query,
    new Map([["mcp__custom-tools__read", "read"]]),
    model.id,
    context,
    { onResult() {}, onSessionId() {}, onOutputCeiling() {} },
  );
  runtime.test.finalizeCurrentResponse(context);
  await projected;
  const done = events.find((event) => event.type === "done");
  assert.ok(done?.type === "done");
  return { context, events, message: done.message };
}

function rebuilt(message: AssistantMessage) {
  const { anthropicMessages } = convertPiMessages([message]);
  return anthropicMessages[0]?.content;
}

describe("narration", () => {
  it("shows streamed narration as text and rebuilds it as the signed thinking block", async () => {
    const { context, events, message } = await project(streamed(NARRATION, [0]));
    assert.equal(message.content[0]?.type, "text");
    assert.equal(message.content[0]?.type === "text" && message.content[0].text, NARRATION);
    assert.equal(message.content[1]?.type, "toolCall");
    // Live: the text arrives before the tool call starts, not only in the final message.
    const textDelta = events.findIndex((e) => e.type === "text_delta" && e.delta === NARRATION);
    const toolStart = events.findIndex((e) => e.type === "toolcall_start");
    assert.ok(textDelta >= 0 && textDelta < toolStart);
    // The native record the HTTP frontend and usage accounting read stays thinking.
    assert.deepEqual(context.turnBlocks[0], {
      type: "thinking",
      thinking: NARRATION,
      signature: SIGNATURE,
    });
    assert.deepEqual(rebuilt(message)?.[0], {
      type: "thinking",
      thinking: NARRATION,
      signature: SIGNATURE,
    });
  });

  it("shows narration from envelopes without stream events", async () => {
    const { message } = await project([envelope([thinking(NARRATION), toolBlock], [0])]);
    assert.deepEqual(
      message.content.map((block) => block.type),
      ["text", "toolCall"],
    );
    assert.deepEqual(rebuilt(message)?.[0], {
      type: "thinking",
      thinking: NARRATION,
      signature: SIGNATURE,
    });
  });

  for (const [label, text, narration] of [
    ["unlisted", NARRATION, undefined],
    ["malformed", NARRATION, ["0"]],
    ["empty", " ", [0]],
  ] as const) {
    it(`keeps ${label} thinking as thinking`, async () => {
      const { events, message } = await project(streamed(text, narration));
      assert.equal(message.content[0]?.type, "thinking");
      assert.ok(!events.some((event) => event.type === "text_start"));
    });
  }
});
