/** Synthetic SDK envelopes exercise loss/replay boundaries; the native fixture
 * separately verifies the real SDK's normal text-before-tool wire sequence. */
import assert from "node:assert/strict";
import { describe, it } from "node:test";
import type { Query, SDKMessage } from "@anthropic-ai/claude-agent-sdk";
import type { Api, AssistantMessageEvent, Model } from "@earendil-works/pi-ai";
import { Doppel } from "doppelclaude/doppel";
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

const sdk = (event: unknown) => ({ type: "stream_event", event }) as SDKMessage;
let sequence = 0;
const snapshot = (content: unknown[], id = "mixed-1", parent: string | null = null) =>
  ({
    type: "assistant",
    uuid: `snapshot-${++sequence}`,
    parent_tool_use_id: parent,
    message: { id, model: model.id, content },
  }) as SDKMessage;
const start = (id = "mixed-1") =>
  sdk({ type: "message_start", message: { id, model: model.id, usage: {} } });
const blockStart = (index: number, content_block: unknown) =>
  sdk({ type: "content_block_start", index, content_block });
const blockStop = (index: number) => sdk({ type: "content_block_stop", index });
const text = (value: string): { type: "text"; text: string; citations: null } => ({
  type: "text",
  text: value,
  citations: null,
});
const textDelta = (index: number, value: string) =>
  sdk({ type: "content_block_delta", index, delta: { type: "text_delta", text: value } });
const toolBlock = (id: string) => ({
  type: "tool_use",
  id,
  name: "mcp__custom-tools__read",
  input: { path: "a.txt" },
});
const tool = (index: number, id = "toolu_test") => [
  blockStart(index, { ...toolBlock(id), input: {} }),
  sdk({
    type: "content_block_delta",
    index,
    delta: { type: "input_json_delta", partial_json: '{"path":"a.txt"}' },
  }),
  snapshot([toolBlock(id)]),
  blockStop(index),
];
const stop = [
  sdk({
    type: "message_delta",
    delta: { stop_reason: "tool_use", stop_sequence: null },
    usage: {},
  }),
  sdk({ type: "message_stop" }),
];
const status = "STATUS BEFORE WAIT.";

async function replay(messages: SDKMessage[], expectedArgs: unknown = { path: "a.txt" }) {
  const context = new Doppel("text-reconciliation", "guest").context;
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
    {
      onResult() {},
      onSessionId() {},
      onOutputCeiling() {},
    },
  );
  runtime.test.finalizeCurrentResponse(context);
  await projected;
  const done = events.find((event) => event.type === "done");
  assert.ok(done && done.type === "done");
  const texts = done.message.content.flatMap((block) =>
    block.type === "text" ? [block.text] : [],
  );
  const calls = done.message.content.flatMap((block) => (block.type === "toolCall" ? [block] : []));
  const deltas = events
    .flatMap((event) => (event.type === "text_delta" ? [event.delta] : []))
    .join("");
  assert.deepEqual(
    context.turnBlocks.flatMap((block) => (block.type === "text" ? [block.text] : [])),
    texts,
  );
  assert.equal(new Set(calls.map((call) => call.id)).size, calls.length);
  for (const call of calls) assert.deepEqual(call.arguments, expectedArgs);
  return { texts, calls, deltas };
}

describe("SDK completed text reconciliation", () => {
  it("recovers nested tool arguments from the completed SDK envelope, even after malformed deltas", async () => {
    const input = { path: "a.txt", edits: [{ oldText: "before", newText: "after" }] };
    const call = { ...toolBlock("toolu_nested"), input };
    const result = await replay(
      [
        start(),
        blockStart(0, { ...call, input: {} }),
        sdk({
          type: "content_block_delta",
          index: 0,
          delta: {
            type: "input_json_delta",
            partial_json: '{"path":"a.txt","edits":[{},"newText"]}',
          },
        }),
        snapshot([call]),
        sdk({
          type: "content_block_delta",
          index: 0,
          delta: { type: "input_json_delta", partial_json: "}" },
        }),
        blockStop(0),
        ...stop,
      ],
      input,
    );
    assert.deepEqual(result.calls[0]?.arguments, input);
  });

  it("keeps ordinary streamed text and its completed envelope exactly once", async () => {
    const result = await replay([
      start(),
      blockStart(0, text("")),
      textDelta(0, status),
      snapshot([text(status)]),
      blockStop(0),
      ...tool(1),
      ...stop,
    ]);
    assert.deepEqual(result.texts, [status]);
    assert.equal(result.deltas, status);
    assert.equal(result.calls.length, 1);
  });
  it("recovers text supplied only in a completed envelope", async () => {
    const result = await replay([start(), snapshot([text(status)]), ...tool(1), ...stop]);
    assert.deepEqual(result.texts, [status]);
    assert.equal(result.deltas, status);
    assert.equal(result.calls.length, 1);
  });
  it("recovers only the missing suffix of streamed text", async () => {
    const result = await replay([
      start(),
      blockStart(0, text("")),
      textDelta(0, "STATUS "),
      snapshot([text(status)]),
      blockStop(0),
      ...tool(1),
      ...stop,
    ]);
    assert.deepEqual(result.texts, [status]);
    assert.equal(result.deltas, status);
    assert.equal(result.calls.length, 1);
  });
  it("deduplicates replayed envelope UUIDs but preserves distinct identical blocks", async () => {
    const first = snapshot([text(status)]);
    const result = await replay([
      start(),
      first,
      first,
      blockStart(1, text("")),
      textDelta(1, status),
      snapshot([text(status)]),
      blockStop(1),
      ...tool(2),
      ...tool(3, "toolu_second"),
      ...stop,
    ]);
    assert.deepEqual(result.texts, [status, status]);
    assert.equal(result.deltas, status + status);
    assert.equal(result.calls.length, 2);
  });
  it("does not append overlapping deltas after receiving the complete block", async () => {
    const result = await replay([
      start(),
      blockStart(0, text("")),
      textDelta(0, "STATUS "),
      snapshot([text(status)]),
      textDelta(0, "BEFORE WAIT."),
      blockStop(0),
      ...tool(1),
      ...stop,
    ]);
    assert.deepEqual(result.texts, [status]);
    assert.equal(result.deltas, status);
  });
  it("does not duplicate a recovered block when its start arrives late", async () => {
    const result = await replay([
      start(),
      snapshot([text(status)]),
      blockStart(0, text("")),
      textDelta(0, status),
      blockStop(0),
      ...tool(1),
      ...stop,
    ]);
    assert.deepEqual(result.texts, [status]);
    assert.equal(result.deltas, status);
  });
  it("never swallows a distinct tool using the same raw index as recovered text", async () => {
    const result = await replay([start(), snapshot([text(status)]), ...tool(0), ...stop]);
    assert.deepEqual(result.texts, [status]);
    assert.equal(result.calls.length, 1);
  });
  it("repairs the terminal Pi response even when the SDK snapshot arrives after block_stop", async () => {
    const result = await replay([
      start(),
      blockStart(0, text("")),
      textDelta(0, "STATUS "),
      blockStop(0),
      snapshot([text(status)]),
      ...tool(1),
      ...stop,
    ]);
    assert.deepEqual(result.texts, [status]);
    assert.equal(result.deltas, "STATUS ");
    assert.equal(result.calls.length, 1);
  });
  it("uses the complete envelope rather than duplicating divergent streamed text", async () => {
    const result = await replay([
      start(),
      blockStart(0, text("")),
      textDelta(0, "WRONG"),
      snapshot([text(status)]),
      blockStop(0),
      ...tool(1),
      ...stop,
    ]);
    assert.deepEqual(result.texts, [status]);
    assert.equal(result.deltas, "WRONG");
  });
  it("ignores snapshots from another message or a nested tool", async () => {
    const result = await replay([
      start(),
      snapshot([text("old")], "old-id"),
      snapshot([text("nested")], "mixed-1", "parent-tool"),
      snapshot([text(status)]),
      ...tool(1),
      ...stop,
    ]);
    assert.deepEqual(result.texts, [status]);
    assert.equal(result.deltas, status);
  });
  it("matches the open text block when an earlier thinking envelope was missing", async () => {
    const result = await replay([
      start(),
      blockStart(0, { type: "thinking", thinking: "checking", signature: "signed" }),
      blockStop(0),
      blockStart(1, text("")),
      textDelta(1, "STATUS "),
      snapshot([text(status)]),
      blockStop(1),
      ...tool(2),
      ...stop,
    ]);
    assert.deepEqual(result.texts, [status]);
    assert.equal(result.deltas, status);
    assert.equal(result.calls.length, 1);
  });
  it("reconciles multi-block snapshots by position without merging distinct text", async () => {
    const result = await replay([
      start(),
      blockStart(0, text("")),
      textDelta(0, "First"),
      blockStop(0),
      blockStart(1, text("")),
      textDelta(1, "Second"),
      snapshot([text("First"), text("Second complete")]),
      blockStop(1),
      ...tool(2),
      ...stop,
    ]);
    assert.deepEqual(result.texts, ["First", "Second complete"]);
    assert.equal(result.deltas, "FirstSecond complete");
  });
  it("preserves text and tool calls when only non-streamed envelopes are available", async () => {
    const result = await replay([snapshot([text(status), toolBlock("toolu_test")])]);
    assert.deepEqual(result.texts, [status]);
    assert.equal(result.deltas, status);
    assert.equal(result.calls.length, 1);
  });
});
