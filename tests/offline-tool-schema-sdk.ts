/** Capture the native SDK's actual Messages request without contacting a model. */
import assert from "node:assert/strict";
import { once } from "node:events";
import { mkdtemp, rm } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { normalizeContext } from "@earendil-works/pi-ai";
import { createCodingTools } from "@earendil-works/pi-coding-agent";
import { synthesizeModel } from "pi-doppelclaude/models";
import { createPiBridgeRuntime } from "pi-doppelclaude/pi-runtime";
import {
  PI_1_5_DOCS_HEADING,
  PI_1_5_IDENTITY,
  PI_DOCS_HEADING,
  piSystemMessage,
} from "./lib/pi-prompt.js";

const MODEL = "claude-sonnet-4-6";
const PREFIX = "mcp__custom-tools__";
const input = {
  path: "shader.cpp",
  edits: [
    { oldText: "\told();\n", newText: '\tnewCall("quote");\n' },
    { oldText: "\tsecond();", newText: "\tthird();\n\treturn;" },
  ],
};

async function checkToolSchemas(layout: "legacy" | "native-only") {
  const directory = await mkdtemp(join(tmpdir(), "doppel-schema-sdk-"));
  const tools = createCodingTools(directory);
  const requests: Record<string, unknown>[] = [];
  const server = createServer(async (req, res) => {
    const chunks: Buffer[] = [];
    for await (const chunk of req) chunks.push(Buffer.from(chunk));
    const route = new URL(req.url ?? "/", "http://localhost").pathname;
    if (route === "/v1/messages/count_tokens") {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ input_tokens: 100 }));
      return;
    }
    if (req.method !== "POST" || route !== "/v1/messages") {
      res.writeHead(404, { "content-type": "application/json" });
      res.end(
        JSON.stringify({ error: { type: "not_found_error", message: "Offline fixture only" } }),
      );
      return;
    }
    requests.push(JSON.parse(Buffer.concat(chunks).toString("utf8")));
    const json = JSON.stringify(input);
    const events: Array<Record<string, unknown> & { type: string }> = [
      {
        type: "message_start",
        message: {
          id: "msg_offline_edit",
          type: "message",
          role: "assistant",
          model: MODEL,
          content: [],
          stop_reason: null,
          stop_sequence: null,
          usage: { input_tokens: 100, output_tokens: 1 },
        },
      },
      {
        type: "content_block_start",
        index: 0,
        content_block: {
          type: "tool_use",
          id: "toolu_offline_edit",
          name: `${PREFIX}edit`,
          input: {},
        },
      },
      ...(json.match(/.{1,7}/g) ?? []).map((partial_json) => ({
        type: "content_block_delta",
        index: 0,
        delta: { type: "input_json_delta", partial_json },
      })),
      { type: "content_block_stop", index: 0 },
      {
        type: "message_delta",
        delta: { stop_reason: "tool_use", stop_sequence: null },
        usage: { output_tokens: 40 },
      },
      { type: "message_stop" },
    ];
    res.writeHead(200, { "content-type": "text/event-stream", "request-id": "offline-schema" });
    for (const event of events)
      res.write(`event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`);
    res.end();
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const address = server.address();
  assert.ok(address && typeof address !== "string");
  const keys = [
    "CLAUDE_CONFIG_DIR",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_BASE_URL",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
  ];
  const saved = new Map(keys.map((key) => [key, process.env[key]]));
  for (const key of keys) delete process.env[key];
  process.env.CLAUDE_CONFIG_DIR = directory;
  process.env.ANTHROPIC_API_KEY = "offline-fixture-key-not-a-real-credential";
  process.env.ANTHROPIC_BASE_URL = `http://127.0.0.1:${address.port}`;
  const runtime = createPiBridgeRuntime({
    providerSettings: {
      systemPromptMode: "pi",
      systemPromptReplacements: {
        identity: "Offline coding assistant.",
        toolNameNote: "The tool descriptions below use short names.",
        documentation: { heading: "Documentation:", instructions: ["Fixture only."] },
      },
    },
  });
  const controller = new AbortController();
  const expiry = setTimeout(() => controller.abort(new Error("Fixture timed out")), 40_000);
  expiry.unref();
  try {
    await runtime.designateHost("offline-schema");
    const model = synthesizeModel(MODEL, { displayName: "Offline model" });
    const system = piSystemMessage(tools.map((t) => `- ${t.name}: ${t.description}`).join("\n"));
    if (layout === "native-only" && system.sections) {
      delete system.sections.tools;
      system.sections.preamble = PI_1_5_IDENTITY;
      system.sections.docs = (system.sections.docs ?? "").replace(
        PI_DOCS_HEADING,
        PI_1_5_DOCS_HEADING,
      );
    }
    const context = normalizeContext({
      messages: [system, { role: "user", content: "Edit the fixture.", timestamp: 1 }],
      tools,
    });
    let offered: unknown;
    const stream = runtime.stream(model, context, {
      sessionId: "offline-schema",
      signal: controller.signal,
      onPayload: (payload) => {
        offered = structuredClone(payload);
        return payload;
      },
    });
    for await (const _event of stream) {
    }
    const result = await stream.result();
    assert.ok(requests.length, "SDK made a real localhost request");
    const request = requests[0];
    const advertised = request.tools as Array<{
      name: string;
      description: string;
      input_schema: unknown;
    }>;
    assert.deepEqual(
      advertised.map((t) => t.name).sort(),
      tools.map((t) => PREFIX + t.name).sort(),
    );
    for (const tool of tools) {
      const actual = advertised.find((t) => t.name === PREFIX + tool.name);
      assert.ok(actual, `missing ${tool.name}`);
      assert.deepEqual(actual.input_schema, JSON.parse(JSON.stringify(tool.parameters)), tool.name);
      assert.equal(actual.description, tool.description, `${tool.name} description`);
    }
    const systemText = JSON.stringify(request.system);
    if (layout === "legacy") {
      for (const tool of tools) assert.ok(systemText.includes(PREFIX + tool.name));
    } else {
      assert.ok(
        !systemText.includes("<tools>"),
        "must not reconstruct the duplicate prompt directory",
      );
    }
    assert.ok(!systemText.includes("The tool descriptions below use short names."));
    assert.ok(offered);
    assert.equal(result.stopReason, "toolUse", JSON.stringify(result));
    const call = result.content.find((block) => block.type === "toolCall");
    assert.ok(call && call.type === "toolCall");
    assert.equal(call.name, "edit");
    assert.deepEqual(call.arguments, input);
  } finally {
    clearTimeout(expiry);
    controller.abort();
    await runtime.clear("fixture complete");
    for (const [key, value] of saved) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
    server.closeAllConnections();
    await new Promise<void>((resolve) => server.close(() => resolve()));
    await rm(directory, { recursive: true, force: true });
  }
}
for (const layout of ["legacy", "native-only"] as const) {
  test(
    `native SDK advertises exact Pi tool schemas and returns nested edit input (${layout})`,
    { timeout: 60_000 },
    () => checkToolSchemas(layout),
  );
}
