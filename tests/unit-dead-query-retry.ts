/**
 * A query that dies out from under a turn — a torn-down subprocess, revoked OAuth
 * credentials — is not a verdict on the request. The turn is respawned and replayed
 * once, and only while nothing of it has reached pi. Drives the real runtime with a
 * fake SDK query.
 */

import assert from "node:assert/strict";
import { describe, it } from "node:test";
import type { Query, SDKMessage, SDKUserMessage } from "@anthropic-ai/claude-agent-sdk";
import {
  type Api,
  type AssistantMessageEvent,
  type Model,
  normalizeContext,
  type Message as PiMessage,
  type SimpleStreamOptions,
  type Tool,
} from "@earendil-works/pi-ai";
import { createSession } from "cc-session-io";
import {
  type BridgeExecutionObservation,
  createBridgeRuntime as createCoreBridgeRuntime,
} from "doppelclaude/bridge-runtime";
import { PushQueue } from "doppelclaude/query-state";
import { BridgeSessionStore } from "doppelclaude/session-store";
import { projectCatalogModels } from "pi-doppelclaude/models";
import { createPiBridgeRuntime as createBridgeRuntime } from "pi-doppelclaude/pi-runtime";
import { Type } from "typebox";
import { record, until } from "./lib/turns.js";

const [fakeModel] = projectCatalogModels(
  [
    {
      id: "claude-haiku-4-5",
      api: "anthropic-messages",
      provider: "anthropic",
      baseUrl: "https://api.anthropic.com",
      contextWindow: 200_000,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    } as unknown as Model<Api>,
  ],
  new Set(["claude-haiku-4-5"]),
);

const QUERY_CLOSED = "Query closed before response received";
/** These turns are the host conversation's, so the runtime is told the host is this caller. */
const HOST_SESSION = "host-session-id";
const REVOKED = "Failed to authenticate. API Error: 401 OAuth access token has been revoked.";

interface QueryScript {
  /** Rejects `initializationResult()`, the way a subprocess that never came up does. */
  failInit?: string;
  messages?: SDKMessage[];
  /** Rejects the consumer once the scripted messages run out, the way a torn-down transport does. */
  throwAfterMessages?: string;
  /** Stays open until the test kills it, so a failure can be ordered after an abort. */
  stayOpen?: boolean;
  /** Rejects the control requests a reused query answers before a pushed turn. */
  failControl?: string;
  hangOnInterrupt?: boolean;
  interruptReceipt?: Promise<{ still_queued: string[] }>;
}

/** One spawned query, as the handle a test needs to drive or kill it mid-flight. */
interface SpawnedQuery {
  fail(message: string): void;
  /** Yields more SDK messages from a query the test left open. */
  emit(messages: SDKMessage[]): void;
  /** What the runtime prompted this query with, in order. */
  prompts: SDKUserMessage[];
  /** The runtime closed this query's input. A live query whose input is already closed is
   *  a one-shot: the turn it was spawned for is all of it. */
  promptsEnded: boolean;
  interrupts: number;
}

function makeHarness(scripts: QueryScript[]) {
  const spawned: SpawnedQuery[] = [];
  const store = new BridgeSessionStore();
  const runtime = createBridgeRuntime({
    providerSettings: { systemPromptMode: "claude-code" },
    sessionStore: store,
    queryFactory: (request) => {
      const script = scripts[spawned.length];
      assert.ok(script, `unexpected query spawn #${spawned.length + 1}`);
      const queue = new PushQueue<SDKMessage>();
      let pendingError = script.throwAfterMessages ?? null;
      const prompts: SDKUserMessage[] = [];
      let promptsEnded = false;
      let interrupts = 0;
      void (async () => {
        for await (const message of request.prompt) prompts.push(message);
        promptsEnded = true;
      })();
      spawned.push({
        fail(message) {
          pendingError = message;
          queue.end();
        },
        emit(messages) {
          for (const message of messages) queue.push(message);
        },
        prompts,
        get promptsEnded() {
          return promptsEnded;
        },
        get interrupts() {
          return interrupts;
        },
      });
      for (const message of script.messages ?? []) queue.push(message);
      if (!script.stayOpen) queue.end();
      const iterate = async function* () {
        for await (const message of queue) yield message;
        if (pendingError) throw new Error(pendingError);
      };
      return {
        [Symbol.asyncIterator]: () => iterate()[Symbol.asyncIterator](),
        initializationResult: async () => {
          if (script.failInit) throw new Error(script.failInit);
          return {};
        },
        setMcpServers: async () => {
          if (script.failControl) throw new Error(script.failControl);
          return { added: ["custom-tools"], removed: ["custom-tools"], errors: {} };
        },
        setModel: async () => {
          if (script.failControl) throw new Error(script.failControl);
        },
        interrupt: async () => {
          interrupts++;
          if (script.hangOnInterrupt) return new Promise(() => {});
          return script.interruptReceipt ?? {};
        },
        close: () => queue.end(),
      } as unknown as Query;
    },
  });
  void runtime.designateHost(HOST_SESSION);
  return { runtime, spawned, store };
}

function stream(
  runtime: ReturnType<typeof makeHarness>["runtime"],
  messages: unknown[],
  options?: SimpleStreamOptions,
  tools: Tool[] = [],
) {
  return runtime.stream(
    fakeModel,
    normalizeContext({
      systemPrompt: "",
      messages: messages as PiMessage[],
      tools,
    }),
    { sessionId: HOST_SESSION, ...options },
  );
}

function textEvents(text: string): SDKMessage[] {
  return [
    { type: "stream_event", event: { type: "message_start", message: { usage: {} } } },
    {
      type: "stream_event",
      event: { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
    },
    {
      type: "stream_event",
      event: { type: "content_block_delta", index: 0, delta: { type: "text_delta", text } },
    },
    { type: "stream_event", event: { type: "content_block_stop", index: 0 } },
    { type: "stream_event", event: { type: "message_delta", delta: { stop_reason: "end_turn" } } },
    { type: "stream_event", event: { type: "message_stop" } },
  ] as unknown as SDKMessage[];
}

const successResult = {
  type: "result",
  subtype: "success",
  result: "",
  is_error: false,
  modelUsage: {},
} as unknown as SDKMessage;
const EDE = "[ede_diagnostic] result_type=user last_content_type=n/a stop_reason=tool_use";
const edeResult = {
  type: "result",
  subtype: "error_during_execution",
  is_error: true,
  errors: [EDE],
  modelUsage: {},
} as unknown as SDKMessage;
const revokedResult = {
  type: "result",
  subtype: "error_during_execution",
  is_error: true,
  error: REVOKED,
  modelUsage: {},
} as unknown as SDKMessage;

function texts(events: AssistantMessageEvent[]) {
  return events.flatMap((event) => (event.type === "text_end" ? [event.content] : []));
}

function terminalError(events: AssistantMessageEvent[]) {
  const last = events.at(-1);
  return last?.type === "error" ? last.error.errorMessage : null;
}

const prompt = [{ role: "user", content: "go" }];
// A second turn pi's history says is a straight continuation, so the runtime pushes it
// into the query it kept alive.
const secondPrompt = [
  ...prompt,
  { role: "assistant", content: [{ type: "text", text: "first" }] },
  { role: "user", content: "again" },
];
const bashTool = {
  name: "bash",
  description: "run a command",
  parameters: Type.Object({ command: Type.String() }),
} as unknown as Tool;

const TOOL_CALL_ID = "toolu_01";

/** A turn that ends in a tool call: pi renders it, then answers it in a second
 *  provider call whose history already carries the result. */
function toolCallEvents(): SDKMessage[] {
  return [
    { type: "stream_event", event: { type: "message_start", message: { usage: {} } } },
    {
      type: "stream_event",
      event: {
        type: "content_block_start",
        index: 0,
        content_block: {
          type: "tool_use",
          id: TOOL_CALL_ID,
          name: "mcp__custom-tools__bash",
          input: {},
        },
      },
    },
    {
      type: "stream_event",
      event: {
        type: "content_block_delta",
        index: 0,
        delta: { type: "input_json_delta", partial_json: '{"command":"ls"}' },
      },
    },
    { type: "stream_event", event: { type: "content_block_stop", index: 0 } },
    { type: "stream_event", event: { type: "message_stop" } },
  ] as unknown as SDKMessage[];
}

function answeredToolCall(priorMessages: unknown[]) {
  return [
    ...priorMessages,
    {
      role: "assistant",
      content: [{ type: "toolCall", id: TOOL_CALL_ID, name: "bash", arguments: { command: "ls" } }],
    },
    { role: "toolResult", toolCallId: TOOL_CALL_ID, content: "a.txt" },
  ];
}

const toolTurn = answeredToolCall(prompt);
const STEERING = "also check the log";

/** Runs the first turn to the tool call pi must answer, and returns the events of the
 *  continuation call that delivers the result. */
async function deliverToolResult(
  runtime: ReturnType<typeof makeHarness>["runtime"],
  messages: unknown[] = toolTurn,
) {
  const first = record(stream(runtime, prompt, undefined, [bashTool]));
  await first.done;
  assert.equal(
    first.events.at(-1)?.type,
    "done",
    "the first turn did not hand the tool call to pi",
  );
  // The continuation rides the query that made the call and stays open for its answer, so
  // this is the turn the caller drives; delivering the results is synchronous with the call.
  return record(stream(runtime, messages, undefined, [bashTool]));
}

describe("dead query retry", () => {
  it("keeps all pending user messages together when a fresh query retries", async () => {
    const { runtime, spawned } = makeHarness([
      { stayOpen: true },
      { messages: [...textEvents("alive"), successResult] },
    ]);
    const turn = record(
      stream(runtime, [...prompt, { role: "user", content: "Historical project notes" }]),
    );
    await until(() => spawned[0]?.prompts.length === 1, "the complete pending input to be sent");
    spawned[0].fail(QUERY_CLOSED);
    await turn.done;
    assert.equal(spawned.length, 2);
    const expected = [
      { type: "text", text: "go" },
      { type: "text", text: "Historical project notes" },
    ];
    assert.deepEqual(
      spawned.map((query) => query.prompts[0]?.message.content),
      [expected, expected],
    );
    assert.deepEqual(texts(turn.events), ["alive"]);
  });

  it("replays the turn once on a fresh subprocess and answers from it", async () => {
    const { runtime, spawned } = makeHarness([
      { failInit: QUERY_CLOSED },
      { messages: [...textEvents("alive"), successResult] },
    ]);
    const turn = record(stream(runtime, prompt));
    await turn.done;

    assert.equal(spawned.length, 2, "the dead query was not respawned");
    assert.deepEqual(texts(turn.events), ["alive"]);
    assert.equal(turn.events.at(-1)?.type, "done", "the retry's answer did not complete the turn");
    assert.equal(
      turn.events.filter((event) => event.type === "start").length,
      1,
      "pi saw the turn start twice",
    );
  });

  it("records the retry and the query it spawned", async () => {
    const observations: BridgeExecutionObservation[] = [];
    let spawns = 0;
    const core = createCoreBridgeRuntime({
      observeExecution: (event) => observations.push(event),
      queryFactory: () => {
        const first = spawns++ === 0;
        return {
          async *[Symbol.asyncIterator]() {
            if (first) throw new Error(QUERY_CLOSED);
            yield* [...textEvents("alive"), successResult];
          },
          initializationResult: async () => {
            if (first) throw new Error(QUERY_CLOSED);
            return {};
          },
          interrupt: async () => ({}),
          close() {},
        } as unknown as Query;
      },
    });
    for await (const _event of core.turn({
      model: "claude-haiku-4-5",
      messages: [{ role: "user", content: "test" }],
      cwd: process.cwd(),
    }));

    const retries = observations.flatMap((event) =>
      event.event === "compensation" && event.kind === "dead_query_retry" ? [event.detail] : [],
    );
    assert.deepEqual(retries, ["retried"]);
    assert.deepEqual(
      observations.flatMap((event) => (event.event === "query_created" ? [event.trigger] : [])),
      ["turn", "dead_query_retry"],
    );
  });

  it("reports the failure when the replay dies the same way", async () => {
    const { runtime, spawned } = makeHarness([
      { failInit: QUERY_CLOSED },
      { failInit: QUERY_CLOSED },
    ]);
    const turn = record(stream(runtime, prompt));
    await turn.done;

    assert.equal(spawned.length, 2, "exactly one retry, and the second failure is final");
    assert.equal(terminalError(turn.events), QUERY_CLOSED);
  });

  it("tells the user how to re-authenticate when a revoked token outlives the retry", async () => {
    const { runtime, spawned } = makeHarness([
      { messages: [revokedResult] },
      { messages: [revokedResult] },
    ]);
    const turn = record(stream(runtime, prompt));
    await turn.done;

    assert.equal(spawned.length, 2);
    const error = terminalError(turn.events);
    assert.match(error, /401 OAuth access token has been revoked/);
    assert.match(
      error,
      /claude \/login/,
      "a revoked credential is only actionable in Claude Code's own terms",
    );
  });

  it("recovers silently when the token was revoked only for the first subprocess", async () => {
    const { runtime, spawned } = makeHarness([
      { messages: [revokedResult] },
      { messages: [...textEvents("refreshed"), successResult] },
    ]);
    const turn = record(stream(runtime, prompt));
    await turn.done;

    assert.equal(spawned.length, 2);
    assert.deepEqual(texts(turn.events), ["refreshed"]);
    assert.equal(terminalError(turn.events), null, "a self-healed turn must not report a failure");
  });

  it("recovers when Claude reports OAuth revocation without the HTTP status", async () => {
    const { runtime, spawned } = makeHarness([
      {
        messages: [
          {
            ...revokedResult,
            error:
              "Failed to authenticate: OAuth token revoked. Please log in again or contact your administrator.",
          } as SDKMessage,
        ],
      },
      { messages: [...textEvents("refreshed"), successResult] },
    ]);
    const turn = record(stream(runtime, prompt));
    await turn.done;
    assert.equal(spawned.length, 2);
    assert.deepEqual(texts(turn.events), ["refreshed"]);
    assert.equal(terminalError(turn.events), null);
  });

  it("never replays a turn the user aborted", async () => {
    const controller = new AbortController();
    const { runtime, spawned } = makeHarness([{ stayOpen: true, hangOnInterrupt: true }]);
    const turn = record(
      stream(runtime, prompt, { signal: controller.signal } as SimpleStreamOptions),
    );
    await until(() => spawned[0]?.prompts.length === 1, "the turn to reach a live query");
    controller.abort();
    // The interrupt never lands and the subprocess dies instead: a dead query, but one the
    // user has already walked away from.
    spawned[0].fail(QUERY_CLOSED);
    await turn.done;

    assert.equal(spawned.length, 1, "an aborted turn was respawned");
    assert.equal(turn.events.at(-1)?.type, "error");
  });

  const interruptedPrompt = [
    ...secondPrompt,
    { role: "assistant", content: [{ type: "text", text: "partial" }], stopReason: "aborted" },
    { role: "user", content: STEERING },
  ];
  const sessionId = "11111111-1111-4111-8111-111111111111";

  for (const receiptFirst of [true, false]) {
    it(`serializes instant steering behind the interrupted primary (${receiptFirst ? "receipt" : "result"} first)`, async () => {
      let acknowledge!: (receipt: { still_queued: string[] }) => void;
      const interruptReceipt = new Promise<{ still_queued: string[] }>((resolve) => {
        acknowledge = resolve;
      });
      const { runtime, spawned } = makeHarness([
        { stayOpen: true, messages: [...textEvents("first"), successResult], interruptReceipt },
      ]);
      await record(stream(runtime, prompt)).done;
      runtime.test.setHostSession({ sessionId, cursor: 1 });
      const controller = new AbortController();
      const interrupted = record(stream(runtime, secondPrompt, { signal: controller.signal }));
      await until(() => spawned[0]?.prompts.length === 2, "the current primary turn");
      controller.abort();

      // Pi observes its own abort synchronously and submits the next request
      // before Claude Code can commit the interrupted turn to its mirror.
      const steered = record(stream(runtime, interruptedPrompt));
      const receipt = () => acknowledge({ still_queued: [] });
      const result = () =>
        spawned[0].emit([
          {
            ...successResult,
            session_id: sessionId,
            terminal_reason: "aborted_streaming",
          } as SDKMessage,
        ]);
      if (receiptFirst) receipt();
      else result();
      await new Promise<void>((resolve) => setImmediate(resolve));
      assert.equal(spawned.length, 1, "the successor must not spawn a reentrant query");
      assert.equal(spawned[0].prompts.length, 2, "one cancellation signal is not enough");

      if (receiptFirst) result();
      else receipt();
      await interrupted.done;
      await until(() => spawned[0]?.prompts.length === 3, "the steer on the original query");
      assert.equal(spawned[0].prompts[2]?.message.content, STEERING);
      assert.equal(spawned[0].promptsEnded, false);
      spawned[0].emit([...textEvents("steered"), successResult]);
      await steered.done;
      assert.deepEqual(texts(steered.events), ["steered"]);
      assert.equal(spawned.length, 1);
      const closing = runtime.clear("test complete");
      spawned[0].fail(QUERY_CLOSED);
      await closing;
    });
  }

  it("waits for a failed interrupt to fence the old query before rebuilding", async () => {
    const { runtime, spawned } = makeHarness([
      { stayOpen: true, messages: [...textEvents("first"), successResult], hangOnInterrupt: true },
      { messages: [...textEvents("steered"), successResult] },
    ]);
    await record(stream(runtime, prompt)).done;
    runtime.test.setHostSession({ sessionId, cursor: 1 });
    const controller = new AbortController();
    const interrupted = record(stream(runtime, secondPrompt, { signal: controller.signal }));
    await until(() => spawned[0]?.prompts.length === 2, "the current primary turn");
    controller.abort();
    const steered = record(stream(runtime, interruptedPrompt));
    assert.equal(spawned.length, 1);
    spawned[0].fail(QUERY_CLOSED);
    await interrupted.done;
    await steered.done;
    assert.equal(spawned.length, 2);
    assert.equal(spawned[0].promptsEnded, true);
    assert.deepEqual(texts(steered.events), ["steered"]);
    assert.equal(terminalError(steered.events), null);
  });

  it("does not deliver a successor cancelled while waiting for the interrupt", async () => {
    const { runtime, spawned } = makeHarness([
      { stayOpen: true, messages: [...textEvents("first"), successResult], hangOnInterrupt: true },
    ]);
    await record(stream(runtime, prompt)).done;
    runtime.test.setHostSession({ sessionId, cursor: 1 });
    const controller = new AbortController();
    const interrupted = record(stream(runtime, secondPrompt, { signal: controller.signal }));
    await until(() => spawned[0]?.prompts.length === 2, "the current primary turn");
    controller.abort();
    const successor = new AbortController();
    const steered = record(stream(runtime, interruptedPrompt, { signal: successor.signal }));
    successor.abort();
    await steered.done;
    assert.equal(steered.events.at(-1)?.type, "error");
    spawned[0].fail(QUERY_CLOSED);
    await interrupted.done;
    await runtime.clear("test complete");
    assert.equal(spawned.length, 1);
    assert.equal(spawned[0].prompts.length, 2);
  });

  it("never replays a turn whose output already reached pi", async () => {
    const { runtime, spawned } = makeHarness([
      { messages: textEvents("half an answer"), throwAfterMessages: QUERY_CLOSED },
    ]);
    const turn = record(stream(runtime, prompt));
    await turn.done;

    assert.equal(spawned.length, 1, "replaying after partial delivery would duplicate the answer");
    assert.deepEqual(texts(turn.events), ["half an answer"]);
    assert.equal(terminalError(turn.events), QUERY_CLOSED);
  });

  it("replays a turn pushed into a query that had already died", async () => {
    const { runtime, spawned } = makeHarness([
      {
        stayOpen: true,
        failControl: QUERY_CLOSED,
        messages: [...textEvents("first"), successResult],
      },
      { messages: [...textEvents("second"), successResult] },
    ]);
    await record(stream(runtime, prompt)).done;
    assert.equal(spawned.length, 1, "the first turn should not have respawned anything");
    // A real turn learns its session id from Claude Code's init message; the fake query
    // names none, so the sync state a completed turn leaves behind is set here.
    runtime.test.setHostSession({ sessionId: "11111111-1111-4111-8111-111111111111", cursor: 1 });

    // The tool set changed, so the reused query is asked to reconcile its MCP servers —
    // and answers as a corpse.
    const second = record(
      stream(runtime, [...secondPrompt, { role: "user", content: "Warm recall" }], undefined, [
        bashTool,
      ]),
    );
    await second.done;

    assert.equal(spawned.length, 2, "the pushed-into corpse was not replaced");
    assert.deepEqual(spawned[1].prompts[0]?.message.content, [
      { type: "text", text: "again" },
      { type: "text", text: "Warm recall" },
    ]);
    assert.deepEqual(texts(second.events), ["second"]);
    assert.equal(terminalError(second.events), null);
  });

  it("replays a tool-result continuation the warm query died answering", async () => {
    const { runtime, spawned } = makeHarness([
      { stayOpen: true, messages: toolCallEvents() },
      { stayOpen: true },
    ]);
    const continuation = await deliverToolResult(runtime);
    assert.equal(spawned.length, 1, "the continuation must ride the query that made the call");

    // The warm query makes its first request with the result and finds its token revoked.
    spawned[0].fail(REVOKED);
    await until(() => spawned[1]?.prompts.length === 1, "the replay to be prompted");

    assert.equal(spawned.length, 2, "the dead continuation was not respawned");
    assert.match(
      String(spawned[1].prompts[0]?.message.content),
      /tool results/,
      "the replay must tell the fresh subprocess to answer from the results its transcript ends with",
    );
    assert.equal(
      spawned[1].promptsEnded,
      false,
      "the host's replay must come back warm, not as a one-shot",
    );

    spawned[1].emit([...textEvents("the tool said a.txt"), successResult]);
    await continuation.done;
    assert.deepEqual(texts(continuation.events), ["the tool said a.txt"]);
    assert.equal(
      continuation.events.at(-1)?.type,
      "done",
      "the replay's answer did not complete the turn",
    );
    assert.equal(
      continuation.events.filter((event) => event.type === "start").length,
      1,
      "pi saw the continuation start twice",
    );
  });

  it("retains the exact cached prefix on dead SDK tool-result retry", async () => {
    const { runtime, spawned, store } = makeHarness([
      { stayOpen: true, messages: toolCallEvents() },
      { stayOpen: true },
    ]);
    const continuation = await deliverToolResult(runtime);
    const mirrored = createSession({ projectPath: process.cwd() });
    mirrored.addUserMessage("go");
    mirrored.addAttachment({ type: "environment", snapshot: { workingDirectory: process.cwd() } });
    mirrored.addAssistantMessage([
      {
        type: "tool_use",
        id: TOOL_CALL_ID,
        name: "mcp__custom-tools__bash",
        input: { command: "ls" },
      },
    ]);
    store.replace(mirrored.sessionId, mirrored.records);
    const original = store.load(mirrored.sessionId);
    runtime.test.setHostSession({ sessionId: mirrored.sessionId, cursor: 3 });

    spawned[0].fail(QUERY_CLOSED);
    await until(() => spawned[1]?.prompts.length === 1, "the continuation retry");
    const recovered = store.load(mirrored.sessionId);
    assert.deepEqual(recovered?.slice(0, original?.length), original);
    assert.equal(recovered?.length, (original?.length ?? 0) + 1);
    const last = recovered?.at(-1)?.message as {
      content?: Array<{ type: string; tool_use_id?: string }>;
    };
    assert.equal(last.content?.[0]?.type, "tool_result");
    assert.equal(last.content?.[0]?.tool_use_id, TOOL_CALL_ID);

    spawned[1].emit([...textEvents("a.txt"), successResult]);
    await continuation.done;
    assert.deepEqual(texts(continuation.events), ["a.txt"]);
  });

  it("binds cancellation to the current tool-result continuation rather than the previous request", async () => {
    const previous = new AbortController();
    const current = new AbortController();
    const { runtime, spawned } = makeHarness([
      { stayOpen: true, messages: toolCallEvents(), hangOnInterrupt: true },
    ]);
    const first = record(stream(runtime, prompt, { signal: previous.signal }, [bashTool]));
    await first.done;
    const continuation = record(
      stream(
        runtime,
        [...toolTurn, { role: "user", content: STEERING }],
        { signal: current.signal },
        [bashTool],
      ),
    );
    await until(() => spawned[0]?.prompts.length === 2, "steering queued during continuation");
    previous.abort();
    const afterPrevious = spawned[0].interrupts;
    current.abort();
    const afterCurrent = spawned[0].interrupts;
    spawned[0].fail(QUERY_CLOSED);
    await continuation.done;
    await runtime.clear("test complete");
    assert.equal(afterPrevious, 0, "old request still cancelled the live continuation");
    assert.equal(afterCurrent, 1, "current request did not cancel its continuation");
  });

  it("carries steering forward when the query dies holding it", async () => {
    const { runtime, spawned } = makeHarness([
      { stayOpen: true, messages: toolCallEvents() },
      { messages: [...textEvents("log checked"), successResult] },
    ]);
    // Pi delivers the tool result and a message the user typed while the tool ran.
    const continuation = await deliverToolResult(runtime, [
      ...toolTurn,
      { role: "user", content: STEERING },
      { role: "user", content: "Steering recall" },
    ]);
    await until(
      () => spawned[0].prompts.length === 2,
      "the steering to be queued behind the tool result",
    );
    const expected = [
      { type: "text", text: STEERING },
      { type: "text", text: "Steering recall" },
    ];
    assert.deepEqual(
      spawned[0].prompts.at(-1)?.message.content,
      expected,
      "the steering never reached the warm query",
    );

    spawned[0].fail(REVOKED);
    await continuation.done;

    assert.equal(spawned.length, 2, "the dead continuation was not respawned");
    assert.deepEqual(
      spawned[1].prompts[0]?.message.content,
      expected,
      "steering died in the corpse's queue, so the replay must prompt with it instead of the tool-result nudge",
    );
    assert.deepEqual(texts(continuation.events), ["log checked"]);
    assert.equal(
      continuation.events.at(-1)?.type,
      "done",
      "the replay's answer did not complete the turn",
    );
  });

  const interruptedEdeResult = { ...edeResult, terminal_reason: "aborted_tools" } as SDKMessage;
  for (const [label, result] of [
    ["terminal", edeResult],
    ["interrupted", interruptedEdeResult],
  ] as const) {
    it(`recovers a ${label} SDK EDE result after steering a tool wait`, async () => {
      const { runtime, spawned } = makeHarness([
        { stayOpen: true, messages: toolCallEvents() },
        { messages: [...textEvents("answered new input"), successResult] },
      ]);
      const continuation = await deliverToolResult(runtime, [
        ...toolTurn,
        { role: "user", content: STEERING },
      ]);
      await until(() => spawned[0]?.prompts.length === 2, "queued steering");
      spawned[0].emit([result]);
      await until(() => spawned[1]?.prompts.length === 1, "fresh query receives steering");
      assert.equal(spawned[1].prompts[0]?.message.content, STEERING);
      await continuation.done;
      assert.equal(spawned.length, 2);
      assert.deepEqual(texts(continuation.events), ["answered new input"]);
      assert.equal(terminalError(continuation.events), null);
      assert.equal(continuation.events.filter((event) => event.type === "start").length, 1);
    });

    it(`reports a repeated ${label} EDE diagnostic after one recovery attempt`, async () => {
      const { runtime, spawned } = makeHarness([{ messages: [result] }, { messages: [result] }]);
      const turn = record(stream(runtime, prompt));
      await turn.done;
      assert.equal(spawned.length, 2);
      assert.equal(terminalError(turn.events), EDE);
    });

    it(`does not retry the ${label} EDE diagnostic after output is visible`, async () => {
      const { runtime, spawned } = makeHarness([{ messages: [...textEvents("partial"), result] }]);
      const turn = record(stream(runtime, prompt));
      await turn.done;
      assert.equal(spawned.length, 1);
      assert.deepEqual(texts(turn.events), ["partial"]);
      assert.equal(terminalError(turn.events), EDE);
    });
  }

  it("does not retry an interrupted EDE after a deliberate user abort", async () => {
    const controller = new AbortController();
    const { runtime, spawned } = makeHarness([{ stayOpen: true, hangOnInterrupt: true }]);
    const turn = record(
      stream(runtime, prompt, { signal: controller.signal } as SimpleStreamOptions),
    );
    await until(() => spawned[0]?.prompts.length === 1, "the turn to reach a live query");
    controller.abort();
    spawned[0].emit([interruptedEdeResult]);
    await turn.done;
    assert.equal(spawned.length, 1);
    assert.equal(turn.events.at(-1)?.type, "error");
    await runtime.clear("test complete");
  });

  it("does not retry an unrelated interrupted tool result", async () => {
    const result = {
      ...interruptedEdeResult,
      errors: ["Tool execution interrupted"],
    } as SDKMessage;
    const { runtime, spawned } = makeHarness([{ messages: [result] }]);
    const turn = record(stream(runtime, prompt));
    await turn.done;
    assert.equal(spawned.length, 1);
    assert.equal(terminalError(turn.events), "Tool execution interrupted");
  });

  it("does not import an in-flight task before a reentrant recall message", async () => {
    const { runtime, spawned } = makeHarness([
      { stayOpen: true },
      { messages: [...textEvents("child answered"), successResult] },
    ]);
    record(stream(runtime, prompt));
    await until(() => spawned[0]?.prompts.length === 1, "the primary task to be sent");
    runtime.test.setHostSession({ sessionId: "11111111-1111-4111-8111-111111111111", cursor: 1 });
    const nested = record(
      stream(runtime, [...prompt, { role: "user", content: "Reentrant recall" }]),
    );
    await nested.done;
    assert.equal(spawned.length, 2);
    assert.deepEqual(spawned[1].prompts[0]?.message.content, [
      { type: "text", text: "go" },
      { type: "text", text: "Reentrant recall" },
    ]);
    assert.deepEqual(texts(nested.events), ["child answered"]);
    await runtime.clear("test complete");
  });

  it("replays a reentrant query's continuation as another one-shot", async () => {
    const { runtime, spawned } = makeHarness([
      { stayOpen: true },
      { stayOpen: true, messages: toolCallEvents() },
      { stayOpen: true },
    ]);
    // The host's turn is never answered — it is the mid-flight query the next turn has to
    // reenter around, so its stream stays open for the rest of the test.
    record(stream(runtime, prompt));
    await until(() => spawned[0]?.prompts.length === 1, "the host's turn to reach a live query");
    // A turn arriving while the doppel's query is mid-flight gets a context of its own,
    // and a query that is a one-shot however it ends.
    const nestedPrompt = [...secondPrompt, { role: "user", content: "Child recall" }];
    const nested = record(stream(runtime, nestedPrompt, undefined, [bashTool]));
    await nested.done;
    assert.equal(spawned.length, 2, "the reentrant turn did not get its own query");
    assert.deepEqual(spawned[1].prompts[0]?.message.content, [
      { type: "text", text: "again" },
      { type: "text", text: "Child recall" },
    ]);
    assert.equal(
      nested.events.at(-1)?.type,
      "done",
      "the reentrant turn did not hand its tool call to pi",
    );

    const continuation = record(
      stream(runtime, answeredToolCall(nestedPrompt), undefined, [bashTool]),
    );
    spawned[1].fail(REVOKED);
    await until(() => spawned[2]?.promptsEnded === true, "the replay to be prompted and closed");

    assert.equal(spawned.length, 3, "the reentrant continuation was not respawned");
    assert.equal(
      spawned[2].promptsEnded,
      true,
      "a reentrant replay must stay a one-shot: prompted once, input closed",
    );

    spawned[2].emit([...textEvents("nested answer"), successResult]);
    await continuation.done;
    assert.deepEqual(texts(continuation.events), ["nested answer"]);
    assert.equal(
      continuation.events.at(-1)?.type,
      "done",
      "the replay's answer did not complete the turn",
    );
  });

  it("reports the failure when the replayed continuation dies too", async () => {
    const { runtime, spawned } = makeHarness([
      { stayOpen: true, messages: toolCallEvents() },
      { failInit: QUERY_CLOSED },
    ]);
    const continuation = await deliverToolResult(runtime);
    spawned[0].fail(REVOKED);
    await continuation.done;

    assert.equal(spawned.length, 2, "exactly one replay, and the second failure is final");
    assert.equal(terminalError(continuation.events), QUERY_CLOSED);
  });

  it("never replays a continuation whose output already reached pi", async () => {
    const { runtime, spawned } = makeHarness([{ stayOpen: true, messages: toolCallEvents() }]);
    const continuation = await deliverToolResult(runtime);
    spawned[0].emit(textEvents("half an answer"));
    await until(
      () => texts(continuation.events).length === 1,
      "the partial answer to reach pi, which is what forbids the replay",
    );
    spawned[0].fail(REVOKED);
    await continuation.done;

    assert.equal(spawned.length, 1, "replaying after partial delivery would duplicate the answer");
    assert.deepEqual(texts(continuation.events), ["half an answer"]);
    assert.match(terminalError(continuation.events), /401 OAuth access token has been revoked/);
  });

  it("leaves failures that are not a dead query alone", async () => {
    const { runtime, spawned } = makeHarness([
      { failInit: "Claude Code process exited with code 1" },
    ]);
    const turn = record(stream(runtime, prompt));
    await turn.done;

    assert.equal(spawned.length, 1);
    assert.equal(terminalError(turn.events), "Claude Code process exited with code 1");
  });
});
