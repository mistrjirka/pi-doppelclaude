import type { Options, Query, SDKUserMessage } from "@anthropic-ai/claude-agent-sdk";
import {
  type Api,
  type AssistantMessageEventStream,
  type Context,
  type Model,
  normalizeContext,
  type SimpleStreamOptions,
  type TranscriptContext,
} from "@earendil-works/pi-ai";
import type { ExtensionUIContext } from "@earendil-works/pi-coding-agent";
import { createBridgeRuntime } from "doppelclaude/bridge-runtime";
import { debug } from "doppelclaude/debug";
import type { RefusalEntryData } from "doppelclaude/refusal-data";
import type { RuntimeRequest } from "doppelclaude/runtime-request";
import { logServedContextWindow } from "doppelclaude/sdk-result";
import type { BridgeSessionStore } from "doppelclaude/session-store";
import { convertPiMessages, readPiTranscript } from "./convert.js";
import type { BridgeModelCatalog } from "./model-catalog.js";
import { createPiResponseRuntime } from "./pi-response.js";
import { createPiSideQuestionStream } from "./pi-side-question.js";
import { applyPayloadHook } from "./provider-payload.js";
import type { ProviderSettings } from "./settings.js";
import { planTurn, resolveMcpTools } from "./turn-plan.js";

/** Status key carrying the account usage meter, read by front ends such as PiTTy. */
export const USAGE_STATUS_KEY = "doppelclaude.usage.v1";

export interface PiBridgeRuntimeDependencies {
  providerSettings: ProviderSettings;
  queryFactory?(request: { prompt: AsyncIterable<SDKUserMessage>; options?: Options }): Query;
  sessionStore?: BridgeSessionStore;
  modelCatalog?: BridgeModelCatalog;
}

export interface BridgeHost {
  ui: ExtensionUIContext;
  sessionId?: string;
  appendEntry(customType: string, data: RefusalEntryData): void;
}

/** Pi-only adapter. Conversion, provider settings, model metadata, and response accounting stop here. */
export function createPiBridgeRuntime(dependencies: PiBridgeRuntimeDependencies) {
  let host: BridgeHost | null = null;
  const responses = createPiResponseRuntime();
  const models = new Map<string, Model<Api>>();
  const core = createBridgeRuntime({
    queryFactory: dependencies.queryFactory,
    sessionStore: dependencies.sessionStore,
    allowExtraUsage: dependencies.providerSettings.allowExtraUsage,
    notify: (message, level) => host?.ui.notify(message, level),
    refusal: (customType, data) => host?.appendEntry(customType, data),
    observeUsage: (sessionId, snapshot) => {
      if (host?.sessionId && host.sessionId !== sessionId) return;
      host?.ui.setStatus(USAGE_STATUS_KEY, JSON.stringify({ ...snapshot, sessionId }));
    },
    observeServedModel: (id) => dependencies.modelCatalog?.noteServedModel(id),
    observeCommandUsage: (usage) => {
      const model = models.get(usage.requestedModel);
      if (model) {
        logServedContextWindow(debug, "result", usage, model.contextWindow);
        responses.observeUsage(usage, model);
      }
    },
  });

  function stream(
    model: Model<Api>,
    context: TranscriptContext,
    options?: SimpleStreamOptions,
    explicitReplay = false,
  ): AssistantMessageEventStream {
    models.set(model.id, model);
    const transcript = readPiTranscript(context);
    const turnTools = resolveMcpTools(transcript.tools, options?.toolChoice);
    const nativeMessages = convertPiMessages(
      transcript.messages,
      turnTools.customToolNameToSdk,
    ).anthropicMessages;
    const persistent = Boolean(options?.sessionId);
    const plan = planTurn({
      model,
      piSystemMessage: transcript.systemMessage,
      toolNames: turnTools.customToolNameToSdk,
      options,
      providerSettings: dependencies.providerSettings,
      oneShot: !persistent,
    });
    const {
      cwd,
      model: sdkModel,
      systemPrompt,
      effort,
      mcpServers: _mcp,
      ...spawnOptions
    } = plan.queryOptions;
    const hookAbort = new AbortController();
    const request: RuntimeRequest = {
      conversationKey: options?.sessionId,
      ephemeral: !options?.sessionId,
      model: model.id,
      sdkModel,
      messages: nativeMessages,
      tools: turnTools.mcpTools.map((tool) => ({
        name: tool.name,
        description: tool.description,
        input_schema: tool.parameters as { type: "object" },
      })),
      systemPrompt,
      effort,
      maxTokens: options?.maxTokens,
      signal: options?.signal
        ? AbortSignal.any([options.signal, hookAbort.signal])
        : hookAbort.signal,
      cwd: cwd ?? process.cwd(),
      options: spawnOptions,
      toolNameToSdk: turnTools.customToolNameToSdk,
      toolNameToClient: turnTools.customToolNameToPi,
      observeCacheTiming: (timing) =>
        options?.onProviderStreamEvent?.({ type: "prompt_cache_timing", ...timing }, model),
    };
    const adapter = responses.adapt(model, options?.onResponse, () => hookAbort.abort());
    void (async () => {
      // The core throws synchronously on broken invariants. Uncaught here, the throw is an
      // unhandled rejection and pi's stream never ends, so pi waits forever.
      try {
        const sent = await applyPayloadHook(request, model, options?.onPayload);
        const native = explicitReplay ? core.replay(sent) : core.turn(sent);
        for await (const event of native) adapter.native.push(event);
      } catch (error) {
        adapter.fail(error);
      } finally {
        adapter.native.end();
      }
    })();
    return adapter.stream;
  }

  return {
    stream: (model: Model<Api>, context: TranscriptContext, options?: SimpleStreamOptions) =>
      stream(model, context, options),
    streamSideQuestion: createPiSideQuestionStream(core.sideQuestion),
    getUsage: core.getUsage,
    prepareCompaction(request: {
      sessionId: string;
      model: Model<Api>;
      context: Context | TranscriptContext;
      customInstructions?: string;
      signal?: AbortSignal;
    }) {
      const transcript = readPiTranscript(normalizeContext(request.context));
      const tools = resolveMcpTools(transcript.tools, undefined);
      const messages = convertPiMessages(
        transcript.messages,
        tools.customToolNameToSdk,
      ).anthropicMessages;
      return core.prepareCompaction({
        conversationKey: request.sessionId,
        model: request.model.id,
        messages,
        customInstructions: request.customInstructions,
        maxOutputTokens: request.model.maxTokens,
        signal: request.signal,
      });
    },
    replay: (model: Model<Api>, context: TranscriptContext, options?: SimpleStreamOptions) =>
      stream(model, context, options, true),
    setHost(next: BridgeHost | null) {
      host = next;
    },
    clear: core.clear,
    closePersistent: core.closePersistent,
    markRebuild: core.markRebuild,
    designateHost: core.designateHost,
    test: core.test,
  };
}
