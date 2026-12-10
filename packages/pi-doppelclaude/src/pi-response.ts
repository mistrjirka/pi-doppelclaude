import type { ContentBlock } from "@anthropic-ai/sdk/resources/messages/messages";
import {
  type Api,
  type AssistantMessage,
  type AssistantMessageEventStream,
  createAssistantMessageEventStream,
  type JsonObject,
  type Model,
  type ProviderResponse,
  type StopReason,
  type ToolCall,
} from "@earendil-works/pi-ai";
import type {
  CommandUsageObservation,
  CoreResponseEvent,
  CoreResponseRecord,
} from "doppelclaude/core-response";
import { PushQueue } from "doppelclaude/query-state";
import { parse as parsePartialJsonText } from "partial-json";
import { narrationSignature, narrationText } from "./narration.js";
import { applySdkUsage, reconcileSdkModelUsage } from "./pi-usage.js";

function stopReason(record: CoreResponseRecord): { reason: StopReason; error?: string } {
  if (record.error) return { reason: record.error.reason, error: record.error.message };
  switch (record.message.stop_reason as string | null) {
    case "end_turn":
    case "stop_sequence":
    case "pause_turn":
      return { reason: "stop" };
    case "max_tokens":
      return { reason: "length" };
    case "tool_use":
      return { reason: "toolUse" };
    case "refusal":
      return { reason: "error", error: "The model refused to complete the request" };
    case "sensitive":
      return { reason: "error", error: "Provider stopped with: sensitive" };
    case "model_context_window_exceeded":
      return { reason: "error", error: "The conversation exceeded the model's context window" };
    default:
      return { reason: "error", error: `Unhandled stop reason: ${record.message.stop_reason}` };
  }
}

/** Native blocks pi holds a block for. The final reconciliation pairs them with pi's
 *  content by position, so this one list decides both sides. */
function isShownBlock(block: ContentBlock): boolean {
  return (
    block.type === "text" ||
    block.type === "thinking" ||
    block.type === "redacted_thinking" ||
    block.type === "tool_use"
  );
}

function createMessage(model: Model<Api>, responseId: string | undefined): AssistantMessage {
  return {
    role: "assistant",
    content: [],
    api: model.api,
    provider: model.provider,
    model: model.id,
    usage: {
      input: 0,
      output: 0,
      cacheRead: 0,
      cacheWrite: 0,
      totalTokens: 0,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
    },
    stopReason: "pending",
    responseId,
    timestamp: Date.now(),
  };
}

export interface PiResponseAdapter {
  readonly native: PushQueue<CoreResponseEvent>;
  readonly stream: AssistantMessageEventStream;
  /** Ends pi's stream with an error; later native events only settle usage accounting. */
  fail(error: unknown): void;
}

/** Command-scoped accounting deliberately outlives individual streams: the SDK result for a
 * tool command arrives after its tool-use response has already closed. */
export function createPiResponseRuntime() {
  const messages = new Map<string, AssistantMessage>();
  const terminalResponses = new Set<string>();
  const pendingUsage = new Map<
    string,
    { observation: CommandUsageObservation; model: Model<Api> }
  >();

  function reconcileUsage(observation: CommandUsageObservation, model: Model<Api>): boolean {
    const outputs = observation.responseIds.flatMap((id) => {
      const output = messages.get(id);
      return output ? [output] : [];
    });
    if (
      outputs.length !== observation.responseIds.length ||
      observation.responseIds.some((id) => !terminalResponses.has(id))
    )
      return false;
    if (observation.modelUsage) reconcileSdkModelUsage(outputs, observation.modelUsage, model);
    pendingUsage.delete(observation.commandId);
    for (const id of observation.responseIds) {
      messages.delete(id);
      terminalResponses.delete(id);
    }
    return true;
  }

  function retryPendingUsage(): void {
    for (const { observation, model } of pendingUsage.values()) reconcileUsage(observation, model);
  }

  function observeUsage(observation: CommandUsageObservation, model: Model<Api>): void {
    if (!reconcileUsage(observation, model))
      pendingUsage.set(observation.commandId, { observation, model });
  }

  function adapt(
    model: Model<Api>,
    onResponse?: (response: ProviderResponse, model: Model<Api>) => void | Promise<void>,
    abort?: () => void,
  ): PiResponseAdapter {
    const native = new PushQueue<CoreResponseEvent>();
    const stream = createAssistantMessageEventStream();
    let output: AssistantMessage | undefined;
    let failure: AssistantMessage | undefined;
    // Native block index -> pi content index. `positions` outlives the block, because
    // narration can be marked after its block has stopped.
    const positions = new Map<number, number>();
    const openBlocks = new Map<number, number>();
    const partialToolJson = new Map<number, string>();
    // Open thinking blocks marked as narration. They turn into text when they stop, so a
    // signature delta that arrives after the mark still lands on the thinking block.
    const pendingNarration = new Set<number>();

    // The block already streamed as thinking, and nothing can retract those events. The
    // text events that follow carry the same words, and every pi snapshot from here on
    // holds the block as text.
    function showNarration(message: AssistantMessage, index: number): void {
      const block = message.content[index];
      if (block?.type !== "thinking") return;
      const text = narrationText(block);
      message.content[index] = text;
      stream.push({ type: "text_start", contentIndex: index, partial: message });
      stream.push({ type: "text_delta", contentIndex: index, delta: text.text, partial: message });
      stream.push({ type: "text_end", contentIndex: index, content: text.text, partial: message });
    }

    function fail(error: unknown, responseId?: string): void {
      if (!output) {
        output = createMessage(model, responseId);
        stream.push({ type: "start", partial: output });
      }
      output.stopReason = "error";
      output.errorMessage = error instanceof Error ? error.message : String(error);
      stream.push({ type: "error", reason: "error", error: output });
      stream.end(output);
      failure = output;
    }

    function settleFailed(failed: AssistantMessage, responseId: string): void {
      messages.set(responseId, failed);
      terminalResponses.add(responseId);
      retryPendingUsage();
    }

    // Claude Code makes the HTTP calls, so pi hears only their statuses — a retried failure,
    // the start of a streamed success, or the failure a turn ended on — and never headers.
    async function reportResponse(status: number, responseId: string | undefined): Promise<void> {
      try {
        await onResponse?.({ status, headers: {} }, model);
      } catch (error) {
        fail(error, responseId);
        abort?.();
      }
    }

    queueMicrotask(async () => {
      for await (const event of native) {
        if (failure) {
          if (event.type === "response" || event.type === "terminal_error")
            settleFailed(failure, event.response.id);
          continue;
        }
        if (event.type === "api_retry") {
          if (!output) await reportResponse(event.status, undefined);
        } else if (event.type === "message_start") {
          if (!output) await reportResponse(200, event.message.id);
          if (failure) continue;
          output ??= createMessage(model, event.message.id);
          messages.set(event.message.id, output);
          if (event.message.model !== model.id) output.responseModel = event.message.model;
          applySdkUsage(output, event.message.usage, model);
          stream.push({ type: "start", partial: output });
        } else if (event.type === "content_block_start" && output) {
          const index = output.content.length;
          const block = event.content_block;
          if (isShownBlock(block)) {
            positions.set(event.index, index);
            openBlocks.set(event.index, index);
          }
          if (block.type === "text") {
            output.content.push({ type: "text", text: block.text });
            stream.push({ type: "text_start", contentIndex: index, partial: output });
          } else if (block.type === "thinking") {
            output.content.push({
              type: "thinking",
              thinking: block.thinking,
              thinkingSignature: block.signature,
            });
            stream.push({ type: "thinking_start", contentIndex: index, partial: output });
          } else if (block.type === "redacted_thinking") {
            // Same shape as pi's own Anthropic provider, so a rebuild returns the data.
            output.content.push({
              type: "thinking",
              thinking: "[Reasoning redacted]",
              thinkingSignature: block.data,
              redacted: true,
            });
            stream.push({ type: "thinking_start", contentIndex: index, partial: output });
          } else if (block.type === "tool_use") {
            partialToolJson.set(event.index, "");
            output.content.push({
              type: "toolCall",
              id: block.id,
              name: block.name,
              arguments: (block.input as JsonObject) ?? {},
            });
            stream.push({ type: "toolcall_start", contentIndex: index, partial: output });
          }
        } else if (event.type === "content_block_delta" && output) {
          const index = openBlocks.get(event.index);
          if (index === undefined) continue;
          const block = output.content[index];
          if (event.delta.type === "text_delta" && block.type === "text") {
            block.text += event.delta.text;
            stream.push({
              type: "text_delta",
              contentIndex: index,
              delta: event.delta.text,
              partial: output,
            });
          } else if (event.delta.type === "thinking_delta" && block.type === "thinking") {
            block.thinking += event.delta.thinking;
            stream.push({
              type: "thinking_delta",
              contentIndex: index,
              delta: event.delta.thinking,
              partial: output,
            });
          } else if (event.delta.type === "signature_delta" && block.type === "thinking") {
            block.thinkingSignature = (block.thinkingSignature ?? "") + event.delta.signature;
          } else if (event.delta.type === "input_json_delta" && block.type === "toolCall") {
            const json = (partialToolJson.get(event.index) ?? "") + event.delta.partial_json;
            partialToolJson.set(event.index, json);
            try {
              const parsed = parsePartialJsonText(json);
              if (typeof parsed === "object" && parsed !== null)
                block.arguments = parsed as JsonObject;
            } catch {}
            stream.push({
              type: "toolcall_delta",
              contentIndex: index,
              delta: event.delta.partial_json,
              partial: output,
            });
          }
        } else if (event.type === "content_block_stop" && output) {
          const index = openBlocks.get(event.index);
          if (index === undefined) continue;
          openBlocks.delete(event.index);
          partialToolJson.delete(event.index);
          const block = output.content[index];
          if (pendingNarration.delete(index)) showNarration(output, index);
          else if (block.type === "text")
            stream.push({
              type: "text_end",
              contentIndex: index,
              content: block.text,
              partial: output,
            });
          else if (block.type === "thinking")
            stream.push({
              type: "thinking_end",
              contentIndex: index,
              content: block.thinking,
              partial: output,
            });
          else if (block.type === "toolCall")
            stream.push({
              type: "toolcall_end",
              contentIndex: index,
              toolCall: block as ToolCall,
              partial: output,
            });
        } else if (event.type === "narration" && output) {
          const index = positions.get(event.index);
          if (index === undefined) continue;
          if (openBlocks.has(event.index)) pendingNarration.add(index);
          else showNarration(output, index);
        } else if (event.type === "message_delta" && output) {
          applySdkUsage(output, event.usage, model);
        } else if (event.type === "response" || event.type === "terminal_error") {
          if (!output) {
            if (event.type === "terminal_error" && event.retryableStatus) {
              await reportResponse(event.retryableStatus, event.response.id);
              if (failure) {
                settleFailed(failure, event.response.id);
                continue;
              }
            }
            output = createMessage(model, event.response.id);
            stream.push({ type: "start", partial: output });
          }
          messages.set(event.response.id, output);
          if (event.response.message.model !== model.id)
            output.responseModel = event.response.message.model;
          const supported = event.response.message.content.filter(isShownBlock);
          for (let index = 0; index < supported.length; index++) {
            const source = supported[index];
            const target = output.content[index];
            if (source?.type === "text" && target?.type === "text") target.text = source.text;
            else if (
              source?.type === "thinking" &&
              target?.type === "text" &&
              narrationSignature(target) !== undefined
            ) {
              output.content[index] = narrationText({
                type: "thinking",
                thinking: source.thinking,
                thinkingSignature: source.signature,
              });
            } else if (source?.type === "thinking" && target?.type === "thinking") {
              target.thinking = source.thinking;
              target.thinkingSignature = source.signature;
            } else if (source?.type === "tool_use" && target?.type === "toolCall") {
              target.name = source.name;
              target.arguments = source.input as JsonObject;
            }
          }
          applySdkUsage(output, event.response.message.usage, model);
          terminalResponses.add(event.response.id);
          retryPendingUsage();
          const terminal = stopReason(event.response);
          output.stopReason = terminal.reason;
          output.errorMessage = terminal.error;
          if (event.response.rawStopReason) output.rawStopReason = event.response.rawStopReason;
          if (terminal.reason === "error" || terminal.reason === "aborted")
            stream.push({ type: "error", reason: terminal.reason, error: output });
          else if (terminal.reason !== "pending")
            stream.push({ type: "done", reason: terminal.reason, message: output });
          stream.end(output);
        }
      }
    });
    return { native, stream, fail };
  }

  return { adapt, observeUsage };
}
