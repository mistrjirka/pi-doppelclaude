// Narration: the words Claude writes to the user between tool calls, which the server
// returns as a signed thinking block. Pi shows thinking as hidden reasoning, so pi gets
// narration as text, and the text keeps the thinking signature. A rebuild then sends the
// API the same signed thinking block it produced. Pi's OpenAI commentary uses
// `textSignature` the same way, and pi drops it when the model changes.

import type { TextContent, ThinkingContent } from "@earendil-works/pi-ai";

const PREFIX = "doppelclaude-narration:v1:";

export function narrationText(block: ThinkingContent): TextContent {
  return {
    type: "text",
    text: block.thinking,
    ...(block.thinkingSignature ? { textSignature: PREFIX + block.thinkingSignature } : {}),
  };
}

/** The thinking signature of a narration text block, or undefined for ordinary text. */
export function narrationSignature(block: TextContent): string | undefined {
  const signature = block.textSignature;
  if (!signature?.startsWith(PREFIX)) return undefined;
  return signature.slice(PREFIX.length) || undefined;
}
