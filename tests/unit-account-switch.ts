import assert from "node:assert/strict";
import { describe, it } from "node:test";
import type { AccountSnapshot } from "pi-doppelclaude/account-probe";
import { switchClaudeAccount } from "pi-doppelclaude/account-switch";

function harness(
  env: NodeJS.ProcessEnv,
  probe: (seenDir: string | undefined) => AccountSnapshot | Error,
) {
  const closed: string[] = [];
  const probedDirs: Array<string | undefined> = [];
  const dependencies = {
    env,
    probe: async () => {
      probedDirs.push(env.CLAUDE_CONFIG_DIR);
      const result = probe(env.CLAUDE_CONFIG_DIR);
      if (result instanceof Error) throw result;
      return result;
    },
    closeWarmQuery: async (label: string) => {
      closed.push(label);
    },
    isDirectory: (path: string) => path.startsWith("/profiles/"),
  };
  return { dependencies, closed, probedDirs };
}

const available: AccountSnapshot = { available: true, supportedModels: [] };

describe("switchClaudeAccount", () => {
  it("probes the new directory, then closes the warm query", async () => {
    const env: NodeJS.ProcessEnv = { HOME: "/home/u" };
    const { dependencies, closed, probedDirs } = harness(env, () => available);
    const result = await switchClaudeAccount("/profiles/work", dependencies);
    assert.deepEqual(result, { ok: true, configDir: "/profiles/work", changed: true });
    assert.deepEqual(probedDirs, ["/profiles/work"]);
    assert.deepEqual(closed, ["account switch"]);
    assert.equal(env.CLAUDE_CONFIG_DIR, "/profiles/work");
  });

  it("restores the previous account when the new one is logged out", async () => {
    const env: NodeJS.ProcessEnv = { HOME: "/home/u", CLAUDE_CONFIG_DIR: "/profiles/home" };
    const { dependencies, closed } = harness(env, () => ({
      available: false,
      supportedModels: [],
    }));
    const result = await switchClaudeAccount("/profiles/work", dependencies);
    assert.equal(result.ok, false);
    assert.equal(env.CLAUDE_CONFIG_DIR, "/profiles/home");
    assert.deepEqual(closed, []);
  });

  it("restores the default profile when the probe fails", async () => {
    const env: NodeJS.ProcessEnv = { HOME: "/home/u" };
    const { dependencies } = harness(env, () => new Error("probe timed out"));
    const result = await switchClaudeAccount("/profiles/work", dependencies);
    assert.deepEqual(result, { ok: false, error: "probe timed out" });
    assert.equal("CLAUDE_CONFIG_DIR" in env, false);
  });

  it("switches back to ~/.claude with `default`", async () => {
    const env: NodeJS.ProcessEnv = { HOME: "/home/u", CLAUDE_CONFIG_DIR: "/profiles/work" };
    const { dependencies, probedDirs } = harness(env, () => available);
    const result = await switchClaudeAccount("default", dependencies);
    assert.deepEqual(result, { ok: true, configDir: "/home/u/.claude", changed: true });
    assert.deepEqual(probedDirs, [undefined]);
    assert.equal("CLAUDE_CONFIG_DIR" in env, false);
  });

  it("keeps the warm query when the account does not change", async () => {
    const env: NodeJS.ProcessEnv = { HOME: "/home/u", CLAUDE_CONFIG_DIR: "/profiles/work" };
    const { dependencies, closed, probedDirs } = harness(env, () => available);
    const result = await switchClaudeAccount("/profiles/work/", dependencies);
    assert.deepEqual(result, { ok: true, configDir: "/profiles/work", changed: false });
    assert.deepEqual(probedDirs, []);
    assert.deepEqual(closed, []);
  });

  it("refuses while an OAuth token overrides every config directory", async () => {
    const env: NodeJS.ProcessEnv = { HOME: "/home/u", CLAUDE_CODE_OAUTH_TOKEN: "sk-ant-oat01-x" };
    const { dependencies, probedDirs } = harness(env, () => available);
    const result = await switchClaudeAccount("/profiles/work", dependencies);
    assert.equal(result.ok, false);
    assert.deepEqual(probedDirs, []);
    assert.equal(env.CLAUDE_CONFIG_DIR, undefined);
  });

  it("rejects a directory that does not exist", async () => {
    const env: NodeJS.ProcessEnv = { HOME: "/home/u" };
    const { dependencies, probedDirs } = harness(env, () => available);
    const result = await switchClaudeAccount("/missing", dependencies);
    assert.deepEqual(result, { ok: false, error: "Claude config directory not found: /missing" });
    assert.deepEqual(probedDirs, []);
  });
});
