import { homedir } from "node:os";
import { isAbsolute, join, resolve } from "node:path";
import { errorMessage } from "doppelclaude/errors";
import type { AccountProbe } from "./account-probe.js";
import { OAUTH_TOKEN_ENV } from "./oauth-token.js";

/** Status key carrying the Claude Code config directory the bridge currently spawns with. */
export const ACCOUNT_STATUS_KEY = "doppelclaude.account.v1";
export const DEFAULT_ACCOUNT_ARGUMENT = "default";

export type AccountSwitchResult =
  | { ok: true; configDir: string; changed: boolean }
  | { ok: false; error: string };

export interface AccountSwitchDependencies {
  /** Must be `process.env`: every Claude Code spawn copies it (sdkChildEnv). */
  env: NodeJS.ProcessEnv;
  probe: AccountProbe;
  closeWarmQuery(label: string): Promise<void>;
  isDirectory(path: string): boolean;
  home?: string;
}

/** The directory Claude Code reads its login from, as `usageProfile` resolves it. */
export function activeConfigDir(env: NodeJS.ProcessEnv, home = homedir()): string {
  return env.CLAUDE_CONFIG_DIR || join(env.HOME || home, ".claude");
}

function targetConfigDir(argument: string, home: string): string | undefined {
  if (argument === DEFAULT_ACCOUNT_ARGUMENT) return undefined;
  const expanded =
    argument === "~" || argument.startsWith("~/") ? home + argument.slice(1) : argument;
  return resolve(expanded);
}

/**
 * Points later Claude Code spawns at another account's config directory.
 *
 * Claude Code reads `CLAUDE_CONFIG_DIR` only at startup, so the warm subprocess is closed and the
 * next turn spawns a fresh one that resumes from the bridge's in-memory session store. That turn
 * pays a cold prompt cache: caches belong to the organization. Thinking blocks from another
 * account are dropped by the API without an error for account-bound models
 * (platform.claude.com, "Preserved thinking: Accounts and cloud platforms"), so the history
 * needs no rewrite.
 */
export async function switchClaudeAccount(
  argument: string,
  dependencies: AccountSwitchDependencies,
): Promise<AccountSwitchResult> {
  const { env } = dependencies;
  const home = env.HOME || dependencies.home || homedir();
  if (!argument)
    return {
      ok: false,
      error: `Usage: /claude-account <config directory> | ${DEFAULT_ACCOUNT_ARGUMENT}`,
    };
  if (env[OAUTH_TOKEN_ENV])
    return {
      ok: false,
      error: `${OAUTH_TOKEN_ENV} is set, and Claude Code prefers it over any config directory. Unset it (or provider.oauthTokenCommand) to switch accounts.`,
    };
  const target = targetConfigDir(argument, home);
  if (target !== undefined && (!isAbsolute(target) || !dependencies.isDirectory(target)))
    return { ok: false, error: `Claude config directory not found: ${target}` };

  const previous = env.CLAUDE_CONFIG_DIR;
  const nextDir = activeConfigDir({ ...env, CLAUDE_CONFIG_DIR: target }, home);
  if (nextDir === activeConfigDir(env, home))
    return { ok: true, configDir: nextDir, changed: false };

  const restore = () => {
    if (previous === undefined) delete env.CLAUDE_CONFIG_DIR;
    else env.CLAUDE_CONFIG_DIR = previous;
  };
  if (target === undefined) delete env.CLAUDE_CONFIG_DIR;
  else env.CLAUDE_CONFIG_DIR = target;
  try {
    const snapshot = await dependencies.probe();
    if (!snapshot.available) {
      restore();
      return {
        ok: false,
        error: `No first-party Claude login in ${nextDir}. Log in there first (for cswap: cswap run <slot>).`,
      };
    }
  } catch (error) {
    restore();
    return { ok: false, error: errorMessage(error) };
  }
  await dependencies.closeWarmQuery("account switch");
  return { ok: true, configDir: nextDir, changed: true };
}
