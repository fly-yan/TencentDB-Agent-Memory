import type { IsolationFilter, L0CountFilter, L1CountFilter } from "../types.js";
import { extractQueryTokens } from "../tokenize.js";

/** Escape a literal for a LanceDB SQL `where` string predicate. */
export function lit(value: string): string {
  return `'${String(value).replaceAll("'", "''")}'`;
}

/** Build a LanceDB SQL `where` predicate from an IsolationFilter. */
export function isolationWhere(filter?: IsolationFilter): string {
  if (!filter) return "";
  const parts: string[] = [];
  if (filter.teamId !== undefined) parts.push(`team_id = ${lit(filter.teamId)}`);
  if (filter.userId !== undefined) parts.push(`user_id = ${lit(filter.userId)}`);
  if (filter.agentId !== undefined) parts.push(`agent_id = ${lit(filter.agentId)}`);
  if (filter.sessionId !== undefined) parts.push(`session_id = ${lit(filter.sessionId)}`);
  if (filter.taskId !== undefined) parts.push(`task_id = ${lit(filter.taskId)}`);
  if (filter.sessionKey !== undefined) parts.push(`session_key = ${lit(filter.sessionKey)}`);
  return parts.join(" AND ");
}

/** Build a generic equality predicate from a snake_case filter object. */
export function whereFrom(fields: Record<string, string | number | undefined>): string {
  const parts: string[] = [];
  for (const [k, v] of Object.entries(fields)) {
    if (v === undefined) continue;
    parts.push(typeof v === "number" ? `${k} = ${v}` : `${k} = ${lit(v)}`);
  }
  return parts.join(" AND ");
}

/** L0 filter predicates shared by countL0 and queryL0Paginated (SQLite parity). */
export function l0WhereParts(filter?: L0CountFilter): string[] {
  const parts: string[] = [];
  if (filter?.sessionId) {
    const s = lit(filter.sessionId);
    parts.push(`(session_key = ${s} OR session_id = ${s})`);
  }
  if (filter?.teamId !== undefined) parts.push(`team_id = ${lit(filter.teamId)}`);
  if (filter?.userId !== undefined) parts.push(`user_id = ${lit(filter.userId)}`);
  if (filter?.agentId !== undefined) parts.push(`agent_id = ${lit(filter.agentId)}`);
  if (filter?.taskId !== undefined) parts.push(`task_id = ${lit(filter.taskId)}`);
  if (filter?.timeStartMs !== undefined) parts.push(`timestamp >= ${filter.timeStartMs}`);
  if (filter?.timeEndMs !== undefined) parts.push(`timestamp <= ${filter.timeEndMs}`);
  return parts;
}

/** L1 filter predicates shared by countL1 and queryL1Paginated (SQLite parity). */
export function l1WhereParts(filter?: L1CountFilter): string[] {
  const parts: string[] = [];
  if (filter?.type) parts.push(`type = ${lit(filter.type)}`);
  if (filter?.sessionId) parts.push(`session_id = ${lit(filter.sessionId)}`);
  if (filter?.teamId !== undefined) parts.push(`team_id = ${lit(filter.teamId)}`);
  if (filter?.userId !== undefined) parts.push(`user_id = ${lit(filter.userId)}`);
  if (filter?.agentId !== undefined) parts.push(`agent_id = ${lit(filter.agentId)}`);
  if (filter?.taskId !== undefined) parts.push(`task_id = ${lit(filter.taskId)}`);
  if (filter?.timeStart) parts.push(`updated_time >= ${lit(filter.timeStart)}`);
  if (filter?.timeEnd) parts.push(`updated_time <= ${lit(filter.timeEnd)}`);
  return parts;
}

/** Turn an FTS5 MATCH expression (or raw query text) into a plain token string for LanceDB FTS. */
export function ftsText(ftsQuery: string): string {
  const stripped = ftsQuery
    .replaceAll('"', " ")
    .split(/\s+/)
    .map((t) => t.trim())
    .filter((t) => t && !/^(OR|AND|NOT)$/i.test(t))
    .join(" ");
  if (!stripped) return "";
  const tokens = extractQueryTokens(stripped);
  if (tokens.length > 0) return tokens.join(" ");
  return (stripped.match(/[\p{L}\p{N}_]+/gu) ?? []).join(" ");
}
