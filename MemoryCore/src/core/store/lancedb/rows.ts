import type {
  L1RecordRow,
  L1SearchResult,
  L0QueryRow,
  L0Record,
  ProfileRecord,
  ProfileSyncRecord,
} from "../types.js";
import { DEFAULT_ISOLATION_ID } from "../types.js";
import type { MemoryRecord } from "../../record/l1-writer.js";
import { tokenizeForFts } from "../tokenize.js";

export type Row = Record<string, unknown>;

/** LanceDB column holding the jieba-tokenized text used by the full-text index. */
export const FTS_COLUMN = "fts_text";

export function num(v: unknown, fallback = 0): number {
  const n = typeof v === "number" ? v : Number(v);
  return Number.isFinite(n) ? n : fallback;
}

export function str(v: unknown, fallback = ""): string {
  return typeof v === "string" ? v : fallback;
}

export function json(v: unknown): string {
  return typeof v === "string" ? v : JSON.stringify(v ?? {});
}

export function buildL1Row(
  record: MemoryRecord,
  embedding: Float32Array | undefined,
  vecReady: boolean,
): Row {
  const timestamps = record.timestamps ?? [];
  const tsStr = timestamps[0] ?? "";
  const tsStart = timestamps.length > 0 ? timestamps.reduce((a, b) => (a < b ? a : b)) : tsStr;
  const tsEnd = timestamps.length > 0 ? timestamps.reduce((a, b) => (a > b ? a : b)) : tsStr;
  const row: Row = {
    record_id: record.id,
    content: record.content,
    [FTS_COLUMN]: tokenizeForFts(record.content),
    type: record.type ?? "",
    priority: num(record.priority, 50),
    scene_name: record.scene_name ?? "",
    session_key: record.sessionKey ?? "",
    session_id: record.sessionId || DEFAULT_ISOLATION_ID,
    team_id: record.teamId || DEFAULT_ISOLATION_ID,
    task_id: record.taskId || "",
    user_id: record.userId || DEFAULT_ISOLATION_ID,
    agent_id: record.agentId || DEFAULT_ISOLATION_ID,
    version: num(record.version, 0),
    timestamp_str: tsStr,
    timestamp_start: tsStart,
    timestamp_end: tsEnd,
    created_time: record.createdAt ?? "",
    updated_time: record.updatedAt ?? "",
    metadata_json: json(record.metadata),
  };
  if (vecReady && embedding && !embedding.every((v) => v === 0)) {
    row.vector = Array.from(embedding);
  }
  return row;
}

export function buildL0Row(
  record: L0Record,
  embedding: Float32Array | undefined,
  vecReady: boolean,
): Row {
  const row: Row = {
    record_id: record.id,
    session_key: record.sessionKey ?? "",
    session_id: record.sessionId || DEFAULT_ISOLATION_ID,
    team_id: record.teamId || DEFAULT_ISOLATION_ID,
    task_id: record.taskId || "",
    user_id: record.userId || DEFAULT_ISOLATION_ID,
    agent_id: record.agentId || DEFAULT_ISOLATION_ID,
    role: record.role ?? "",
    message_text: record.messageText ?? "",
    [FTS_COLUMN]: tokenizeForFts(record.messageText ?? ""),
    recorded_at: record.recordedAt ?? "",
    timestamp: num(record.timestamp, 0),
  };
  if (vecReady && embedding && !embedding.every((v) => v === 0)) {
    row.vector = Array.from(embedding);
  }
  return row;
}

export function toL1RecordRow(r: Row): L1RecordRow {
  return {
    record_id: str(r.record_id), content: str(r.content), type: str(r.type),
    priority: num(r.priority, 50), scene_name: str(r.scene_name),
    session_key: str(r.session_key), session_id: str(r.session_id),
    team_id: str(r.team_id), task_id: str(r.task_id),
    user_id: str(r.user_id), agent_id: str(r.agent_id), version: num(r.version),
    timestamp_str: str(r.timestamp_str), timestamp_start: str(r.timestamp_start),
    timestamp_end: str(r.timestamp_end), created_time: str(r.created_time),
    updated_time: str(r.updated_time), metadata_json: json(r.metadata_json),
  };
}

export function toL1SearchRow(row: Row): Omit<L1SearchResult, "score"> {
  return {
    record_id: str(row.record_id),
    content: str(row.content),
    type: str(row.type),
    priority: num(row.priority),
    scene_name: str(row.scene_name),
    timestamp_str: str(row.timestamp_str),
    timestamp_start: str(row.timestamp_start),
    timestamp_end: str(row.timestamp_end),
    version: num(row.version),
    session_key: str(row.session_key),
    session_id: str(row.session_id),
    team_id: str(row.team_id),
    task_id: str(row.task_id),
    user_id: str(row.user_id),
    agent_id: str(row.agent_id),
    metadata_json: json(row.metadata_json),
  };
}

export function toL0QueryRow(r: Row): L0QueryRow {
  return {
    record_id: str(r.record_id), session_key: str(r.session_key), session_id: str(r.session_id),
    team_id: str(r.team_id), task_id: str(r.task_id), user_id: str(r.user_id),
    agent_id: str(r.agent_id), role: str(r.role), message_text: str(r.message_text),
    recorded_at: str(r.recorded_at), timestamp: num(r.timestamp),
  };
}

export function toProfileRecord(r: Row): ProfileRecord {
  return {
    id: str(r.id), type: (r.type === "l3" ? "l3" : "l2"),
    filename: str(r.filename), content: str(r.content), contentMd5: str(r.content_md5),
    teamId: str(r.team_id) || undefined, agentId: str(r.agent_id) || undefined,
    userId: str(r.user_id) || undefined, sessionId: str(r.session_id) || undefined,
    version: num(r.version), createdAtMs: num(r.created_at_ms), updatedAtMs: num(r.updated_at_ms),
  };
}

export function buildProfileRow(r: ProfileSyncRecord): Row {
  return {
    id: r.id, type: r.type, filename: r.filename, content: r.content,
    content_md5: r.contentMd5, team_id: r.teamId ?? "",
    agent_id: r.agentId ?? "", user_id: r.userId ?? "",
    session_id: r.sessionId ?? "", version: num(r.version),
    created_at_ms: num(r.createdAtMs), updated_at_ms: num(r.updatedAtMs),
  };
}

export function ftsScore(row: Row): number {
  const raw = row._score ?? row.score ?? 1;
  const n = num(raw, 1);
  return n > 0 && n <= 1 ? n : n / (1 + n);
}
