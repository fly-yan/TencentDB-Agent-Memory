/**
 * URI & connection option helpers for LanceDB (local directory + S3/MinIO object storage).
 */
import path from "node:path";
import type { LanceDbConfig } from "../../../config.js";
import { readLanceEnvConfig } from "../../../utils/env-config.js";
import type { LanceEnvConfig } from "../../../utils/env-config.js";

export interface ResolvedLanceConnection {
  /** Explicit base URI from YAML or LANCEDB_URI (undefined → use local dataDir). */
  baseUri?: string;
  /** Filtered non-empty storageOptions passed to `lancedb.connect()`. */
  storageOptions?: Record<string, string>;
  /** Multi-node read consistency refresh interval in ms. */
  readConsistencyIntervalMs?: number;
  /** Non-secret summary fields safe for logging, pool fingerprints, and manifest.json. */
  safeEndpoint?: string;
  safeRegion?: string;
}

/** True when `uri` uses an object-store / remote URI scheme (e.g. `s3://`, `gs://`, `cos://`; excludes `file://`). */
export function isRemoteLanceUri(uri: string): boolean {
  const trimmed = uri.trim();
  return /^[a-z][a-z0-9+.-]*:\/\//i.test(trimmed) && !/^file:\/\//i.test(trimmed);
}

/**
 * Append path segments to either a local directory path or a remote URI without
 * corrupting the `scheme://` prefix.
 */
export function joinLanceUri(baseUri: string, ...segments: string[]): string {
  const cleaned = segments
    .map((s) => s.replace(/^\/+|\/+$/g, ""))
    .filter(Boolean);
  if (!isRemoteLanceUri(baseUri)) {
    return cleaned.length > 0 ? path.join(baseUri, ...cleaned) : baseUri;
  }
  const trimmed = baseUri.trim().replace(/\/+$/, "");
  return cleaned.length > 0 ? `${trimmed}/${cleaned.join("/")}` : trimmed;
}

/**
 * Strip any embedded `user:pass@` authority credentials from a URI before
 * logging or writing it to `manifest.json`.
 */
export function sanitizeLanceUri(uri: string): string {
  const trimmed = uri.trim();
  if (!isRemoteLanceUri(trimmed)) return uri;
  return trimmed.replace(/^([a-z][a-z0-9+.-]*:\/\/)[^/?#]+@/i, "$1***@");
}

const STORAGE_OPTION_ALIASES: Record<string, string> = {
  endpoint: "endpoint",
  aws_endpoint: "endpoint",
  awsEndpoint: "endpoint",
  region: "region",
  aws_region: "region",
  awsRegion: "region",
  access_key_id: "access_key_id",
  aws_access_key_id: "access_key_id",
  accessKeyId: "access_key_id",
  awsAccessKeyId: "access_key_id",
  secret_access_key: "secret_access_key",
  aws_secret_access_key: "secret_access_key",
  secretAccessKey: "secret_access_key",
  awsSecretAccessKey: "secret_access_key",
  session_token: "session_token",
  aws_session_token: "session_token",
  sessionToken: "session_token",
  awsSessionToken: "session_token",
  allow_http: "allow_http",
  aws_allow_http: "allow_http",
  allowHttp: "allow_http",
  awsAllowHttp: "allow_http",
  virtual_hosted_style_request: "virtual_hosted_style_request",
  aws_virtual_hosted_style_request: "virtual_hosted_style_request",
  virtualHostedStyleRequest: "virtual_hosted_style_request",
  awsVirtualHostedStyleRequest: "virtual_hosted_style_request",
};

function normalizeStorageOptionKey(key: string): string {
  return STORAGE_OPTION_ALIASES[key] ?? key;
}

function setIfNonEmpty(target: Record<string, string>, key: string, value: string | undefined): void {
  if (typeof value !== "string") return;
  const trimmed = value.trim();
  if (trimmed.length > 0) target[normalizeStorageOptionKey(key)] = trimmed;
}

/**
 * Resolve LanceDB connection settings from `MemoryConfig.lancedb` + `LANCEDB_*` env vars.
 *
 * Precedence: explicit YAML `config.lancedb` overrides `LANCEDB_*` env defaults.
 * Empty strings are intentionally omitted so AWS SDK / IAM Role / IRSA credential
 * chains are never shadowed by blank keys.
 */
export function resolveLanceConnectionConfig(
  cfg?: LanceDbConfig,
  env: LanceEnvConfig = readLanceEnvConfig(),
): ResolvedLanceConnection {
  const baseUri = (cfg?.uri?.trim() || env.uri?.trim() || undefined);

  const merged: Record<string, string> = {};
  setIfNonEmpty(merged, "endpoint", env.endpoint);
  setIfNonEmpty(merged, "region", env.region);
  setIfNonEmpty(merged, "access_key_id", env.accessKeyId);
  setIfNonEmpty(merged, "secret_access_key", env.secretAccessKey);
  setIfNonEmpty(merged, "session_token", env.sessionToken);
  setIfNonEmpty(merged, "allow_http", env.allowHttp);
  setIfNonEmpty(merged, "virtual_hosted_style_request", env.virtualHostedStyle);

  if (cfg?.storageOptions) {
    for (const [k, v] of Object.entries(cfg.storageOptions)) {
      setIfNonEmpty(merged, k, v);
    }
  }

  const storageOptions = Object.keys(merged).length > 0 ? merged : undefined;
  const readConsistencyIntervalMs =
    cfg?.readConsistencyIntervalMs ?? env.readConsistencyIntervalMs;

  const safeEndpoint =
    merged.endpoint ?? merged.aws_endpoint ?? undefined;
  const safeRegion =
    merged.region ?? merged.aws_region ?? undefined;

  return {
    baseUri,
    storageOptions,
    readConsistencyIntervalMs,
    safeEndpoint: safeEndpoint ? sanitizeLanceUri(safeEndpoint) : undefined,
    safeRegion,
  };
}
