/**
 * Optional cross-node Redis coordination for shared object-storage LanceDB.
 *
 * Scope: multi-process / multi-replica deployments sharing one remote LanceDB
 * dataset (e.g. s3:// on OSS/MinIO/SeaweedFS). Single-node deployments (local or
 * S3) leave `cluster.enabled` off and use no Redis at all.
 *
 * Design aligned with the existing project:
 * - Reuses the SAME Redis server configured for the project via REDIS_HOST /
 *   REDIS_PORT / REDIS_PASSWORD / REDIS_DB (and REDIS_KEY_PREFIX for namespacing:
 *   keys go under `${REDIS_KEY_PREFIX}:lancedb:...`). Never starts a Redis server.
 * - Does NOT touch `STATE_BACKEND` / RedisStateBackend (private submodule).
 * - Uses the mature `@sesamecare-oss/redlock` library on top of `ioredis`, both
 *   loaded dynamically ONLY when coordination is enabled (optionalDependencies).
 */
import { createHash, randomUUID } from "node:crypto";
import type { LanceClusterConfig } from "../../../config.js";
import { readLanceRedisEnvConfig } from "../../../utils/env-config.js";
import type { StoreLogger } from "../types.js";

const TAG = "[lancedb-cluster]";

export interface LanceClusterCoordinationOptions {
  /** Enable cross-node coordination. Default false. */
  enabled?: boolean;
  /** Optional full Redis URL override (default: project REDIS_* env vars). */
  redisUrl?: string;
  /** Optional individual Redis overrides (default: project REDIS_* env vars). */
  redisHost?: string;
  redisPort?: number;
  redisPassword?: string;
  redisDb?: number;
  /** Key/channel prefix; default `${REDIS_KEY_PREFIX ?? "tdai_memory_v2"}:lancedb`. */
  keyPrefix?: string;
  /** Cross-node lock around syncProfiles / deleteProfiles (also prevents duplicate first-time profile rows). Default true. */
  lockProfiles?: boolean;
  /** Cross-node lock around L1/L0 write operations (default false — Lance OCC + commit retry covers them). */
  lockWrites?: boolean;
  /** Lock duration ms (auto-extended by redlock while routine runs). Default 30_000. */
  lockTtlMs?: number;
  /** Max wait ms to acquire write/profile locks. Default 10_000. */
  lockWaitMs?: number;
  /**
   * Redis outage behavior for write/profile locks: "bypass" (fall back to Lance
   * OCC / CAS) or "fail". Default "bypass". Contention timeout NEVER bypasses.
   * Maintenance lock is ALWAYS fail-closed regardless of this setting.
   */
  failureMode?: "fail" | "bypass";
  /** Pub/Sub change notifications for cross-node handle refresh. Default true. */
  pubsub?: boolean;
  /** Debounce ms before applying remote change notifications. Default 100. */
  refreshDebounceMs?: number;
  /** Minimum interval ms between published change notices (trailing throttle). Default 100. */
  publishThrottleMs?: number;
}

/** Pure mapping from `memory.lancedb.cluster` YAML config to runtime options. */
export function resolveLanceClusterOptions(cfg?: LanceClusterConfig): LanceClusterCoordinationOptions | undefined {
  if (!cfg) return undefined;
  const out: LanceClusterCoordinationOptions = {};
  if (cfg.enabled !== undefined) out.enabled = cfg.enabled;
  if (cfg.redisUrl !== undefined) out.redisUrl = cfg.redisUrl;
  if (cfg.redisHost !== undefined) out.redisHost = cfg.redisHost;
  if (cfg.redisPort !== undefined) out.redisPort = cfg.redisPort;
  if (cfg.redisPassword !== undefined) out.redisPassword = cfg.redisPassword;
  if (cfg.redisDb !== undefined) out.redisDb = cfg.redisDb;
  if (cfg.keyPrefix !== undefined) out.keyPrefix = cfg.keyPrefix;
  if (cfg.lockProfiles !== undefined) out.lockProfiles = cfg.lockProfiles;
  if (cfg.lockWrites !== undefined) out.lockWrites = cfg.lockWrites;
  if (cfg.lockTtlMs !== undefined) out.lockTtlMs = cfg.lockTtlMs;
  if (cfg.lockWaitMs !== undefined) out.lockWaitMs = cfg.lockWaitMs;
  if (cfg.failureMode !== undefined) out.failureMode = cfg.failureMode;
  if (cfg.pubsub !== undefined) out.pubsub = cfg.pubsub;
  if (cfg.refreshDebounceMs !== undefined) out.refreshDebounceMs = cfg.refreshDebounceMs;
  if (cfg.publishThrottleMs !== undefined) out.publishThrottleMs = cfg.publishThrottleMs;
  return out;
}

/** Minimal ioredis surface used here (keeps unit tests free of external Redis servers). */
export interface RedisLikeClient {
  set(...args: Array<string | number>): Promise<unknown>;
  eval(script: string, numKeys: number, ...args: Array<string | number>): Promise<unknown>;
  publish(channel: string, message: string): Promise<number>;
  duplicate(opts?: { enableOfflineQueue?: boolean }): RedisLikeClient;
  on(event: string, listener: (...args: Array<unknown>) => void): unknown;
  removeListener?(event: string, listener: (...args: Array<unknown>) => void): unknown;
  subscribe(channel: string): Promise<unknown>;
  unsubscribe(channel?: string): Promise<unknown>;
  quit?(): Promise<unknown>;
  disconnect?(): void;
  options?: { db?: number };
}

/** Structural Redlock surface used (real class from @sesamecare-oss/redlock). */
export interface RedlockLike {
  using<T>(
    resources: string[],
    duration: number,
    settingsOrRoutine:
      | Record<string, unknown>
      | ((signal: AbortSignal & { error?: Error }) => Promise<T>),
    optionalRoutine?: (signal: AbortSignal & { error?: Error }) => Promise<T>,
  ): Promise<T>;
}

export type LanceLockFailureReason = "contention" | "redis-error";

export type LanceExclusiveResult<T> =
  | { ran: true; value: T }
  | { ran: false; reason: LanceLockFailureReason };

export interface LanceRedisCoordinatorOptions {
  uri: string;
  options: LanceClusterCoordinationOptions;
  logger?: StoreLogger;
  /** Inject shared ioredis-compatible client (tests / StorePool); not quit() by coordinator. */
  client?: RedisLikeClient;
  /** Inject shared Pub/Sub multiplexer (StorePool); avoids 1 subscriber connection per tenant. */
  sharedSubscriber?: SharedLanceRedisSubscriber;
  /** Inject custom Redlock instance (tests). */
  redlock?: RedlockLike;
}

interface ParsedExecutionError {
  attempts?: Array<Promise<{ votesAgainst: Map<unknown, unknown> }>>;
}

/** Normalize a dataset URI before hashing so all nodes derive the exact same Redis keys/channels. */
export function normalizeClusterDatasetUri(uri: string): string {
  return uri
    .trim()
    .replace(/^([a-z][a-z0-9+.-]*):\/\/(?:[^/?#]+@)?/i, (_m, scheme: string) => `${scheme.toLowerCase()}://`)
    .replace(/\/+$/, "");
}

function parseRedisUrlDb(redisUrl: string | undefined): number | undefined {
  if (!redisUrl) return undefined;
  try {
    const parsed = new URL(redisUrl);
    const match = /^\/(\d+)(?:\/|$)/.exec(parsed.pathname);
    if (!match) return undefined;
    const db = Number.parseInt(match[1]!, 10);
    return Number.isInteger(db) && db >= 0 && db <= 15 ? db : undefined;
  } catch {
    return undefined;
  }
}

function resolveEffectiveRedisDb(
  options: LanceClusterCoordinationOptions,
  client?: RedisLikeClient,
): number {
  if (
    typeof options.redisDb === "number" &&
    Number.isInteger(options.redisDb) &&
    options.redisDb >= 0 &&
    options.redisDb <= 15
  ) {
    return options.redisDb;
  }
  const urlDb = parseRedisUrlDb(options.redisUrl);
  if (urlDb !== undefined) return urlDb;
  const clientDb = client?.options?.db;
  if (typeof clientDb === "number" && Number.isInteger(clientDb) && clientDb >= 0 && clientDb <= 15) {
    return clientDb;
  }
  return readLanceRedisEnvConfig().db;
}

/** Create an ioredis command client from cluster options + REDIS_* env defaults (fail-fast offline queue). */
export async function createLanceRedisClient(
  options: LanceClusterCoordinationOptions,
): Promise<RedisLikeClient> {
  const ioredisMod = await import("ioredis");
  const RedisCtor = (ioredisMod.default ?? ioredisMod) as unknown as new (...args: unknown[]) => RedisLikeClient;
  const env = readLanceRedisEnvConfig();
  const common = { maxRetriesPerRequest: 2, enableOfflineQueue: false };
  if (options.redisUrl) {
    return new RedisCtor(options.redisUrl, common);
  }
  const password = options.redisPassword ?? (env.password || undefined);
  return new RedisCtor({
    ...common,
    host: options.redisHost ?? env.host,
    port: options.redisPort ?? env.port,
    ...(password ? { password } : {}),
    db: options.redisDb ?? env.db,
  });
}

/**
 * Shared Pub/Sub multiplexer over ONE `duplicate({ enableOfflineQueue: true })`
 * connection so a multi-tenant `StorePool` uses 1 subscriber connection total
 * instead of 1 per cached tenant store.
 */
export class SharedLanceRedisSubscriber {
  private subClient?: RedisLikeClient;
  private readonly channels = new Map<string, Set<(raw: string) => void>>();
  private closed = false;

  constructor(
    private readonly baseClient: RedisLikeClient,
    private readonly logger?: StoreLogger,
  ) {}

  private onClientError = (err: unknown): void => {
    this.logger?.warn?.(`${TAG} Shared Redis subscriber error: ${err instanceof Error ? err.message : String(err)}`);
  };

  private onMessage = (...args: Array<unknown>): void => {
    const channel = String(args[0] ?? "");
    const raw = String(args[1] ?? "");
    const listeners = this.channels.get(channel);
    if (!listeners) return;
    for (const cb of [...listeners]) {
      try { cb(raw); } catch { /* ignore listener error */ }
    }
  };

  private ensureClient(): RedisLikeClient {
    if (!this.subClient) {
      const sub = this.baseClient.duplicate({ enableOfflineQueue: true });
      sub.on("error", this.onClientError);
      sub.on("message", this.onMessage);
      this.subClient = sub;
    }
    return this.subClient;
  }

  async addListener(channel: string, listener: (raw: string) => void): Promise<() => Promise<void>> {
    if (this.closed) {
      return async () => undefined;
    }
    let set = this.channels.get(channel);
    const isFirst = !set;
    if (!set) {
      set = new Set();
      this.channels.set(channel, set);
    }
    set.add(listener);
    if (isFirst) {
      try {
        await this.ensureClient().subscribe(channel);
      } catch (err) {
        set.delete(listener);
        if (set.size === 0) this.channels.delete(channel);
        throw err;
      }
    }
    let removed = false;
    return async () => {
      if (removed) return;
      removed = true;
      const current = this.channels.get(channel);
      if (!current) return;
      current.delete(listener);
      if (current.size === 0) {
        this.channels.delete(channel);
        if (this.subClient && !this.closed) {
          try { await this.subClient.unsubscribe(channel); } catch { /* ignore */ }
        }
      }
    };
  }

  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    const channelsToLeave = [...this.channels.keys()];
    this.channels.clear();
    const sub = this.subClient;
    this.subClient = undefined;
    if (!sub) return;
    for (const ch of channelsToLeave) {
      try { await sub.unsubscribe(ch); } catch { /* ignore */ }
    }
    try {
      if (typeof sub.quit === "function") await sub.quit();
      else sub.disconnect?.();
    } catch {
      sub.disconnect?.();
    }
  }
}

/**
 * Coordinator wrapping redlock + ioredis Pub/Sub for one dataset URI.
 */
export class LanceRedisCoordinator {
  readonly selfId = randomUUID();
  readonly datasetHash: string;
  private readonly uri: string;
  private readonly options: LanceClusterCoordinationOptions;
  private readonly logger?: StoreLogger;
  private readonly injectedClient?: RedisLikeClient;
  private readonly sharedSubscriber?: SharedLanceRedisSubscriber;
  private readonly injectedRedlock?: RedlockLike;

  private client?: RedisLikeClient;
  private ownsClient = false;
  private subClient?: RedisLikeClient;
  private sharedUnsubscribe?: () => Promise<void>;
  private subStarting = false;
  private redlock?: RedlockLike;
  private redlockClasses?: { ExecutionError: new (...args: never[]) => Error; ResourceLockedError: new (...args: never[]) => Error };

  private publishTimer?: ReturnType<typeof setTimeout>;
  private lastPublishedAt = 0;
  private pendingPublishGen = 0;
  private closed = false;

  constructor(opts: LanceRedisCoordinatorOptions) {
    this.uri = opts.uri;
    this.options = opts.options;
    this.logger = opts.logger;
    this.injectedClient = opts.client;
    this.sharedSubscriber = opts.sharedSubscriber;
    this.injectedRedlock = opts.redlock;
    const normalized = normalizeClusterDatasetUri(this.uri);
    this.datasetHash = createHash("sha256").update(normalized).digest("hex").slice(0, 16);
  }

  private basePrefix(): string {
    const envPrefix = readLanceRedisEnvConfig().keyPrefix;
    const prefix = this.options.keyPrefix ?? `${envPrefix}:lancedb`;
    return `${prefix.replace(/:+$/, "")}:${this.datasetHash}`;
  }

  private changesChannel(): string {
    return `${this.basePrefix()}:changes`;
  }

  private onClientError = (err: unknown): void => {
    // ioredis emits 'error' on EventEmitter; an unhandled 'error' event would crash Node.
    this.logger?.warn?.(`${TAG} Redis client error: ${err instanceof Error ? err.message : String(err)}`);
  };

  private onClientReady = (): void => {
    if (this.closed || this.options.pubsub === false) return;
    if (!this.subClient && !this.sharedUnsubscribe && !this.subStarting) {
      void this.ensureSubscribed();
    }
  };

  async init(): Promise<void> {
    const classes = await import("@sesamecare-oss/redlock");
    this.redlockClasses = {
      ExecutionError: classes.ExecutionError as unknown as new (...args: never[]) => Error,
      ResourceLockedError: classes.ResourceLockedError as unknown as new (...args: never[]) => Error,
    };

    if (this.injectedClient) {
      this.client = this.injectedClient;
    } else {
      this.client = await createLanceRedisClient(this.options);
      this.ownsClient = true;
    }
    this.client.on("error", this.onClientError);
    if (this.options.pubsub !== false) {
      this.client.on("ready", this.onClientReady);
    }

    if (this.injectedRedlock) {
      this.redlock = this.injectedRedlock;
    } else {
      const { Redlock } = classes;
      const db = resolveEffectiveRedisDb(this.options, this.client);
      this.redlock = new Redlock([this.client as never], {
        retryCount: 0,
        driftFactor: 0.01,
        db,
      }) as unknown as RedlockLike;
    }

    // Wait for the command client to become ready (no-op for already-ready or
    // test double clients without a string `status`) so the very first lock
    // call does not race TCP setup and get misclassified as redis-error.
    await this.waitForReady(3000);

    if (this.options.pubsub !== false) {
      await this.ensureSubscribed();
    }
  }

  private async ensureSubscribed(): Promise<void> {
    if (this.closed || !this.client || this.subClient || this.sharedUnsubscribe || this.subStarting) {
      return;
    }
    this.subStarting = true;
    try {
      await this.startSubscriptionsInternal();
    } catch (err) {
      // Pub/Sub degradation must not disable lock coordination; onClientReady retries on reconnect.
      this.logger?.warn?.(
        `${TAG} Pub/Sub subscription unavailable; change notices degraded to readConsistencyInterval polling: ${err instanceof Error ? err.message : String(err)}`,
      );
      try { this.subClient?.disconnect?.(); } catch { /* ignore */ }
      this.subClient = undefined;
    } finally {
      this.subStarting = false;
    }
  }

  private async waitForReady(timeoutMs: number): Promise<void> {
    const c = this.client as unknown as {
      status?: string;
      once?: (event: string, cb: (...args: unknown[]) => void) => void;
      removeListener?: (event: string, cb: (...args: unknown[]) => void) => void;
    };
    if (!c || typeof c.status !== "string" || c.status === "ready") return;
    if (typeof c.once !== "function") return;
    await new Promise<void>((resolve, reject) => {
      let timer: ReturnType<typeof setTimeout> | undefined;
      const onReady = () => { cleanup(); resolve(); };
      const onError = (err: unknown) => { cleanup(); reject(err instanceof Error ? err : new Error(String(err))); };
      const onEnd = () => { cleanup(); reject(new Error("Redis connection closed before ready")); };
      function cleanup(): void {
        if (timer) clearTimeout(timer);
        c.removeListener?.("ready", onReady);
        c.removeListener?.("error", onError);
        c.removeListener?.("end", onEnd);
      }
      timer = setTimeout(() => {
        cleanup();
        reject(new Error(`Redis connection not ready within ${timeoutMs}ms (status=${c.status ?? "unknown"})`));
      }, timeoutMs);
      timer.unref?.();
      c.once?.("ready", onReady);
      c.once?.("error", onError);
      c.once?.("end", onEnd);
    });
  }

  /**
   * Run `fn` under a cross-node distributed lock with automatic extension.
   * - Never throws on lock acquisition failure: returns `{ ran: false, reason }`
   *   distinguishing pure contention from Redis errors.
   * - Business exceptions from `fn` are always rethrown as-is.
   * - Lock release errors after `fn` already succeeded log a warning and return
   *   `{ ran: true, value }` instead of misreporting a committed write as failed.
   */
  async runExclusive<T>(
    scope: string,
    opts: { ttlMs?: number; waitMs?: number },
    fn: (signal: AbortSignal) => Promise<T>,
  ): Promise<LanceExclusiveResult<T>> {
    if (this.closed || !this.redlock) {
      return { ran: false, reason: "redis-error" };
    }
    const ttlMs = Math.max(1_000, Math.floor(opts.ttlMs ?? this.options.lockTtlMs ?? 30_000));
    const waitMs = Math.max(0, Math.floor(opts.waitMs ?? this.options.lockWaitMs ?? 10_000));
    const retryDelay = 100;
    // Redlock sleeps retryDelay ± retryJitter (mean = retryDelay), so divide by retryDelay.
    const retryCount = waitMs === 0 ? 0 : Math.max(1, Math.ceil(waitMs / retryDelay));
    const resource = `${this.basePrefix()}:${scope}`;

    let fnCompleted = false;
    let fnThrew = false;
    let fnValue!: T;
    try {
      await this.redlock.using(
        [resource],
        ttlMs,
        {
          retryCount,
          retryDelay,
          retryJitter: 50,
          automaticExtensionThreshold: Math.max(200, Math.floor(ttlMs * 0.3)),
        },
        async (signal) => {
          try {
            fnValue = await fn(signal);
            fnCompleted = true;
            return fnValue;
          } catch (bizErr) {
            fnThrew = true;
            throw bizErr;
          }
        },
      );
      return { ran: true, value: fnValue };
    } catch (err) {
      if (fnThrew) throw err; // business failure — never swallow or convert
      if (fnCompleted) {
        // Operation already committed; release() failed (e.g. Redis blip or TTL expired).
        this.logger?.warn?.(
          `${TAG} lock release failed for ${scope} after operation succeeded: ${err instanceof Error ? err.message : String(err)}`,
        );
        return { ran: true, value: fnValue };
      }
      const reason = await this.classifyAcquireFailure(err);
      this.logger?.warn?.(
        `${TAG} lock not acquired for ${scope} (reason=${reason}, waitMs=${waitMs})`,
      );
      return { ran: false, reason };
    }
  }

  private async classifyAcquireFailure(err: unknown): Promise<LanceLockFailureReason> {
    // Inspect redlock ExecutionError.attempts to tell lock contention apart from Redis outage.
    const attempts = (err as ParsedExecutionError | undefined)?.attempts;
    if (Array.isArray(attempts) && attempts.length > 0) {
      try {
        const stats = await Promise.all(attempts);
        let sawLockVote = false;
        for (const s of stats) {
          if (!s.votesAgainst || s.votesAgainst.size === 0) continue;
          for (const voteErr of s.votesAgainst.values()) {
            const isLockBusy = this.redlockClasses
              ? voteErr instanceof this.redlockClasses.ResourceLockedError
              : (voteErr as Error)?.name === "ResourceLockedError";
            if (!isLockBusy) return "redis-error";
            sawLockVote = true;
          }
        }
        if (sawLockVote) return "contention";
      } catch { /* fall through */ }
    }
    return "redis-error";
  }

  /**
   * Publish a change notice for this dataset (throttled with trailing edge).
   * Always sends the latest `writeGen` on the trailing edge. Never blocks the
   * write hot path; errors are logged and swallowed.
   */
  publishChange(writeGen: number): void {
    if (this.closed || this.options.pubsub === false || !this.client) return;
    const now = Date.now();
    const throttleMs = Math.max(10, this.options.publishThrottleMs ?? 100);
    this.pendingPublishGen = writeGen;
    if (this.publishTimer) return; // trailing publish will send the updated pendingPublishGen
    const elapsed = now - this.lastPublishedAt;
    if (elapsed >= throttleMs) {
      this.lastPublishedAt = now;
      void this.client.publish(this.changesChannel(), this.buildPayload(writeGen)).catch(this.onPublishError);
    } else {
      this.publishTimer = setTimeout(() => {
        this.publishTimer = undefined;
        if (this.closed || !this.client) return;
        this.lastPublishedAt = Date.now();
        void this.client
          .publish(this.changesChannel(), this.buildPayload(this.pendingPublishGen))
          .catch(this.onPublishError);
      }, throttleMs - elapsed);
      this.publishTimer.unref?.();
    }
  }

  private buildPayload(writeGen: number): string {
    return JSON.stringify({ origin: this.selfId, datasetHash: this.datasetHash, writeGen, at: Date.now() });
  }

  private onPublishError = (err: unknown): void => {
    this.logger?.warn?.(`${TAG} failed to publish change notice: ${err instanceof Error ? err.message : String(err)}`);
  };

  private changeHandler?: (writeGen: number) => void;

  /** Register callback for change notices published by OTHER processes on this dataset. */
  onChangeNotice(cb: (writeGen: number) => void): void {
    this.changeHandler = cb;
  }

  private handleRawNotice = (raw: string): void => {
    try {
      const msg = JSON.parse(raw) as { origin?: string; datasetHash?: string; writeGen?: number };
      if (msg.datasetHash !== this.datasetHash || msg.origin === this.selfId) return;
      this.changeHandler?.(typeof msg.writeGen === "number" ? msg.writeGen : 0);
    } catch { /* ignore malformed message */ }
  };

  private async startSubscriptionsInternal(): Promise<void> {
    if (!this.client) return;
    if (this.sharedSubscriber) {
      const unsub = await this.sharedSubscriber.addListener(this.changesChannel(), this.handleRawNotice);
      if (this.closed) {
        await unsub();
        return;
      }
      this.sharedUnsubscribe = unsub;
      return;
    }
    // Dedicated duplicate() connection: never run SUBSCRIBE on command/lock client.
    // Subscriber queues commands until its own connection is ready (unlike the
    // fail-fast lock client which disables the offline queue).
    const sub = this.client.duplicate({ enableOfflineQueue: true });
    sub.on("error", this.onClientError);
    sub.on("message", (...args: Array<unknown>) => {
      const channel = String(args[0] ?? "");
      const raw = String(args[1] ?? "");
      if (channel !== this.changesChannel()) return;
      this.handleRawNotice(raw);
    });
    this.subClient = sub;
    await sub.subscribe(this.changesChannel());
    if (this.closed) {
      this.subClient = undefined;
      try { await sub.unsubscribe(this.changesChannel()); } catch { /* ignore */ }
      try {
        if (typeof sub.quit === "function") await sub.quit();
        else sub.disconnect?.();
      } catch { sub.disconnect?.(); }
    }
  }

  /** Close subscriptions/timers and owned connections. Safe to call multiple times. */
  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    this.changeHandler = undefined;
    if (this.publishTimer) {
      clearTimeout(this.publishTimer);
      this.publishTimer = undefined;
    }
    const unsub = this.sharedUnsubscribe;
    this.sharedUnsubscribe = undefined;
    if (unsub) {
      try { await unsub(); } catch { /* ignore */ }
    }
    const sub = this.subClient;
    this.subClient = undefined;
    if (sub) {
      try { await sub.unsubscribe(this.changesChannel()); } catch { /* ignore */ }
      try {
        if (typeof sub.quit === "function") await sub.quit();
        else sub.disconnect?.();
      } catch { sub.disconnect?.(); }
    }
    const client = this.client;
    this.client = undefined;
    if (client) {
      client.removeListener?.("error", this.onClientError);
      client.removeListener?.("ready", this.onClientReady);
      if (this.ownsClient) {
        try {
          if (typeof client.quit === "function") await client.quit();
          else client.disconnect?.();
        } catch { client.disconnect?.(); }
      }
    }
    this.redlock = undefined;
  }
}
