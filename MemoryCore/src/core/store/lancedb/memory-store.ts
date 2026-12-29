/**
 * LanceDB memory store — embedded, file-backed vector + full-text store.
 *
 * Design notes:
 * - LanceDB tables are opened lazily and created on first init from an explicit
 *   Arrow schema (including the fixed-size vector column when embeddings are
 *   enabled), so no seed row is needed and concurrent cold starts are safe.
 * - Isolation is enforced twice: a SQL `where` predicate is pushed down to
 *   LanceDB, and results are re-checked with `rowMatchesIsolation()` after
 *   retrieval (over-fetch compensates for post-filtering).
 * - Embeddings are computed client-side (like SQLite); when the embedding
 *   provider is "none" (`dimensions === 0`) the store runs in keyword-only
 *   mode and no vector column is created.
 * - FTS uses an inverted (fts) index on a jieba-tokenized text column.
 */
import fs from "node:fs";
import type { Connection, ConnectionOptions, Table } from "@lancedb/lancedb";

type LanceModule = typeof import("@lancedb/lancedb");
type ArrowModule = typeof import("apache-arrow");
import type {
  IMemoryStore,
  MaybePromise,
  StoreInitResult,
  StoreCapabilities,
  StoreLogger,
  EmbeddingProviderInfo,
  IsolationFilter,
  L1QueryFilter,
  L1CountFilter,
  L1RecordRow,
  L1SearchResult,
  L1FtsResult,
  L0Record,
  L0CountFilter,
  L0QueryRow,
  L0SessionGroup,
  L0SearchResult,
  L0FtsResult,
  L0PaginatedFilter,
  L0PaginatedResult,
  L1PaginatedFilter,
  L1PaginatedResult,
  ProfileRecord,
  ProfileSyncRecord,
  ProfileFilter,
  MemoryContentClearFilter,
  MemoryContentClearResult,
} from "../types.js";
import {
  rowMatchesIsolation,
} from "../types.js";
import type { MemoryRecord } from "../../record/l1-writer.js";
import {
  buildL0Row,
  buildL1Row,
  buildProfileRow,
  FTS_COLUMN,
  ftsScore,
  num,
  str,
  toL0QueryRow,
  toL1RecordRow,
  toL1SearchRow,
  toProfileRecord,
  type Row,
} from "./rows.js";
import { ftsText, isolationWhere, l0WhereParts, l1WhereParts, lit, whereFrom } from "./sql.js";
import { EMBEDDING_META_TABLE, LanceEmbeddingMetaStore } from "./embedding-meta.js";
import { reindexTables } from "./reindex.js";
import {
  type LanceAutoOptimizeOptions,
  type LanceOptimizeOptions,
  type LanceOptimizeResult,
  type LanceOptimizeTable,
  LanceAutoMaintenance,
  optimizeLanceTables,
} from "./maintenance.js";
import { isRemoteLanceUri } from "./uri.js";

const TAG = "[lancedb-store]";
const L1_TABLE = "l1_records";
const L0_TABLE = "l0_conversations";
const PROFILE_TABLE = "profiles";
const ZERO_VEC_BUFFER = 8;
const COMMIT_CONFLICT_RE = /commit conflict|retryable commit|concurrent.*commit|version.*already exists/i;
const NON_RETRYABLE_STORAGE_ERROR_RE =
  /access\s*denied|forbidden|\b403\b|unauthorized|\b401\b|invalidaccesskeyid|signaturedoesnotmatch|nosuchbucket|invalidbucketname|expiredtoken|invalidtoken|permission\s*denied|\bEACCES\b|\bEROFS\b/i;
const DEFAULT_COMMIT_MAX_RETRIES = 4;
const DEFAULT_COMMIT_BASE_DELAY_MS = 50;
const TABLE_OPEN_CREATE_MAX_ATTEMPTS = 8;
const FTS_INDEX_MAX_RETRIES = 8;
/** Default read consistency refresh interval (ms) for remote object-storage URIs. */
export const DEFAULT_REMOTE_READ_CONSISTENCY_INTERVAL_MS = 5_000;

export type { LanceAutoOptimizeOptions, LanceOptimizeOptions, LanceOptimizeResult } from "./maintenance.js";
import type {
  LanceClusterCoordinationOptions,
  LanceRedisCoordinator,
  RedisLikeClient,
  SharedLanceRedisSubscriber,
} from "./redis-coordination.js";

export function isRetryableCommitConflict(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return COMMIT_CONFLICT_RE.test(msg);
}

function isNonRetryableStorageError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return NON_RETRYABLE_STORAGE_ERROR_RE.test(msg);
}

export interface LanceMemoryStoreOptions {
  /** Local directory or remote object-store URI (e.g. `s3://bucket/prefix`). */
  uri: string;
  /** Embedding dimensions; 0 → keyword-only mode (no vector column). */
  dimensions: number;
  /** Optional storage options forwarded to `lancedb.connect()` (AWS S3 / MinIO). */
  storageOptions?: Record<string, string>;
  /** Optional multi-node read consistency refresh interval in milliseconds. */
  readConsistencyIntervalMs?: number;
  /** Single-process automatic background maintenance (local or S3 storage). Enabled by default. */
  autoOptimize?: LanceAutoOptimizeOptions;
  /**
   * Optional cross-node Redis coordination for cluster deployments sharing a remote
   * `s3://` dataset (uses existing project REDIS_* config by default). Requires a
   * remote URI; local directories throw. Default disabled.
   */
  cluster?: LanceClusterCoordinationOptions;
  /** @internal Inject a shared ioredis-compatible client for tests/embedding hosts. */
  clusterClient?: RedisLikeClient;
  /** @internal Inject a shared Pub/Sub multiplexer (StorePool) to reuse 1 subscriber across tenants. */
  clusterSubscriber?: SharedLanceRedisSubscriber;
  logger?: StoreLogger;
}

export class LanceMemoryStore implements IMemoryStore {
  readonly supportsDeferredEmbedding = true;

  private readonly uri: string;
  private readonly isRemote: boolean;
  private readonly dimensions: number;
  private readonly storageOptions?: Record<string, string>;
  private readonly readConsistencyIntervalMs?: number;
  private readonly logger?: StoreLogger;
  private conn?: Connection;
  private l1?: Table;
  private l0?: Table;
  private profiles?: Table;
  private metaTable?: Table;
  private initPromise?: Promise<StoreInitResult>;
  private degraded = false;
  private ftsAvailable = false;
  private vecReady = false;
  private embeddingInfo?: EmbeddingProviderInfo;
  private lanceMod?: LanceModule;
  private arrowMod?: ArrowModule;
  private profileWriteQueue: Promise<void> = Promise.resolve();
  private l0WriteQueue: Promise<void> = Promise.resolve();
  private readonly embeddingMeta: LanceEmbeddingMetaStore;
  /** Counts completed L1/L0 writes; a reindex pass is stale when it changes. */
  private writeGeneration = 0;
  private readonly autoOptimizeOptions?: LanceAutoOptimizeOptions;
  private autoMaintenance?: LanceAutoMaintenance;
  private reindexInFlight = false;
  /** Single-process gate serializing optimize() (manual & auto) and reindexAll(). */
  private maintenanceQueue: Promise<void> = Promise.resolve();
  private closing = false;
  /** A close() arrived while the previous close drain was still pending. */
  private closeRequested = false;
  private closePromise?: Promise<void>;
  /** Incremented by close(); async init work from an older generation must not publish state. */
  private lifecycleGeneration = 0;
  private readonly clusterOptions?: LanceClusterCoordinationOptions;
  private readonly clusterClient?: RedisLikeClient;
  private readonly clusterSubscriber?: SharedLanceRedisSubscriber;
  private clusterCoord?: LanceRedisCoordinator;
  private clusterChangeSeq = 0;
  private refreshTimer?: ReturnType<typeof setTimeout>;
  private refreshInFlight = false;
  private refreshPending = false;

  constructor(opts: LanceMemoryStoreOptions) {
    this.uri = opts.uri;
    this.isRemote = isRemoteLanceUri(opts.uri);
    this.dimensions = Math.max(0, Math.floor(opts.dimensions ?? 0));
    this.storageOptions = opts.storageOptions && Object.keys(opts.storageOptions).length > 0
      ? { ...opts.storageOptions }
      : undefined;
    this.readConsistencyIntervalMs = opts.readConsistencyIntervalMs;
    this.logger = opts.logger;
    this.embeddingMeta = new LanceEmbeddingMetaStore({
      uri: this.uri,
      isRemote: this.isRemote,
      logger: this.logger,
      getTable: () => this.metaTable,
      refreshTable: () => this._refreshTable(this.metaTable, true, true),
      retry: (label, fn) => this._withCommitRetry(label, fn),
    });
    this.vecReady = this.dimensions > 0;
    this.autoOptimizeOptions = opts.autoOptimize;
    this.clusterOptions = opts.cluster;
    this.clusterClient = opts.clusterClient;
    this.clusterSubscriber = opts.clusterSubscriber;
    if (this.clusterOptions?.enabled && !this.isRemote) {
      throw new Error(
        `${TAG} cluster coordination requires a remote shared URI (e.g. s3://bucket/prefix); local directories are single-node only`,
      );
    }
  }

  // ── Lifecycle ────────────────────────────────────────────

  private async _loadDeps(): Promise<{ lance: LanceModule; arrow: ArrowModule }> {
    if (!this.lanceMod) {
      try {
        this.lanceMod = await import("@lancedb/lancedb");
      } catch (err) {
        throw new Error(
          `${TAG} @lancedb/lancedb is required for the "lancedb" backend (optionalDependency). ` +
          `Install @lancedb/lancedb and apache-arrow to enable it: ` +
          `${err instanceof Error ? err.message : String(err)}`,
        );
      }
    }
    if (!this.arrowMod) {
      try {
        this.arrowMod = await import("apache-arrow");
      } catch (err) {
        throw new Error(
          `${TAG} apache-arrow is required for the "lancedb" backend (optionalDependency). ` +
          `Install @lancedb/lancedb and apache-arrow to enable it: ` +
          `${err instanceof Error ? err.message : String(err)}`,
        );
      }
    }
    return { lance: this.lanceMod, arrow: this.arrowMod };
  }

  private _withProfileLock<T>(fn: () => Promise<T>): Promise<T> {
    const next = this.profileWriteQueue.then(fn, fn);
    this.profileWriteQueue = next.then(() => undefined, () => undefined);
    return next;
  }

  private _withL0Lock<T>(fn: () => Promise<T>): Promise<T> {
    const next = this.l0WriteQueue.then(fn, fn);
    this.l0WriteQueue = next.then(() => undefined, () => undefined);
    return next;
  }

  /**
   * Retry transient LanceDB commit conflicts (common under multi-worker S3 writes)
   * with bounded exponential backoff + jitter. Non-conflict errors fail immediately.
   */
  private async _withCommitRetry<T>(
    label: string,
    fn: () => Promise<T>,
    maxRetries = DEFAULT_COMMIT_MAX_RETRIES,
  ): Promise<T> {
    let attempt = 0;
    while (true) {
      try {
        return await fn();
      } catch (err) {
        if (!isRetryableCommitConflict(err) || attempt >= maxRetries) {
          throw err;
        }
        attempt++;
        const delayMs = DEFAULT_COMMIT_BASE_DELAY_MS * (2 ** (attempt - 1)) + Math.floor(Math.random() * 35);
        this.logger?.warn?.(
          `${TAG} ${label} hit commit conflict (attempt ${attempt}/${maxRetries}), retrying in ${delayMs}ms`,
        );
        await new Promise((resolve) => setTimeout(resolve, delayMs));
      }
    }
  }

  /**
   * Pull the latest committed table version before read-check-write paths on
   * remote object storage so another worker's write isn't missed by a stale handle.
   */
  private async _refreshTable(
    table: Table | undefined,
    force = false,
    throwOnError = false,
  ): Promise<void> {
    if (!table || (!force && !this.isRemote)) return;
    const maybeCheckout = (table as unknown as { checkoutLatest?: () => Promise<void> }).checkoutLatest;
    if (typeof maybeCheckout === "function") {
      try {
        await maybeCheckout.call(table);
      } catch (err) {
        this.logger?.warn?.(
          `${TAG} checkoutLatest failed: ${err instanceof Error ? err.message : String(err)}`,
        );
        if (throwOnError) throw err;
      }
    }
  }

  private _withMaintenanceGate<T>(fn: () => Promise<T>): Promise<T> {
    const next = this.maintenanceQueue.then(fn, fn);
    this.maintenanceQueue = next.then(() => undefined, () => undefined);
    return next;
  }

  private _isLifecycleCurrent(generation: number): boolean {
    return this.lifecycleGeneration === generation && !this.closing;
  }

  private _assertLifecycleCurrent(generation: number): void {
    if (!this._isLifecycleCurrent(generation)) {
      throw new Error(`${TAG} initialization interrupted by close()`);
    }
  }

  init(providerInfo?: EmbeddingProviderInfo): MaybePromise<StoreInitResult> {
    if (!this.initPromise) {
      this.embeddingInfo = providerInfo;
      const generation = this.lifecycleGeneration;
      const attempt = this._init(generation).catch((err) => {
        if (!this._isLifecycleCurrent(generation)) {
          if (this.initPromise === attempt) this.initPromise = undefined;
          return { needsReindex: false, reason: "lancedb init aborted by close" };
        }
        try {
          this.conn?.close();
        } catch { /* already closed */ }
        this.autoMaintenance?.stop();
        this.autoMaintenance = undefined;
        this.reindexInFlight = false;
        this.conn = undefined;
        this.l1 = undefined;
        this.l0 = undefined;
        this.profiles = undefined;
        this.metaTable = undefined;
        this.embeddingMeta.reset();
        void this._cleanupClusterRuntime();
        this.ftsAvailable = false;
        this.degraded = true;
        // Clear initPromise so a transient S3/network/cold-start failure does not
        // permanently trap this instance in a degraded state on future init() retries.
        if (this.initPromise === attempt) {
          this.initPromise = undefined;
        }
        const msg = err instanceof Error ? err.message : String(err);
        this.logger?.warn?.(`${TAG} init failed; store degraded: ${msg}`);
        return { needsReindex: false, reason: `lancedb init failed: ${msg}` };
      });
      this.initPromise = attempt;
    }
    return this.initPromise;
  }

  private async _init(generation: number): Promise<StoreInitResult> {
    if (this.closePromise) await this.closePromise;
    this._assertLifecycleCurrent(generation);
    this.degraded = false;
    const { lance } = await this._loadDeps();
    this._assertLifecycleCurrent(generation);
    if (!this.isRemote) {
      fs.mkdirSync(this.uri, { recursive: true });
    }
    const connectOpts: Partial<ConnectionOptions> = {};
    if (this.storageOptions) {
      connectOpts.storageOptions = this.storageOptions;
    }
    const effectiveConsistencyMs =
      this.readConsistencyIntervalMs !== undefined
        ? this.readConsistencyIntervalMs
        : this.isRemote
          ? DEFAULT_REMOTE_READ_CONSISTENCY_INTERVAL_MS
          : undefined;
    if (effectiveConsistencyMs !== undefined && effectiveConsistencyMs >= 0) {
      connectOpts.readConsistencyInterval = effectiveConsistencyMs / 1000;
    }
    const conn = Object.keys(connectOpts).length > 0
      ? await lance.connect(this.uri, connectOpts)
      : await lance.connect(this.uri);
    if (!this._isLifecycleCurrent(generation)) {
      try { conn.close(); } catch { /* already closed */ }
      this._assertLifecycleCurrent(generation);
    }
    this.conn = conn;

    const l1 = await this._openOrCreateTable(conn, L1_TABLE, () => this._createL1(conn), generation);
    this._assertLifecycleCurrent(generation);
    this.l1 = l1;
    const l0 = await this._openOrCreateTable(conn, L0_TABLE, () => this._createL0(conn), generation);
    this._assertLifecycleCurrent(generation);
    this.l0 = l0;
    const profiles = await this._openOrCreateTable(conn, PROFILE_TABLE, () => this._createProfiles(conn), generation);
    this._assertLifecycleCurrent(generation);
    this.profiles = profiles;
    const metaTable = await this._openOrCreateTable(
      conn,
      EMBEDDING_META_TABLE,
      () => this._createMetaTable(conn),
      generation,
    );
    this._assertLifecycleCurrent(generation);
    this.metaTable = metaTable;

    // Reconcile the on-disk vector column with the configured embedding space
    // before advertising capabilities: a changed embedding requires re-indexing.
    const embedding = await this._reconcileEmbedding(this.embeddingInfo, generation);
    this._assertLifecycleCurrent(generation);

    // Ensure FTS indices exist (idempotent-ish: check existing indices first).
    // Only advertise FTS when *both* tables have a usable index — a failed
    // index must not be overwritten by an unconditional `true` here.
    const l1Fts = await this._ensureFtsIndex(l1, FTS_COLUMN, generation);
    this._assertLifecycleCurrent(generation);
    const l0Fts = await this._ensureFtsIndex(l0, FTS_COLUMN, generation);
    this._assertLifecycleCurrent(generation);
    this.ftsAvailable = l1Fts && l0Fts;

    // Initialize optional cross-node Redis coordination BEFORE auto maintenance
    // starts, so even its very first run goes through the global maintenance lock.
    await this._cleanupClusterRuntime();
    this._assertLifecycleCurrent(generation);
    if (this.clusterOptions?.enabled) {
      const { LanceRedisCoordinator } = await import("./redis-coordination.js");
      this._assertLifecycleCurrent(generation);
      const coord = new LanceRedisCoordinator({
        uri: this.uri,
        options: this.clusterOptions,
        logger: this.logger,
        client: this.clusterClient,
        sharedSubscriber: this.clusterSubscriber,
      });
      coord.onChangeNotice(() => this._scheduleRemoteRefresh());
      try {
        await coord.init();
      } catch (err) {
        if (!this._isLifecycleCurrent(generation)) {
          await coord.close().catch(() => undefined);
          this._assertLifecycleCurrent(generation);
        }
        if (this.clusterOptions?.failureMode === "fail") {
          await coord.close().catch(() => undefined);
          throw err;
        }
        // Keep the coordinator even when Redis is unreachable at startup: locks
        // report redis-error (maintenance stays fail-closed instead of running
        // bare, writes bypass to DB CAS), and ioredis reconnects in the background.
        this.clusterCoord = coord;
        this.logger?.warn?.(
          `${TAG} cluster Redis coordination unavailable at init; maintenance stays fail-closed and write locks fall back to DB CAS until Redis reconnects: ${err instanceof Error ? err.message : String(err)}`,
        );
      }
      if (!this._isLifecycleCurrent(generation)) {
        if (this.clusterCoord === coord) this.clusterCoord = undefined;
        await coord.close().catch(() => undefined);
        this._assertLifecycleCurrent(generation);
      }
      this.clusterCoord = coord;
    }

    // Start automatic maintenance only once init fully succeeded.
    this.autoMaintenance?.stop();
    if (this.autoOptimizeOptions?.enabled !== false) {
      this.autoMaintenance = new LanceAutoMaintenance({
        config: this.autoOptimizeOptions,
        logger: this.logger,
        getWriteGeneration: () => this.writeGeneration,
        canRun: () => !this.closing && Boolean(this.conn) && !this.degraded && !this.hasPendingReindex(),
        isReindexing: () => this.reindexInFlight,
        runOptimize: (opts) => this.optimize(opts),
        getHotTables: () => [
          [L1_TABLE, this.l1],
          [L0_TABLE, this.l0],
        ],
      });
      this.autoMaintenance.start();
    }
    return { needsReindex: embedding.needsReindex, reason: embedding.reason };
  }

  /**
   * Reconcile the vector column and persisted embedding metadata with the
   * current configuration. Mirrors SQLite's `embedding_meta` handling:
   * - dimensions changed (incl. keyword-only ↔ vector): recreate the vector
   *   column with null vectors and ask the caller to re-embed existing rows;
   * - provider/model changed with the same dimensions: wipe the stale vectors
   *   so they can never be matched against a different embedding space;
   * - a legacy dataset without metadata: treat its vectors as unverifiable and
   *   re-embed them once.
   */
  private async _reconcileEmbedding(
    providerInfo?: EmbeddingProviderInfo,
    generation?: number,
  ): Promise<{ needsReindex: boolean; reason?: string }> {
    const lifecycle = generation ?? this.lifecycleGeneration;
    const l1 = this.l1;
    const l0 = this.l0;
    let saved = await this.embeddingMeta.read();
    this._assertLifecycleCurrent(lifecycle);
    let hasData = false;
    if (l1 || l0) {
      const l1Count = l1 ? await l1.countRows() : 0;
      this._assertLifecycleCurrent(lifecycle);
      const l0Count = l0 ? await l0.countRows() : 0;
      this._assertLifecycleCurrent(lifecycle);
      hasData = l1Count + l0Count > 0;
    }
    if (saved === null && hasData) {
      // A peer node on concurrent cold-start may have committed `_memory_meta`
      // and then inserted rows between our initial metadata read and countRows().
      // Re-read metadata once before treating it as missing.
      saved = await this.embeddingMeta.read();
      this._assertLifecycleCurrent(lifecycle);
    }
    if (this.isRemote && saved === null && hasData) {
      throw new Error(
        `${TAG} remote dataset contains rows but no embedding metadata; refusing to infer a legacy embedding space. ` +
        `Restore the _memory_meta embedding row or migrate the dataset explicitly.`,
      );
    }
    const reasons: string[] = [];
    let needsReindex = false;

    const existingDims = await this._actualVectorDims(l1, l0, lifecycle);
    this._assertLifecycleCurrent(lifecycle);
    const schemaMatches = existingDims.every((d) => d === this.dimensions);
    let migrationRequired = false;
    if (!schemaMatches) {
      reasons.push(`vector dimensions: [${existingDims.join(", ")}] → ${this.dimensions}`);
      migrationRequired = true;
      if (this.dimensions > 0 && hasData) needsReindex = true;
    }

    if (providerInfo) {
      const sameSpace = saved !== null &&
        saved.provider === providerInfo.provider &&
        saved.model === providerInfo.model &&
        saved.dimensions === this.dimensions;
      const metaChanged = saved !== null && !sameSpace;
      const legacy = saved === null && hasData;
      if ((metaChanged || legacy) && this.dimensions > 0) {
        // Different embedding space: the old vectors cannot be reused even if
        // the column width happens to match.
        migrationRequired = true;
        needsReindex = true;
        reasons.push(metaChanged
          ? `embedding changed: ${saved.provider ?? "?"}/${saved.model ?? "?"} → ${providerInfo.provider}/${providerInfo.model}`
          : "legacy dataset without embedding metadata");
      }
    }

    if (!needsReindex && saved?.pendingReindex && this.dimensions > 0 && hasData) {
      needsReindex = true;
      reasons.push(saved.pendingReason ?? "previous reindex did not complete");
    }

    const reason = reasons.length > 0 ? reasons.join("; ") : undefined;
    const pending = needsReindex
      ? { pendingReindex: true as const, ...(reason ? { pendingReason: reason } : {}) }
      : {};

    if (migrationRequired) {
      // Dropping/recreating the vector column destroys data. Persist a durable
      // pending marker BEFORE touching either table so a crash or failed final
      // metadata write cannot turn a half-migrated table into fresh, empty vectors.
      await this.embeddingMeta.write({
        ...(saved?.provider !== undefined ? { provider: saved.provider } : {}),
        ...(saved?.model !== undefined ? { model: saved.model } : {}),
        dimensions: saved?.dimensions ?? this.dimensions,
        pendingReindex: true,
        pendingReason: reason ?? "vector column migration pending",
      });
      this._assertLifecycleCurrent(lifecycle);
      await this._migrateVectorColumns(l1, l0, lifecycle);
      this._assertLifecycleCurrent(lifecycle);
    }

    if (providerInfo) {
      await this.embeddingMeta.write({
        provider: providerInfo.provider,
        model: providerInfo.model,
        dimensions: this.dimensions,
        ...pending,
      });
    } else if (
      migrationRequired ||
      saved === null ||
      saved.dimensions !== this.dimensions ||
      Boolean(saved.pendingReindex) !== needsReindex
    ) {
      // No provider info available (e.g. init() without providerInfo): still
      // keep dimensions and pendingReindex aligned with schema state without
      // clobbering a previously recorded provider/model pair unless vectors were dropped.
      await this.embeddingMeta.write(
        this.dimensions > 0 && saved
          ? {
              ...(saved.provider !== undefined ? { provider: saved.provider } : {}),
              ...(saved.model !== undefined ? { model: saved.model } : {}),
              dimensions: this.dimensions,
              ...pending,
            }
          : { dimensions: this.dimensions, ...pending },
      );
    }

    return { needsReindex, reason };
  }

  /** Width of the `vector` column in the existing tables (0 when absent). */
  private async _actualVectorDims(
    l1: Table | undefined,
    l0: Table | undefined,
    generation: number,
  ): Promise<number[]> {
    const dims: number[] = [];
    for (const table of [l1, l0]) {
      if (!table) continue;
      const field = (await table.schema()).fields.find((f) => f.name === "vector");
      this._assertLifecycleCurrent(generation);
      if (!field) {
        dims.push(0);
        continue;
      }
      const listSize = (field.type as unknown as { listSize?: number }).listSize;
      if (typeof listSize === "number") {
        dims.push(listSize);
        continue;
      }
      const m = /FixedSizeList\[(\d+)\]/.exec(String(field.type));
      dims.push(m ? Number(m[1]) : 0);
    }
    return dims;
  }

  /**
   * Drop the current vectors (if any) and add a fresh vector column for the
   * configured dimensions. Re-embedding happens through `reindexAll`; until
   * then affected rows carry null vectors and are skipped by vector search.
   */
  private async _migrateVectorColumns(
    l1: Table | undefined,
    l0: Table | undefined,
    generation: number,
  ): Promise<void> {
    const { arrow } = await this._loadDeps();
    this._assertLifecycleCurrent(generation);
    for (const table of [l1, l0]) {
      if (!table) continue;
      await this._withCommitRetry(`migrateVectorColumns(${table.name})`, async () => {
        await this._refreshTable(table, true);
        this._assertLifecycleCurrent(generation);
        const fields = (await table.schema()).fields;
        this._assertLifecycleCurrent(generation);
        if (fields.some((f) => f.name === "vector")) {
          await table.dropColumns(["vector"]);
          this._assertLifecycleCurrent(generation);
        }
        if (this.dimensions > 0) {
          const vectorType = new arrow.FixedSizeList(
            this.dimensions,
            new arrow.Field("item", new arrow.Float32(), true),
          );
          await table.addColumns(new arrow.Field("vector", vectorType, true));
          this._assertLifecycleCurrent(generation);
        }
      });
    }
  }

  hasPendingReindex(): boolean {
    return this.embeddingMeta.hasPending();
  }

  /**
   * Concurrency-safe open-or-create for cold starts across multiple processes/nodes.
   * Does not trust a one-shot `tableNames()` snapshot (a racing creator may have
   * created the directory before `_versions/` finished committing), uses
   * `createEmptyTable(..., { mode: "create" })` with no dummy seed row, and
   * retries both `openTable` and `createFn` inside one unified backoff loop.
   */
  private async _openOrCreateTable(
    conn: Connection,
    name: string,
    createFn: () => Promise<Table>,
    generation: number,
  ): Promise<Table> {
    let lastErr: unknown;
    for (let attempt = 0; attempt < TABLE_OPEN_CREATE_MAX_ATTEMPTS; attempt++) {
      this._assertLifecycleCurrent(generation);
      try {
        return await conn.openTable(name);
      } catch (openErr) {
        if (isNonRetryableStorageError(openErr)) throw openErr;
        lastErr = openErr;
      }
      this._assertLifecycleCurrent(generation);
      try {
        return await createFn();
      } catch (createErr) {
        if (isNonRetryableStorageError(createErr)) throw createErr;
        lastErr = createErr;
      }
      const delayMs =
        DEFAULT_COMMIT_BASE_DELAY_MS * Math.min(2 ** attempt, 8) +
        Math.floor(Math.random() * 60);
      await new Promise((resolve) => setTimeout(resolve, delayMs));
    }
    throw lastErr instanceof Error ? lastErr : new Error(String(lastErr));
  }

  private async _buildSchema(
    columns: Array<[string, "utf8" | "float64"]>,
    includeVector: boolean,
  ): Promise<InstanceType<ArrowModule["Schema"]>> {
    const { arrow } = await this._loadDeps();
    const fields: Array<InstanceType<ArrowModule["Field"]>> = columns.map(
      ([name, kind]) =>
        new arrow.Field(
          name,
          kind === "float64" ? new arrow.Float64() : new arrow.Utf8(),
          true,
        ),
    );
    if (includeVector && this.vecReady) {
      const vectorType = new arrow.FixedSizeList(
        this.dimensions,
        new arrow.Field("item", new arrow.Float32(), true),
      );
      fields.push(new arrow.Field("vector", vectorType, true));
    }
    return new arrow.Schema(fields);
  }

  private async _createL1(conn: Connection): Promise<Table> {
    const schema = await this._buildSchema(
      [
        ["record_id", "utf8"],
        ["content", "utf8"],
        [FTS_COLUMN, "utf8"],
        ["type", "utf8"],
        ["priority", "float64"],
        ["scene_name", "utf8"],
        ["session_key", "utf8"],
        ["session_id", "utf8"],
        ["team_id", "utf8"],
        ["task_id", "utf8"],
        ["user_id", "utf8"],
        ["agent_id", "utf8"],
        ["version", "float64"],
        ["timestamp_str", "utf8"],
        ["timestamp_start", "utf8"],
        ["timestamp_end", "utf8"],
        ["created_time", "utf8"],
        ["updated_time", "utf8"],
        ["metadata_json", "utf8"],
      ],
      true,
    );
    return await conn.createEmptyTable(L1_TABLE, schema, { mode: "create" });
  }

  private async _createL0(conn: Connection): Promise<Table> {
    const schema = await this._buildSchema(
      [
        ["record_id", "utf8"],
        ["session_key", "utf8"],
        ["session_id", "utf8"],
        ["team_id", "utf8"],
        ["task_id", "utf8"],
        ["user_id", "utf8"],
        ["agent_id", "utf8"],
        ["role", "utf8"],
        ["message_text", "utf8"],
        [FTS_COLUMN, "utf8"],
        ["recorded_at", "utf8"],
        ["timestamp", "float64"],
      ],
      true,
    );
    return await conn.createEmptyTable(L0_TABLE, schema, { mode: "create" });
  }

  private async _createProfiles(conn: Connection): Promise<Table> {
    const schema = await this._buildSchema(
      [
        ["id", "utf8"],
        ["type", "utf8"],
        ["filename", "utf8"],
        ["content", "utf8"],
        ["content_md5", "utf8"],
        ["team_id", "utf8"],
        ["agent_id", "utf8"],
        ["user_id", "utf8"],
        ["session_id", "utf8"],
        ["version", "float64"],
        ["created_at_ms", "float64"],
        ["updated_at_ms", "float64"],
      ],
      false,
    );
    return await conn.createEmptyTable(PROFILE_TABLE, schema, { mode: "create" });
  }

  private async _createMetaTable(conn: Connection): Promise<Table> {
    const schema = await this._buildSchema(
      [
        ["key", "utf8"],
        ["payload", "utf8"],
      ],
      false,
    );
    return await conn.createEmptyTable(EMBEDDING_META_TABLE, schema, { mode: "create" });
  }

  private async _ensureFtsIndex(table: Table, column: string, generation: number): Promise<boolean> {
    const hasFts = async (): Promise<boolean> => {
      const indices = await table.listIndices();
      this._assertLifecycleCurrent(generation);
      // LanceDB reports FTS indices as `indexType: "FTS"`; accept the older
      // "inverted" spelling too so existing datasets are recognized as well.
      return indices.some(
        (i) =>
          (i.columns ?? []).includes(column) &&
          ["fts", "inverted"].includes((i.indexType ?? "").toLowerCase()),
      );
    };
    try {
      const { lance } = await this._loadDeps();
      this._assertLifecycleCurrent(generation);
      await this._refreshTable(table, true);
      if (await hasFts()) return true;
      await this._withCommitRetry(
        `createFtsIndex(${column})`,
        async () => {
          await this._refreshTable(table, true);
          this._assertLifecycleCurrent(generation);
          if (await hasFts()) return;
          await table.createIndex(column, { config: lance.Index.fts() });
          this._assertLifecycleCurrent(generation);
        },
        FTS_INDEX_MAX_RETRIES,
      );
      return true;
    } catch (err) {
      if (!this._isLifecycleCurrent(generation)) throw err;
      // Another concurrent cold-start node may have finished creating the FTS index
      // right as our attempt failed — refresh once more before declaring unavailable.
      try {
        await this._refreshTable(table, true);
        this._assertLifecycleCurrent(generation);
        if (await hasFts()) return true;
      } catch {
        if (!this._isLifecycleCurrent(generation)) throw err;
        /* ignore */
      }
      this.logger?.warn?.(
        `${TAG} FTS index unavailable: ${err instanceof Error ? err.message : String(err)}`,
      );
      return false;
    }
  }

  isDegraded(): boolean {
    return this.degraded;
  }

  getCapabilities(): StoreCapabilities {
    return {
      vectorSearch: this.vecReady && !this.degraded,
      ftsSearch: this.ftsAvailable && !this.degraded,
      nativeHybridSearch: false,
      sparseVectors: false,
      profileRows: true,
    };
  }

  isFtsAvailable(): boolean {
    return this.ftsAvailable && !this.degraded;
  }

  close(): void {
    if (this.closing) {
      // A queued init() (which waits for the drain) must not reopen the store
      // after a second close() raced with the first drain, and a subsequent
      // init() after this close() must not reuse the aborted init promise.
      this.closeRequested = true;
      this.lifecycleGeneration += 1;
      if (this.initPromise) {
        const abortedInit = this.initPromise;
        this.initPromise = undefined;
        const prevClose = this.closePromise;
        this.closePromise = Promise.allSettled([prevClose, abortedInit]).then(() => undefined);
      }
      return;
    }
    this.closeRequested = false;
    this.closing = true;
    this.lifecycleGeneration += 1;
    const generation = this.lifecycleGeneration;
    // Stop timers and block new auto passes synchronously.
    this.autoMaintenance?.stop();
    const maintenance = this.autoMaintenance;
    const connToClose = this.conn;
    const initAtClose = this.initPromise;
    const prevClose = this.closePromise;
    // Snapshot the maintenance gate synchronously: closing=true prevents any new
    // optimize/reindex tasks from enqueuing after this point, so awaiting this
    // barrier drains everything that was already queued or running. close() never
    // waits on the gate itself, avoiding lock-wait cycles.
    const barrier = this.maintenanceQueue;
    // Detach handles synchronously so new operations on this instance stop immediately
    // (preserving sync close() semantics). In-flight optimize/reindex tasks hold local
    // Table references and connToClose stays open until the drain barrier completes.
    this.conn = undefined;
    this.l1 = undefined;
    this.l0 = undefined;
    this.profiles = undefined;
    this.metaTable = undefined;
    this.initPromise = undefined;
    this.ftsAvailable = false;
    this.embeddingInfo = undefined;
    this.embeddingMeta.reset();
    const drain = (async (): Promise<void> => {
      await Promise.allSettled([prevClose, initAtClose, maintenance?.waitForIdle(), barrier]);
      await this._cleanupClusterRuntime();
      try {
        if (generation === this.lifecycleGeneration) this.embeddingMeta.reset();
        connToClose?.close();
      } catch { /* already closed */ }
      if (this.closeRequested || generation === this.lifecycleGeneration) {
        this.autoMaintenance = undefined;
        this.reindexInFlight = false;
        this.closing = false;
        this.closeRequested = false;
      }
    })();
    this.closePromise = drain;
  }

  /** Await background close() drain (used by tests and graceful shutdown). */
  async whenClosed(): Promise<void> {
    await this.closePromise;
  }

  private async _cleanupClusterRuntime(): Promise<void> {
    if (this.refreshTimer) {
      clearTimeout(this.refreshTimer);
      this.refreshTimer = undefined;
    }
    this.refreshInFlight = false;
    this.refreshPending = false;
    const coord = this.clusterCoord;
    this.clusterCoord = undefined;
    if (coord) await coord.close().catch(() => undefined);
  }

  private _scheduleRemoteRefresh(): void {
    if (this.closing || this.clusterOptions?.enabled !== true || !this.conn || this.degraded) return;
    if (this.refreshTimer) return;
    const debounceMs = Math.max(10, this.clusterOptions.refreshDebounceMs ?? 100);
    this.refreshTimer = setTimeout(() => {
      this.refreshTimer = undefined;
      void this._runRemoteRefresh();
    }, debounceMs);
    this.refreshTimer.unref?.();
  }

  private async _runRemoteRefresh(): Promise<void> {
    if (this.closing || !this.conn || this.degraded) return;
    if (this.refreshInFlight) {
      this.refreshPending = true;
      return;
    }
    this.refreshInFlight = true;
    try {
      await Promise.all([
        this._refreshTable(this.l1, true),
        this._refreshTable(this.l0, true),
        this._refreshTable(this.profiles, true),
      ]);
    } catch (err) {
      this.logger?.warn?.(`${TAG} remote refresh after change notice failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      this.refreshInFlight = false;
      if (this.refreshPending && !this.closing) {
        this.refreshPending = false;
        this._scheduleRemoteRefresh();
      }
    }
  }

  private async _withClusterLock<T>(
    scope: string,
    fn: () => Promise<T>,
  ): Promise<T> {
    const coord = this.clusterCoord;
    if (!coord || this.clusterOptions?.enabled !== true) {
      return await fn();
    }
    const res = await coord.runExclusive(scope, {}, () => fn());
    if (res.ran) return res.value;
    // Contention timeout NEVER bypasses the lock; only Redis outages may bypass (when configured).
    if (res.reason === "contention") {
      throw new Error(`${TAG} cluster lock ${scope} busy after wait timeout; caller should retry`);
    }
    if (this.clusterOptions?.failureMode === "fail") {
      throw new Error(`${TAG} cluster Redis lock ${scope} unavailable (failureMode=fail)`);
    }
    this.logger?.warn?.(`${TAG} cluster lock ${scope} bypassed on Redis error; relying on DB-level OCC/CAS`);
    return await fn();
  }

  private _maybeClusterWriteLock<T>(fn: () => Promise<T>): Promise<T> {
    if (this.clusterCoord && this.clusterOptions?.lockWrites === true) {
      return this._withClusterLock("write", fn);
    }
    return fn();
  }

  // ── Shared helpers ───────────────────────────────────────

  private _publishClusterChange(): void {
    this.clusterChangeSeq += 1;
    this.clusterCoord?.publishChange(this.clusterChangeSeq);
  }

  private _noteDataModification(): void {
    this.writeGeneration += 1;
    this.autoMaintenance?.noteWrite();
    this._publishClusterChange();
  }

  private async _upsertRow(table: Table | undefined, idField: string, id: string, row: Row): Promise<boolean> {
    if (!table || this.degraded) return false;
    try {
      return await this._maybeClusterWriteLock(() => this._upsertRowInner(table, idField, id, row));
    } catch (err) {
      this.logger?.warn?.(`${TAG} upsert lock failed for ${id}: ${err instanceof Error ? err.message : String(err)}`);
      return false;
    }
  }

  private async _upsertRowInner(table: Table | undefined, idField: string, id: string, row: Row): Promise<boolean> {
    if (!table || this.degraded) return false;
    try {
      // mergeInsert is a single transaction: a failed write leaves the old
      // row intact (delete-then-add used to lose it on any add failure).
      await this._withCommitRetry(`upsert(${id})`, () =>
        table.mergeInsert(idField)
          .whenMatchedUpdateAll()
          .whenNotMatchedInsertAll()
          .execute([row]),
      );
      this._noteDataModification();
      return true;
    } catch (err) {
      this.logger?.warn?.(`${TAG} upsert failed for ${id}: ${err instanceof Error ? err.message : String(err)}`);
      return false;
    }
  }

  // ── L1 Write ─────────────────────────────────────────────

  upsertL1(record: MemoryRecord, embedding?: Float32Array): MaybePromise<boolean> {
    return this._upsertRow(this.l1, "record_id", record.id, buildL1Row(record, embedding, this.vecReady));
  }

  async deleteL1(recordId: string, filter?: IsolationFilter): Promise<boolean> {
    if (!this.l1) return false;
    const w = whereFrom({ record_id: recordId, ...(filter ? {
      team_id: filter.teamId, user_id: filter.userId, agent_id: filter.agentId,
      session_id: filter.sessionId, task_id: filter.taskId, session_key: filter.sessionKey,
    } : {}) });
    try {
      return await this._maybeClusterWriteLock(async () => {
        // `delete()` resolves even when the predicate matched nothing, so report
        // whether a row actually disappeared — callers use this for counts/audit.
        const table = this.l1;
        if (!table) return false;
        await this._refreshTable(table);
        const before = await table.countRows(w);
        if (before === 0) return false;
        await this._withCommitRetry(`deleteL1(${recordId})`, () => table.delete(w));
        const after = await table.countRows(w);
        if (after < before) this._noteDataModification();
        return after < before;
      });
    } catch (err) {
      this.logger?.warn?.(`${TAG} deleteL1 failed for ${recordId}: ${err instanceof Error ? err.message : String(err)}`);
      return false;
    }
  }

  async deleteL1Batch(recordIds: string[], filter?: IsolationFilter): Promise<boolean> {
    if (!this.l1 || this.degraded) return false;
    if (recordIds.length === 0) return true;
    const ids = recordIds.map((id) => lit(id)).join(", ");
    const isoSql = filter ? isolationWhere(filter) : "";
    const iso = isoSql ? ` AND ${isoSql}` : "";
    try {
      return await this._maybeClusterWriteLock(async () => {
        const table = this.l1;
        if (!table || this.degraded) return false;
        await this._withCommitRetry("deleteL1Batch", () => table.delete(`record_id IN (${ids})${iso}`));
        this._noteDataModification();
        return true;
      });
    } catch (err) {
      this.logger?.warn?.(`${TAG} deleteL1Batch failed: ${err instanceof Error ? err.message : String(err)}`);
      return false;
    }
  }

  async deleteL1Expired(cutoffIso: string): Promise<number> {
    if (!this.l1) return 0;
    try {
      return await this._maybeClusterWriteLock(async () => {
        // Match SQLite: never treat an empty timestamp as expired, and refuse a
        // single pass that would remove more than 80% of the table (bad cutoff).
        const table = this.l1;
        if (!table) return 0;
        await this._refreshTable(table);
        const expiredWhere = `updated_time != '' AND updated_time < ${lit(cutoffIso)}`;
        const expired = await table.countRows(expiredWhere);
        if (expired <= 0) return 0;
        const total = await table.countRows();
        if (total > 0 && expired / total > 0.8) {
          this.logger?.warn?.(
            `${TAG} deleteL1Expired blocked: would delete ${expired}/${total} rows (>80%), cutoff=${cutoffIso}`,
          );
          return 0;
        }
        await this._withCommitRetry("deleteL1Expired", () => table.delete(expiredWhere));
        const deleted = Math.max(0, total - (await table.countRows()));
        if (deleted > 0) this._noteDataModification();
        return deleted;
      });
    } catch (err) {
      this.logger?.warn?.(`${TAG} deleteL1Expired failed: ${err instanceof Error ? err.message : String(err)}`);
      return 0;
    }
  }

  // ── L1 Read ──────────────────────────────────────────────

  async countL1(filter?: L1CountFilter): Promise<number> {
    if (!this.l1) return 0;
    try {
      const w = l1WhereParts(filter).join(" AND ");
      return await this.l1.countRows(w || undefined);
    } catch { return 0; }
  }

  async queryL1Records(filter?: L1QueryFilter): Promise<L1RecordRow[]> {
    if (!this.l1) return [];
    try {
      const parts: string[] = [];
      if (filter?.recordIds?.length) {
        parts.push(`record_id IN (${filter.recordIds.map((id) => lit(id)).join(", ")})`);
      }
      if (filter?.sessionKey !== undefined) parts.push(`session_key = ${lit(filter.sessionKey)}`);
      if (filter?.sessionId !== undefined) parts.push(`session_id = ${lit(filter.sessionId)}`);
      if (filter?.taskId !== undefined) parts.push(`task_id = ${lit(filter.taskId)}`);
      if (filter?.teamId !== undefined) parts.push(`team_id = ${lit(filter.teamId)}`);
      if (filter?.userId !== undefined) parts.push(`user_id = ${lit(filter.userId)}`);
      if (filter?.agentId !== undefined) parts.push(`agent_id = ${lit(filter.agentId)}`);
      if (filter?.updatedAfter !== undefined) parts.push(`updated_time > ${lit(filter.updatedAfter)}`);
      let q = this.l1.query();
      if (parts.length) q = q.where(parts.join(" AND "));
      const rows = await q.orderBy({ columnName: "updated_time", ascending: true }).toArray();
      return rows.map((r) => toL1RecordRow(r as Row));
    } catch { return []; }
  }

  async getAllL1Texts(): Promise<Array<{ record_id: string; content: string; updated_time: string }>> {
    if (!this.l1) return [];
    try {
      const rows = await this.l1.query().select(["record_id", "content", "updated_time"]).toArray();
      return rows.map((r) => ({
        record_id: str(r.record_id), content: str(r.content), updated_time: str(r.updated_time),
      }));
    } catch { return []; }
  }

  // ── L1 Search ────────────────────────────────────────────

  async searchL1Vector(
    queryEmbedding: Float32Array, topK = 5, _queryText?: string, filter?: IsolationFilter,
  ): Promise<L1SearchResult[]> {
    if (!this.l1 || !this.vecReady || this.degraded) return [];
    try {
      const w = isolationWhere(filter);
      const retrieve = filter ? Math.max(topK * 5, topK + ZERO_VEC_BUFFER) : topK + ZERO_VEC_BUFFER;
      let q = this.l1.vectorSearch(Array.from(queryEmbedding)).distanceType("cosine").limit(retrieve);
      if (w) q = q.where(w);
      const rows = await q.toArray();
      const out: L1SearchResult[] = [];
      for (const r of rows) {
        const d = num((r as Row)._distance, Number.NaN);
        if (!Number.isFinite(d)) continue;
        const row = r as Row;
        if (filter && !rowMatchesIsolation(row as never, filter)) continue;
        const base = toL1RecordRow(row);
        out.push({
          ...base,
          score: Math.max(0, Math.min(1, 1 - d)),
        });
        if (out.length >= topK) break;
      }
      return out;
    } catch (err) {
      this.logger?.warn?.(`${TAG} searchL1Vector failed: ${err instanceof Error ? err.message : String(err)}`);
      return [];
    }
  }

  async searchL1Fts(ftsQuery: string, limit = 20, filter?: IsolationFilter): Promise<L1FtsResult[]> {
    if (!this.l1 || !this.ftsAvailable) return [];
    try {
      const text = ftsText(ftsQuery);
      if (!text) return [];
      const w = isolationWhere(filter);
      let q = this.l1.search(text, "fts", FTS_COLUMN);
      if (w) q = q.where(w);
      const rows = await q.limit(Math.max(limit * 5, limit)).toArray();
      const out: L1FtsResult[] = [];
      for (const r of rows) {
        const row = r as Row;
        if (filter && !rowMatchesIsolation(row, filter)) continue;
        const base = toL1SearchRow(row);
        out.push({ ...base, score: ftsScore(row) });
        if (out.length >= limit) break;
      }
      return out;
    } catch { return []; }
  }

  // ── L0 Write ─────────────────────────────────────────────

  upsertL0(record: L0Record, embedding?: Float32Array): MaybePromise<boolean> {
    return this._upsertRow(this.l0, "record_id", record.id, buildL0Row(record, embedding, this.vecReady));
  }

  async updateL0Embedding(recordId: string, embedding: Float32Array): Promise<boolean> {
    if (!this.l0 || !this.vecReady || this.degraded) return false;
    try {
      return await this._maybeClusterWriteLock(async () => {
        const table = this.l0;
        if (!table || !this.vecReady || this.degraded) return false;
        const res = await this._withCommitRetry(`updateL0Embedding(${recordId})`, () =>
          table.update({
            where: `record_id = ${lit(recordId)}`,
            values: { vector: Array.from(embedding) },
          }),
        );
        if (res.rowsUpdated > 0) this._noteDataModification();
        return res.rowsUpdated > 0;
      });
    } catch (err) {
      this.logger?.warn?.(
        `${TAG} updateL0Embedding failed for ${recordId}: ${err instanceof Error ? err.message : String(err)}`,
      );
      return false;
    }
  }

  async insertL0Batch(records: L0Record[]): Promise<number> {
    if (!this.l0 || this.degraded || records.length === 0) return 0;

    return this._maybeClusterWriteLock(() => this._withL0Lock(async () => {
      if (!this.l0 || this.degraded) {
        throw new Error(`${TAG} insertL0Batch failed: store is closed or degraded`);
      }

      // The interface requires duplicate ids to surface as an error (like Mongo's
      // unique _id). LanceDB `add()` has no uniqueness constraint, so reject both
      // duplicates inside the batch and ids that already exist.
      const seen = new Set<string>();
      for (const r of records) {
        if (seen.has(r.id)) {
          throw new Error(`${TAG} insertL0Batch duplicate record id in batch: ${r.id}`);
        }
        seen.add(r.id);
      }
      const ids = [...seen].map((id) => lit(id)).join(", ");
      const rows = records.map((r) => buildL0Row(r, undefined, this.vecReady));
      const table = this.l0;
      try {
        await this._withCommitRetry("insertL0Batch", async () => {
          await this._refreshTable(table);
          const existing = await table.query().where(`record_id IN (${ids})`).toArray();
          if (existing.length > 0) {
            throw new Error(`${TAG} insertL0Batch duplicate record id: ${str(existing[0].record_id)}`);
          }
          await table.add(rows);
          this._noteDataModification();
        });
        return records.length;
      } catch (err) {
        this.logger?.warn?.(
          `${TAG} insertL0Batch failed: ${err instanceof Error ? err.message : String(err)}`,
        );
        throw err;
      }
    }));
  }

  async deleteL0(recordId: string, filter?: IsolationFilter): Promise<boolean> {
    if (!this.l0) return false;
    const w = whereFrom({ record_id: recordId, ...(filter ? {
      team_id: filter.teamId, user_id: filter.userId, agent_id: filter.agentId,
      session_id: filter.sessionId, task_id: filter.taskId, session_key: filter.sessionKey,
    } : {}) });
    try {
      return await this._maybeClusterWriteLock(async () => {
        const table = this.l0;
        if (!table) return false;
        await this._refreshTable(table);
        const before = await table.countRows(w);
        if (before === 0) return false;
        await this._withCommitRetry(`deleteL0(${recordId})`, () => table.delete(w));
        const after = await table.countRows(w);
        if (after < before) this._noteDataModification();
        return after < before;
      });
    } catch (err) {
      this.logger?.warn?.(`${TAG} deleteL0 failed for ${recordId}: ${err instanceof Error ? err.message : String(err)}`);
      return false;
    }
  }

  async deleteL0Expired(cutoffIso: string): Promise<number> {
    if (!this.l0) return 0;
    try {
      return await this._maybeClusterWriteLock(async () => {
        // Match SQLite: never treat an empty timestamp as expired, and refuse a
        // single pass that would remove more than 80% of the table (bad cutoff).
        const table = this.l0;
        if (!table) return 0;
        await this._refreshTable(table);
        const expiredWhere = `recorded_at != '' AND recorded_at < ${lit(cutoffIso)}`;
        const expired = await table.countRows(expiredWhere);
        if (expired <= 0) return 0;
        const total = await table.countRows();
        if (total > 0 && expired / total > 0.8) {
          this.logger?.warn?.(
            `${TAG} deleteL0Expired blocked: would delete ${expired}/${total} rows (>80%), cutoff=${cutoffIso}`,
          );
          return 0;
        }
        await this._withCommitRetry("deleteL0Expired", () => table.delete(expiredWhere));
        const deleted = Math.max(0, total - (await table.countRows()));
        if (deleted > 0) this._noteDataModification();
        return deleted;
      });
    } catch (err) {
      this.logger?.warn?.(`${TAG} deleteL0Expired failed: ${err instanceof Error ? err.message : String(err)}`);
      return 0;
    }
  }

  // ── L0 Read ──────────────────────────────────────────────

  async countL0(filter?: L0CountFilter): Promise<number> {
    if (!this.l0) return 0;
    try {
      const w = l0WhereParts(filter).join(" AND ");
      return await this.l0.countRows(w || undefined);
    } catch { return 0; }
  }

  private async _queryL0Rows(sessionKey: string, afterRecordedAtMs?: number, limit = 50): Promise<L0QueryRow[]> {
    if (!this.l0) return [];
    const parts = [`session_key = ${lit(sessionKey)}`];
    // The L1 runner cursor is the write time (recorded_at), not the
    // conversation timestamp. Compare ISO strings just like SQLite does, and
    // read oldest-first so a limited backlog never skips earlier messages.
    if (afterRecordedAtMs !== undefined && afterRecordedAtMs > 0) {
      parts.push(`recorded_at > ${lit(new Date(afterRecordedAtMs).toISOString())}`);
    }
    try {
      const rows = await this.l0.query()
        .where(parts.join(" AND "))
        .orderBy({ columnName: "recorded_at", ascending: true })
        .limit(limit)
        .toArray();
      return rows.map((r) => toL0QueryRow(r as Row));
    } catch { return []; }
  }

  queryL0ForL1(sessionKey: string, afterRecordedAtMs?: number, limit = 50): Promise<L0QueryRow[]> {
    return this._queryL0Rows(sessionKey, afterRecordedAtMs, limit);
  }

  async queryL0GroupedBySessionId(
    sessionKey: string, afterRecordedAtMs?: number, limit = 50,
  ): Promise<L0SessionGroup[]> {
    const rows = await this._queryL0Rows(sessionKey, afterRecordedAtMs, limit);
    const groups = new Map<string, L0SessionGroup>();
    for (const r of rows) {
      const key = `${r.session_id}\u0000${r.team_id}\u0000${r.user_id}\u0000${r.agent_id}\u0000${r.task_id}`;
      let g = groups.get(key);
      if (!g) {
        g = {
          sessionId: r.session_id, teamId: r.team_id || undefined,
          userId: r.user_id, agentId: r.agent_id, taskId: r.task_id || undefined,
          messages: [],
        };
        groups.set(key, g);
      }
      g.messages.push({
        id: r.record_id, role: r.role, content: r.message_text,
        timestamp: r.timestamp, recordedAtMs: Date.parse(r.recorded_at),
      });
    }
    // Match SQLite: groups are ordered by their earliest message timestamp.
    return [...groups.values()].sort(
      (a, b) => (a.messages[0]?.timestamp ?? 0) - (b.messages[0]?.timestamp ?? 0),
    );
  }

  async getAllL0Texts(): Promise<Array<{ record_id: string; message_text: string; recorded_at: string }>> {
    if (!this.l0) return [];
    try {
      const rows = await this.l0.query().select(["record_id", "message_text", "recorded_at"]).toArray();
      return rows.map((r) => ({
        record_id: str(r.record_id), message_text: str(r.message_text), recorded_at: str(r.recorded_at),
      }));
    } catch { return []; }
  }

  // ── L0 Search ────────────────────────────────────────────

  async searchL0Vector(
    queryEmbedding: Float32Array, topK = 5, _queryText?: string, filter?: IsolationFilter,
  ): Promise<L0SearchResult[]> {
    if (!this.l0 || !this.vecReady || this.degraded) return [];
    try {
      const w = isolationWhere(filter);
      const retrieve = filter ? Math.max(topK * 5, topK + ZERO_VEC_BUFFER) : topK + ZERO_VEC_BUFFER;
      let q = this.l0.vectorSearch(Array.from(queryEmbedding)).distanceType("cosine").limit(retrieve);
      if (w) q = q.where(w);
      const rows = await q.toArray();
      const out: L0SearchResult[] = [];
      for (const r of rows) {
        const row = r as Row;
        const d = num(row._distance, Number.NaN);
        if (!Number.isFinite(d)) continue;
        if (filter && !rowMatchesIsolation(row, filter)) continue;
        const base = toL0QueryRow(row);
        out.push({
          ...base, role: base.role, score: Math.max(0, Math.min(1, 1 - d)),
        });
        if (out.length >= topK) break;
      }
      return out;
    } catch { return []; }
  }

  async searchL0Fts(ftsQuery: string, limit = 20, filter?: IsolationFilter): Promise<L0FtsResult[]> {
    if (!this.l0 || !this.ftsAvailable) return [];
    try {
      const text = ftsText(ftsQuery);
      if (!text) return [];
      const w = isolationWhere(filter);
      let q = this.l0.search(text, "fts", FTS_COLUMN);
      if (w) q = q.where(w);
      const rows = await q.limit(Math.max(limit * 5, limit)).toArray();
      const out: L0FtsResult[] = [];
      for (const r of rows) {
        const row = r as Row;
        if (filter && !rowMatchesIsolation(row, filter)) continue;
        out.push({ ...toL0QueryRow(row), score: ftsScore(row) });
        if (out.length >= limit) break;
      }
      return out;
    } catch { return []; }
  }

  // ── Profiles ─────────────────────────────────────────────

  async pullProfiles(): Promise<ProfileRecord[]> {
    if (!this.profiles) return [];
    try {
      const rows = await this.profiles.query().toArray();
      return rows.map((r) => toProfileRecord(r as Row));
    } catch { return []; }
  }

  async queryProfilesByIds(ids: string[]): Promise<ProfileRecord[]> {
    if (!this.profiles || ids.length === 0) return [];
    try {
      const rows = await this.profiles.query()
        .where(`id IN (${ids.map((id) => lit(id)).join(", ")})`).toArray();
      return rows.map((r) => toProfileRecord(r as Row));
    } catch { return []; }
  }

  async queryProfiles(filter?: ProfileFilter): Promise<ProfileRecord[]> {
    if (!this.profiles) return [];
    try {
      const w = whereFrom({
        type: filter?.type, team_id: filter?.teamId,
        user_id: filter?.userId, agent_id: filter?.agentId,
      });
      let q = this.profiles.query();
      if (w) q = q.where(w);
      const rows = await q.toArray();
      return rows
        .map((r) => toProfileRecord(r as Row))
        .filter((p) => !filter?.pathPrefix || p.filename.startsWith(filter.pathPrefix));
    } catch { return []; }
  }

  async countProfiles(filter?: ProfileFilter): Promise<number> {
    return (await this.queryProfiles(filter)).length;
  }

  async syncProfiles(records: ProfileSyncRecord[]): Promise<void> {
    if (!this.profiles || records.length === 0) return;
    if (this.clusterCoord && this.clusterOptions?.lockProfiles !== false) {
      // Cross-node lock closes the first-insert race that CAS alone cannot cover.
      await this._withClusterLock("profiles", () => this._syncProfilesInner(records));
      return;
    }
    await this._syncProfilesInner(records);
  }

  private async _syncProfilesInner(records: ProfileSyncRecord[]): Promise<void> {
    await this._withProfileLock(async () => {
      if (!this.profiles) {
        throw new Error(`${TAG} syncProfiles failed: store is closed`);
      }

      // Optimistic lock (same contract as Mongo / TCVDB):
      // - Existing rows: a `baselineVersion` write is a single-row atomic CAS via
      //   `table.update({ where: "id = ... AND version = baseline", values })`, with
      //   `checkoutLatest()` forced before each retry. For a unique id, only one
      //   independent connection/process racing on the same baseline can win.
      // - First-time creation: if the conditional update matches nothing and the id is
      //   still absent after refresh, fall back to insert-only
      //   `mergeInsert("id").whenNotMatchedInsertAll()`. Because LanceDB does not enforce
      //   a unique primary-key constraint, this does not guarantee cross-node mutual
      //   exclusion: concurrent first inserts can both see no row and commit, yielding
      //   duplicate rows.
      // - Locked records are committed one by one (one transaction per record), not as
      //   an atomic batch: a failure on a later record does not roll back earlier
      //   committed records.
      // - Records without `baselineVersion` are still batch-upserted in one
      //   `mergeInsert` transaction.
      const table = this.profiles;
      const locked = records.filter((r) => r.baselineVersion !== undefined);
      const unlocked = records.filter((r) => r.baselineVersion === undefined);
      try {
        for (const r of locked) {
          const row = buildProfileRow(r);
          const { id: _id, ...updateValues } = row;
          await this._withCommitRetry(`syncProfiles(${r.id})`, async () => {
            await this._refreshTable(table, true, true);
            const res = await table.update({
              where: `id = ${lit(r.id)} AND version = ${r.baselineVersion}`,
              values: updateValues as Record<string, string | number>,
            });
            if (res.rowsUpdated > 1) {
              this.logger?.warn?.(
                `${TAG} syncProfiles updated ${res.rowsUpdated} rows for id=${r.id} baseline=${r.baselineVersion}; duplicate profile rows exist`,
              );
            }
            if (res.rowsUpdated > 0) {
              return;
            }
            // No row matched (id, baselineVersion): distinguish between a version
            // conflict on an existing row vs. a first-time insert of a missing row.
            await this._refreshTable(table, true, true);
            const existing = await table.query().where(`id = ${lit(r.id)}`).limit(1).toArray();
            if (existing.length > 0) {
              const current = num((existing[0] as Row).version);
              throw new Error(
                `${TAG} profile optimistic-lock conflict id=${r.id} ` +
                `baseline=${r.baselineVersion} current=${current}`,
              );
            }
            const mergeRes = await table
              .mergeInsert("id")
              .whenNotMatchedInsertAll()
              .execute([row]);
            const inserted = num((mergeRes as unknown as { numInsertedRows?: number })?.numInsertedRows, 1);
            if (inserted === 0) {
              await this._refreshTable(table, true, true);
              const raced = await table.query().where(`id = ${lit(r.id)}`).limit(1).toArray();
              const current = raced.length > 0 ? num((raced[0] as Row).version) : -1;
              throw new Error(
                `${TAG} profile optimistic-lock conflict id=${r.id} ` +
                `baseline=${r.baselineVersion} current=${current}`,
              );
            }
          });
        }

        if (unlocked.length > 0) {
          const unlockedRows = unlocked.map(buildProfileRow);
          await this._withCommitRetry("syncProfiles(upsert)", () =>
            table
              .mergeInsert("id")
              .whenMatchedUpdateAll()
              .whenNotMatchedInsertAll()
              .execute(unlockedRows),
          );
        }
        this._publishClusterChange();
      } catch (err) {
        this.logger?.warn?.(`${TAG} syncProfiles failed: ${err instanceof Error ? err.message : String(err)}`);
        throw err;
      }
    });
  }

  async deleteProfiles(recordIds: string[]): Promise<void> {
    if (!this.profiles || recordIds.length === 0) return;
    try {
      if (this.clusterCoord && this.clusterOptions?.lockProfiles !== false) {
        await this._withClusterLock("profiles", () => this._deleteProfilesInner(recordIds));
        return;
      }
      await this._deleteProfilesInner(recordIds);
    } catch (err) {
      this.logger?.warn?.(`${TAG} deleteProfiles failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  private async _deleteProfilesInner(recordIds: string[]): Promise<void> {
    await this._withProfileLock(async () => {
      if (!this.profiles) return;
      const table = this.profiles;
      try {
        await this._withCommitRetry("deleteProfiles", () =>
          table.delete(`id IN (${recordIds.map((id) => lit(id)).join(", ")})`),
        );
        this._publishClusterChange();
      } catch (err) {
        this.logger?.warn?.(`${TAG} deleteProfiles failed: ${err instanceof Error ? err.message : String(err)}`);
      }
    });
  }

  // ── Maintenance ──────────────────────────────────────────

  /**
   * Run LanceDB maintenance (fragment compaction + incremental index fold +
   * optional version pruning). Automatically scheduled by default for single-node
   * deployments (local or S3); `indexFoldOnly` runs compaction/index fold without pruning.
   */
  async optimize(options?: LanceOptimizeOptions): Promise<LanceOptimizeResult> {
    if (this.closing || !this.conn || this.degraded) return { optimizedTables: [], failedTables: [] };
    // Lock order is strictly local gate → non-blocking Redis maint lock; the unlocked
    // inner method never touches either lock, so there is no recursion or cycle.
    return this._withMaintenanceGate(() => this._optimizeWithClusterLock(options));
  }

  private async _optimizeWithClusterLock(options?: LanceOptimizeOptions): Promise<LanceOptimizeResult> {
    if (this.closing || !this.conn || this.degraded) return { optimizedTables: [], failedTables: [] };
    if (this.clusterCoord && this.clusterOptions?.enabled === true) {
      const res = await this.clusterCoord.runExclusive("maint", { waitMs: 0 }, (signal) =>
        this._optimizeUnlocked(options, signal),
      );
      if (!res.ran) {
        return { optimizedTables: [], failedTables: [], skipped: true, skippedReason: res.reason };
      }
      return res.value;
    }
    return this._optimizeUnlocked(options);
  }

  private async _optimizeUnlocked(
    options?: LanceOptimizeOptions,
    signal?: AbortSignal,
  ): Promise<LanceOptimizeResult> {
    if (this.closing || !this.conn || this.degraded || signal?.aborted) {
      return { optimizedTables: [], failedTables: [] };
    }
    const all: Array<[LanceOptimizeTable, string, Table | undefined]> = [
      ["L1", L1_TABLE, this.l1],
      ["L0", L0_TABLE, this.l0],
      ["profiles", PROFILE_TABLE, this.profiles],
      ["meta", EMBEDDING_META_TABLE, this.metaTable],
    ];
    const filtered = options?.targets
      ? all.filter(([label]) => options.targets!.includes(label))
      : all;
    const tables = filtered.map(([, name, table]) => [name, table] as [string, Table | undefined]);
    return optimizeLanceTables(
      tables,
      options,
      (label, fn) => this._withCommitRetry(label, fn),
      this.logger,
      () => !this.closing && !this.degraded && !signal?.aborted,
    );
  }

  // ── Reindex ──────────────────────────────────────────────

  async reindexAll(
    embedFn: (text: string) => Promise<Float32Array>,
    onProgress?: (done: number, total: number, layer: "L1" | "L0") => void,
  ): Promise<{ l1Count: number; l0Count: number }> {
    if (this.closing || !this.conn || !this.vecReady || this.degraded) return { l1Count: 0, l0Count: 0 };

    this.reindexInFlight = true;
    try {
      // Serialize with auto/manual optimize under the single maintenance gate.
      return await this._withMaintenanceGate(() => this._reindexWithClusterLock(embedFn, onProgress));
    } finally {
      this.reindexInFlight = false;
      this.autoMaintenance?.notifyReindexSettled();
    }
  }

  private async _reindexWithClusterLock(
    embedFn: (text: string) => Promise<Float32Array>,
    onProgress?: (done: number, total: number, layer: "L1" | "L0") => void,
  ): Promise<{ l1Count: number; l0Count: number }> {
    if (this.closing || !this.conn || this.degraded) return { l1Count: 0, l0Count: 0 };
    if (this.clusterCoord && this.clusterOptions?.enabled === true) {
      const res = await this.clusterCoord.runExclusive("maint", { waitMs: 0 }, (signal) =>
        this._reindexAllInner(embedFn, onProgress, signal),
      );
      if (!res.ran) {
        this.logger?.info?.(
          `${TAG} reindexAll skipped on cluster maint lock (reason=${res.reason}); pendingReindex preserved`,
        );
        return { l1Count: 0, l0Count: 0 };
      }
      return res.value;
    }
    return this._reindexAllInner(embedFn, onProgress);
  }

  private async _reindexAllInner(
    embedFn: (text: string) => Promise<Float32Array>,
    onProgress?: (done: number, total: number, layer: "L1" | "L0") => void,
    signal?: AbortSignal,
  ): Promise<{ l1Count: number; l0Count: number }> {
    if (this.closing || !this.conn || this.degraded || signal?.aborted) return { l1Count: 0, l0Count: 0 };
    try {
      const generationBefore = this.writeGeneration;
      const result = await reindexTables(
        [
          { table: this.l1, idField: "record_id", textField: "content", layer: "L1" },
          { table: this.l0, idField: "record_id", textField: "message_text", layer: "L0" },
        ],
        embedFn,
        onProgress,
        () => !this.closing && Boolean(this.conn) && !this.degraded && !signal?.aborted,
        <T>(label: string, fn: () => Promise<T>) => this._withCommitRetry(label, fn),
        (table) => this._refreshTable(table),
      );
      if (!result.interrupted && !signal?.aborted && !this.closing && this.conn && !this.degraded) {
        if (this.writeGeneration !== generationBefore) {
          // A write landed after the snapshot, or rewrote a row after its vector
          // update. Even when every snapshot row updated, the pass may have
          // missed rows or left stale vectors; keep pendingReindex for a retry.
          await this.embeddingMeta.markPending("concurrent writes during reindex", this.dimensions);
        } else {
          await this.embeddingMeta.clearPending();
        }
      }
      return { l1Count: result.l1Count, l0Count: result.l0Count };
    } catch (err) {
      this.logger?.warn?.(`${TAG} reindexAll failed: ${err instanceof Error ? err.message : String(err)}`);
      throw err;
    }
  }

  // ── Optional v2 pagination ───────────────────────────────

  async queryL0Paginated(filter: L0PaginatedFilter): Promise<L0PaginatedResult> {
    if (!this.l0) return { rows: [], total: 0 };
    const w = l0WhereParts(filter).join(" AND ");
    try {
      const total = await this.l0.countRows(w || undefined);
      let q = this.l0.query();
      if (w) q = q.where(w);
      const rows = await q
        .orderBy({ columnName: "timestamp", ascending: false })
        .offset(filter.offset)
        .limit(filter.limit)
        .toArray();
      return { rows: rows.map((r) => toL0QueryRow(r as Row)), total };
    } catch { return { rows: [], total: 0 }; }
  }

  async queryL1Paginated(filter: L1PaginatedFilter): Promise<L1PaginatedResult> {
    if (!this.l1) return { rows: [], total: 0 };
    const w = l1WhereParts(filter).join(" AND ");
    try {
      const total = await this.l1.countRows(w || undefined);
      let q = this.l1.query();
      if (w) q = q.where(w);
      const rows = await q
        .orderBy({ columnName: "updated_time", ascending: false })
        .offset(filter.offset)
        .limit(filter.limit)
        .toArray();
      return { rows: rows.map((r) => toL1RecordRow(r as Row)), total };
    } catch { return { rows: [], total: 0 }; }
  }

  async deleteL0BySession(sessionId: string, filter?: IsolationFilter): Promise<number> {
    if (!this.l0) return 0;
    // An empty session id would match legacy rows whose session_key/session_id
    // are both empty — refuse it just like the SQLite backend does.
    const sid = (sessionId ?? "").trim();
    if (!sid) throw new Error(`${TAG} deleteL0BySession requires a non-empty sessionId`);
    const parts = [`(session_key = ${lit(sid)} OR session_id = ${lit(sid)})`];
    const iso = isolationWhere(filter);
    if (iso) parts.push(iso);
    const w = parts.join(" AND ");
    try {
      return await this._maybeClusterWriteLock(async () => {
        const table = this.l0;
        if (!table) return 0;
        await this._refreshTable(table);
        const before = await table.countRows(w);
        await this._withCommitRetry(`deleteL0BySession(${sid})`, () => table.delete(w));
        const deleted = Math.max(0, before - (await table.countRows(w)));
        if (deleted > 0) this._noteDataModification();
        return deleted;
      });
    } catch (err) {
      this.logger?.warn?.(`${TAG} deleteL0BySession failed for ${sid}: ${err instanceof Error ? err.message : String(err)}`);
      return 0;
    }
  }

  async clearMemoryContent(filter: MemoryContentClearFilter): Promise<MemoryContentClearResult> {
    const teamId = (filter?.teamId ?? "").trim();
    const agentId = (filter?.agentId ?? "").trim();
    if (!teamId || !agentId) {
      throw new Error(`${TAG} clearMemoryContent requires non-empty teamId and agentId`);
    }
    const userId = filter.userId?.trim() || undefined;
    const w = `team_id = ${lit(teamId)} AND agent_id = ${lit(agentId)}${userId ? ` AND user_id = ${lit(userId)}` : ""}`;
    let l0Deleted = 0, l1Deleted = 0, profilesDeleted = 0;
    try {
      await this._maybeClusterWriteLock(async () => {
        if (this.l0) {
          const table = this.l0;
          await this._refreshTable(table);
          const before = await table.countRows(w);
          await this._withCommitRetry("clearMemoryContent(l0)", () => table.delete(w));
          l0Deleted = Math.max(0, before - (await table.countRows(w)));
          if (l0Deleted > 0) this._noteDataModification();
        }
        if (this.l1) {
          const table = this.l1;
          await this._refreshTable(table);
          const before = await table.countRows(w);
          await this._withCommitRetry("clearMemoryContent(l1)", () => table.delete(w));
          l1Deleted = Math.max(0, before - (await table.countRows(w)));
          if (l1Deleted > 0) this._noteDataModification();
        }
        if (this.profiles) {
          const table = this.profiles;
          await this._refreshTable(table);
          const before = await table.countRows(w);
          await this._withCommitRetry("clearMemoryContent(profiles)", () => table.delete(w));
          profilesDeleted = Math.max(0, before - (await table.countRows(w)));
          if (profilesDeleted > 0) this._publishClusterChange();
        }
      });
    } catch (err) {
      this.logger?.warn?.(`${TAG} clearMemoryContent failed: ${err instanceof Error ? err.message : String(err)}`);
    }
    return { l0Deleted, l1Deleted, profilesDeleted };
  }
}

// Type-only alias used in a few call sites for clarity.
export type LanceStore = LanceMemoryStore;
