import type { Table } from "@lancedb/lancedb";
import type { LanceDbConfig } from "../../../config.js";
import type { StoreLogger } from "../types.js";
import { ManagedTimer } from "../../../utils/managed-timer.js";

const TAG = "[lancedb-maintenance]";

/** One day in milliseconds, used to convert retention days to a cutoff Date. */
const DAY_MS = 86_400_000;
/** Epoch (1970-01-01) cutoff: no existing version is older than it → prune is a no-op. */
const EPOCH_CUTOFF_MS = 0;

export type LanceOptimizeTable = "L1" | "L0" | "profiles" | "meta";

export interface LanceOptimizeOptions {
  /**
   * Run compaction + incremental index fold ONLY and never prune old versions:
   * passes `cleanupOlderThan = new Date(0)` (1970 epoch) so no existing version
   * is older than the cutoff and the prune step is a no-op.
   */
  indexFoldOnly?: boolean;
  /**
   * Prune untagged, non-latest versions older than this many days (ignored when
   * `indexFoldOnly` is true).
   *
   * NOTE: `0` means "older than right now", which prunes ALL untagged non-latest
   * versions immediately. To skip pruning entirely, use `indexFoldOnly: true`.
   */
  cleanupOlderThanDays?: number;
  /** Restrict to a subset of tables. Defaults to L1, L0, profiles and meta. */
  targets?: LanceOptimizeTable[];
}

export interface LanceOptimizeResult {
  optimizedTables: string[];
  failedTables: string[];
  /** True when skipped (e.g. another cluster node holds the global maintenance lock or Redis is unreachable). */
  skipped?: boolean;
  /** Why maintenance was skipped: "contention" (another node holds lock) vs "redis-error" (Redis unavailable). */
  skippedReason?: "contention" | "redis-error";
}

export interface LanceAutoOptimizeOptions {
  /** Enable automatic background maintenance. Defaults to true (single-process). */
  enabled?: boolean;
  /**
   * Committed L0/L1 write transactions between automatic write-threshold index
   * folds. Default 50 (LanceDB SDK guideline is >20 data modification operations).
   */
  afterWrites?: number;
  /** Minimum spacing between starting two automatic runs. Default 60_000 ms. */
  minIntervalMs?: number;
  /** Periodic fallback timer interval for low-write tenants. Default 6h; <=0 disables. */
  intervalMs?: number;
  /**
   * Optional version retention applied ONLY to periodic timer passes (never to
   * write-threshold folds). Omitted by default → auto maintenance never prunes.
   */
  cleanupOlderThanDays?: number;
  /** Backoff before retrying a failed maintenance run. Default 30_000 ms. */
  retryDelayMs?: number;
}

/** Map `memory.lancedb` YAML config fields to LanceMemoryStore autoOptimize options. */
export function resolveLanceAutoOptimize(cfg?: LanceDbConfig): LanceAutoOptimizeOptions | undefined {
  if (!cfg) return undefined;
  const out: LanceAutoOptimizeOptions = {};
  if (cfg.autoOptimize !== undefined) out.enabled = cfg.autoOptimize;
  if (cfg.optimizeAfterWrites !== undefined) out.afterWrites = cfg.optimizeAfterWrites;
  if (cfg.optimizeIntervalMs !== undefined) out.intervalMs = cfg.optimizeIntervalMs;
  if (cfg.optimizeCleanupOlderThanDays !== undefined) out.cleanupOlderThanDays = cfg.optimizeCleanupOlderThanDays;
  return Object.keys(out).length > 0 ? out : undefined;
}

/**
 * Run LanceDB `optimize()` across the given tables with commit-conflict retry,
 * reporting per-table success/failure without throwing.
 */
export async function optimizeLanceTables(
  tables: Array<[string, Table | undefined]>,
  options: LanceOptimizeOptions | undefined,
  retry: <T>(label: string, fn: () => Promise<T>) => Promise<T> = (_label, fn) => fn(),
  logger?: StoreLogger,
  shouldContinue?: () => boolean,
): Promise<LanceOptimizeResult> {
  const optimizedTables: string[] = [];
  const failedTables: string[] = [];

  let optArg: { cleanupOlderThan: Date } | undefined;
  if (options?.indexFoldOnly) {
    optArg = { cleanupOlderThan: new Date(EPOCH_CUTOFF_MS) };
  } else if (options?.cleanupOlderThanDays !== undefined && options.cleanupOlderThanDays >= 0) {
    optArg = { cleanupOlderThan: new Date(Date.now() - options.cleanupOlderThanDays * DAY_MS) };
  }

  for (const [name, table] of tables) {
    if (shouldContinue && !shouldContinue()) break;
    if (!table) continue;
    try {
      await retry(`optimize(${name})`, () =>
        optArg ? table.optimize(optArg) : table.optimize(),
      );
      optimizedTables.push(name);
    } catch (err) {
      failedTables.push(name);
      logger?.warn?.(
        `${TAG} optimize failed for ${name}: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  }

  return { optimizedTables, failedTables };
}

export interface LanceAutoMaintenanceDeps {
  config?: LanceAutoOptimizeOptions;
  logger?: StoreLogger;
  getWriteGeneration: () => number;
  canRun: () => boolean;
  isReindexing: () => boolean;
  runOptimize: (options: LanceOptimizeOptions) => Promise<LanceOptimizeResult>;
  getHotTables: () => Array<[string, Table | undefined]>;
}

/**
 * Single-process automatic maintenance scheduler for LanceMemoryStore.
 *
 * Safe for BOTH local-disk LanceDB and single-node S3/object-storage LanceDB:
 * because only one process writes to the dataset, an in-process timer + write
 * counter needs no distributed lock.
 *
 * - Write-threshold passes only fold indices & compact L1/L0 fragments, using an
 *   epoch cleanup cutoff so historical versions are never pruned.
 * - A low-frequency `ManagedTimer` pass covers low-write tenants and only prunes
 *   when `cleanupOlderThanDays` (>=1) is explicitly configured.
 * - Never overlaps with itself or `reindexAll`, never blocks write hot paths,
 *   and re-arms unfulfilled work after failures or mid-pass writes.
 */
export class LanceAutoMaintenance {
  private readonly afterWrites: number;
  private readonly minIntervalMs: number;
  private readonly intervalMs: number;
  private readonly cleanupOlderThanDays?: number;
  private readonly retryDelayMs: number;
  /** Retries ONLY non-periodic work (startup catch-up + write-threshold folds); never prunes. */
  private readonly retryTimer: ManagedTimer;
  /** Periodic fallback timer; the ONLY timer allowed to pass cleanupOlderThanDays. */
  private readonly intervalTimer: ManagedTimer;

  private started = false;
  private stopped = false;
  private inFlight = false;
  private drainingRetries = false;
  private lastRunStartedAt = 0;
  private baselineGen = 0;
  private lastCompletedGen = 0;
  private lastPrunedGen = 0;
  private hasUnprunedFoldVersions = false;

  // Explicit pending tasks — never inferred solely from writeGeneration.
  private startupPending = false;
  private startupNextAttemptAt = 0;
  private startupBackoffStep = 0;
  private writePending = false;
  private writeNextAttemptAt = 0;
  private writeBackoffStep = 0;

  private currentPass: Promise<void> | null = null;
  /** In-flight startup listIndices/indexStats scan; absent currentPass until a pass starts. */
  private startupCheck: Promise<void> | null = null;

  constructor(private readonly deps: LanceAutoMaintenanceDeps) {
    const cfg = deps.config ?? {};
    this.afterWrites = Math.max(1, Math.floor(cfg.afterWrites ?? 50));
    this.minIntervalMs = Math.max(0, cfg.minIntervalMs ?? 60_000);
    this.intervalMs = cfg.intervalMs ?? 6 * 60 * 60 * 1000;
    this.cleanupOlderThanDays =
      cfg.cleanupOlderThanDays !== undefined && cfg.cleanupOlderThanDays >= 1
        ? cfg.cleanupOlderThanDays
        : undefined;
    this.retryDelayMs = Math.max(10, cfg.retryDelayMs ?? 30_000);
    this.retryTimer = new ManagedTimer("lance-auto-optimize-retry", () => this.stopped);
    this.intervalTimer = new ManagedTimer("lance-auto-optimize-interval", () => this.stopped);
  }

  start(): void {
    if (this.started || this.stopped) return;
    this.started = true;
    this.baselineGen = this.deps.getWriteGeneration();
    this.lastCompletedGen = this.baselineGen;
    this.lastPrunedGen = this.baselineGen;
    this.hasUnprunedFoldVersions = false;
    this.startupPending = true;
    this.startupNextAttemptAt = Date.now();
    this.armIntervalTimer();
    this.launchRetryDrain();
  }

  stop(): void {
    this.stopped = true;
    this.retryTimer.cancel();
    this.intervalTimer.cancel();
  }

  /** Resolves once no automatic pass or startup scan is still executing. */
  async waitForIdle(): Promise<void> {
    while (this.currentPass || this.startupCheck) {
      await Promise.allSettled([this.currentPass, this.startupCheck]);
    }
  }

  /** Wake deferred work immediately when reindex state changes (e.g. pendingReindex cleared). */
  notifyReindexSettled(): void {
    if (this.stopped || !this.started) return;
    const now = Date.now();
    if (this.startupPending) this.startupNextAttemptAt = Math.min(this.startupNextAttemptAt, now);
    if (this.writePending) this.writeNextAttemptAt = Math.min(this.writeNextAttemptAt, now);
    this.scheduleRetryWakeUp();
    this.launchRetryDrain();
  }

  /** Called after each committed write; only schedules work in the background. */
  noteWrite(): void {
    if (this.stopped || !this.started || this.inFlight) return;
    if (this.writePending) {
      this.scheduleRetryWakeUp();
      this.launchRetryDrain();
      return;
    }
    if (this.deps.getWriteGeneration() - this.baselineGen < this.afterWrites) return;

    this.writePending = true;
    this.writeBackoffStep = 0;
    this.writeNextAttemptAt = this.computeInitialWriteAttemptAt();
    this.scheduleRetryWakeUp();
    this.launchRetryDrain();
  }

  private computeInitialWriteAttemptAt(): number {
    if (!this.deps.canRun() || this.deps.isReindexing()) {
      return Date.now() + this.retryDelayMs;
    }
    return Date.now() + this.remainingCooldownMs();
  }

  /** Exponential backoff (base retryDelayMs, up to 32x, capped at 5 min). */
  private backoffDelay(step: number): number {
    const exp = Math.min(Math.max(0, step - 1), 5);
    return Math.min(this.retryDelayMs * 2 ** exp, Math.max(this.retryDelayMs, 5 * 60_000));
  }

  private armIntervalTimer(): void {
    if (this.stopped || this.intervalMs <= 0) return;
    this.intervalTimer.schedule(this.intervalMs, () => {
      if (this.stopped) return;
      this.armIntervalTimer();
      void this.runIntervalPass();
    });
  }

  private scheduleRetryWakeUp(): void {
    if (this.stopped || !this.started) return;
    const due: number[] = [];
    if (this.startupPending) due.push(this.startupNextAttemptAt);
    if (this.writePending) due.push(this.writeNextAttemptAt);
    if (due.length === 0) {
      this.retryTimer.cancel();
      return;
    }
    const nextAt = Math.max(Date.now(), Math.min(...due));
    this.retryTimer.tryAdvanceTo(nextAt, () => {
      this.launchRetryDrain();
    });
  }

  private remainingCooldownMs(): number {
    if (this.lastRunStartedAt <= 0 || this.minIntervalMs <= 0) return 0;
    const elapsed = Date.now() - this.lastRunStartedAt;
    return Math.max(0, this.minIntervalMs - elapsed);
  }

  /** Periodic fallback pass — the only pass that may prune via cleanupOlderThanDays. */
  private async runIntervalPass(): Promise<void> {
    if (this.stopped || this.inFlight) return;
    if (!this.deps.canRun() || this.deps.isReindexing()) return;
    // Skip idle passes:
    // - without retention configured, skip when nothing was written since the last fold;
    // - with retention configured, still run if writes OR fold-only passes created
    //   unpruned versions since the last completed prune pass.
    const currentGen = this.deps.getWriteGeneration();
    if (this.cleanupOlderThanDays !== undefined) {
      if (currentGen === this.lastPrunedGen && !this.hasUnprunedFoldVersions) return;
    } else if (currentGen === this.lastCompletedGen) {
      return;
    }
    // A recent pass already compacted/folded the tables; next tick can handle retention.
    if (this.remainingCooldownMs() > 0) return;

    await this.runPass(
      "interval",
      this.cleanupOlderThanDays !== undefined
        ? { cleanupOlderThanDays: this.cleanupOlderThanDays, targets: ["L1", "L0"] }
        : { indexFoldOnly: true, targets: ["L1", "L0"] },
    );
  }

  private async runDueRetries(): Promise<void> {
    if (this.stopped || !this.started || this.drainingRetries) return;
    this.drainingRetries = true;
    try {
      while (!this.stopped && !this.inFlight) {
        const now = Date.now();
        if (this.startupPending && this.startupNextAttemptAt <= now) {
          await this.runStartupCatchUpAttempt();
          continue;
        }
        if (this.writePending && this.writeNextAttemptAt <= now) {
          if (!this.deps.canRun() || this.deps.isReindexing()) {
            // Keep retrying with backoff (no log spam, never prunes, survives stop()).
            this.writeBackoffStep += 1;
            this.writeNextAttemptAt = Date.now() + this.backoffDelay(this.writeBackoffStep);
            continue;
          }
          const cooldown = this.remainingCooldownMs();
          if (cooldown > 0) {
            this.writeNextAttemptAt = Date.now() + cooldown;
            continue;
          }
          this.writePending = false;
          const ok = await this.runPass("write-threshold", { indexFoldOnly: true, targets: ["L1", "L0"] });
          if (ok) {
            this.writeBackoffStep = 0;
          } else if (!this.stopped) {
            this.writePending = true;
            this.writeBackoffStep += 1;
            this.writeNextAttemptAt = Date.now() + this.backoffDelay(this.writeBackoffStep);
          }
          continue;
        }
        break;
      }
    } finally {
      this.drainingRetries = false;
      this.scheduleRetryWakeUp();
    }
  }

  private launchRetryDrain(): void {
    void this.runDueRetries().catch((err) => {
      this.deps.logger?.warn?.(
        `${TAG} background maintenance retry loop failed: ${err instanceof Error ? err.message : String(err)}`,
      );
    });
  }

  private runStartupCatchUpAttempt(): Promise<void> {
    if (this.startupCheck) return this.startupCheck;
    const check = this.performStartupCatchUpAttempt().finally(() => {
      if (this.startupCheck === check) this.startupCheck = null;
    });
    this.startupCheck = check;
    return check;
  }

  private async performStartupCatchUpAttempt(): Promise<void> {
    if (this.stopped) return;
    if (!this.deps.canRun() || this.deps.isReindexing()) {
      this.startupBackoffStep += 1;
      this.startupNextAttemptAt = Date.now() + this.backoffDelay(this.startupBackoffStep);
      return;
    }
    try {
      let unindexed = 0;
      for (const [, table] of this.deps.getHotTables()) {
        if (this.stopped) return;
        if (!table) continue;
        const indices = await table.listIndices();
        if (this.stopped) return;
        const ftsIndices = indices.filter((i) =>
          ["fts", "inverted"].includes((i.indexType ?? "").toLowerCase()),
        );
        for (const idx of ftsIndices) {
          const stats = await table.indexStats(idx.name);
          if (this.stopped) return;
          unindexed += stats?.numUnindexedRows ?? 0;
        }
      }
      if (this.stopped) return;
      if (unindexed < this.afterWrites) {
        this.startupPending = false;
        this.startupBackoffStep = 0;
        return;
      }
      const ok = await this.runPass("startup-catch-up", { indexFoldOnly: true, targets: ["L1", "L0"] });
      if (ok) {
        this.startupPending = false;
        this.startupBackoffStep = 0;
      } else {
        this.startupBackoffStep += 1;
        this.startupNextAttemptAt = Date.now() + this.backoffDelay(this.startupBackoffStep);
      }
    } catch (err) {
      if (this.stopped) return;
      // Transient indexStats failures retry with backoff instead of being lost.
      this.deps.logger?.debug?.(
        `${TAG} startup unindexed-row check deferred: ${err instanceof Error ? err.message : String(err)}`,
      );
      this.startupBackoffStep += 1;
      this.startupNextAttemptAt = Date.now() + this.backoffDelay(this.startupBackoffStep);
    }
  }

  private runPass(reason: string, options: LanceOptimizeOptions): Promise<boolean> {
    if (this.stopped || this.inFlight) return Promise.resolve(false);
    this.inFlight = true;
    const prevBaseline = this.baselineGen;
    const startGen = this.deps.getWriteGeneration();
    this.baselineGen = startGen;
    this.lastRunStartedAt = Date.now();

    const task = (async (): Promise<boolean> => {
      try {
        const res = await this.deps.runOptimize(options);
        if (this.stopped) return false;
        if (res.skipped && res.skippedReason === "redis-error") {
          // Redis outage prevented acquiring the global maintenance lock: no node
          // ran maintenance, so keep the work pending for backoff retry once Redis recovers.
          this.baselineGen = prevBaseline;
          this.deps.logger?.warn?.(
            `${TAG} background maintenance deferred (reason=${reason}, redis unavailable); will retry`,
          );
          return false;
        }
        if (res.skipped || res.failedTables.length === 0) {
          this.lastCompletedGen = startGen;
          if (!res.skipped) {
            if (!options.indexFoldOnly && options.cleanupOlderThanDays !== undefined) {
              this.lastPrunedGen = startGen;
              this.hasUnprunedFoldVersions = false;
            } else {
              this.hasUnprunedFoldVersions = true;
            }
          }
          this.deps.logger?.debug?.(
            `${TAG} background maintenance completed (reason=${reason}, tables=${res.optimizedTables.join(",")})`,
          );
          return true;
        }
        this.baselineGen = prevBaseline;
        this.deps.logger?.warn?.(
          `${TAG} background maintenance incomplete (reason=${reason}, failed=${res.failedTables.join(",")}); will retry`,
        );
        return false;
      } catch (err) {
        this.baselineGen = prevBaseline;
        this.deps.logger?.warn?.(
          `${TAG} background maintenance failed (reason=${reason}): ${err instanceof Error ? err.message : String(err)}`,
        );
        return false;
      }
    })();

    const tracked = task.then((ok) => {
      this.inFlight = false;
      this.currentPass = null;
      // Cover bursts of >= afterWrites that landed while this pass was running
      // (since noteWrite skips while inFlight) without firing full passes for
      // single tail writes. Follow-up folds never prune. Never runs after stop().
      if (
        ok &&
        !this.stopped &&
        this.deps.getWriteGeneration() - this.baselineGen >= this.afterWrites
      ) {
        const dueAt = Date.now() + Math.max(this.retryDelayMs, this.remainingCooldownMs());
        this.writeNextAttemptAt = this.writePending
          ? Math.min(this.writeNextAttemptAt, dueAt)
          : dueAt;
        this.writePending = true;
        this.scheduleRetryWakeUp();
      }
      return ok;
    });
    this.currentPass = tracked.then(() => undefined);
    return tracked;
  }
}
