import type { Table } from "@lancedb/lancedb";
import type { StoreLogger } from "../types.js";
import { ManagedTimer } from "../../../utils/managed-timer.js";

const TAG = "[lancedb-maintenance]";

/** One day in milliseconds, used to convert retention days to a cutoff Date. */
const DAY_MS = 86_400_000;
/** LanceDB official guideline for prune retention is 7 days; epoch 0 disables pruning. */
const EPOCH_CUTOFF_MS = 0;

export type LanceOptimizeTable = "L1" | "L0" | "profiles";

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
  /** Restrict to a subset of tables. Defaults to L1, L0 and profiles. */
  targets?: LanceOptimizeTable[];
}

export interface LanceOptimizeResult {
  optimizedTables: string[];
  failedTables: string[];
}

export interface LanceAutoOptimizeOptions {
  /** Enable automatic background maintenance. Defaults to true. */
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
  /** Backoff before retrying a failed or skipped maintenance run. Default 30_000 ms. */
  retryDelayMs?: number;
}

/**
 * Run LanceDB `optimize()` across the given tables, reporting per-table success
 * and failure without throwing so background maintenance never crashes writers.
 */
export async function optimizeLanceTables(
  tables: Array<[string, Table | undefined]>,
  options: LanceOptimizeOptions | undefined,
  retry: <T>(label: string, fn: () => Promise<T>) => Promise<T> = (_label, fn) => fn(),
  logger?: StoreLogger,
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
 * Automatic maintenance scheduler for LanceMemoryStore.
 *
 * Mirrors LanceDB Enterprise's separation of concerns on top of the Embedded
 * `optimize()` API:
 * - Write-threshold passes only fold indices and compact fragments, using an
 *   epoch cleanup cutoff so historical versions are never pruned.
 * - A low-frequency `ManagedTimer` pass covers low-write tenants and can opt into
 *   version pruning via `cleanupOlderThanDays`.
 * - Never overlaps with itself or with `reindexAll`, never blocks write hot paths,
 *   and re-arms work after transient failures.
 */
export class LanceAutoMaintenance {
  private readonly afterWrites: number;
  private readonly minIntervalMs: number;
  private readonly intervalMs: number;
  private readonly cleanupOlderThanDays?: number;
  private readonly retryDelayMs: number;
  private readonly timer: ManagedTimer;

  private started = false;
  private stopped = false;
  private inFlight = false;
  private lastRunStartedAt = 0;
  private baselineGen = 0;
  private lastCompletedGen = 0;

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
    this.timer = new ManagedTimer("lance-auto-optimize", () => this.stopped);
  }

  start(): void {
    if (this.started || this.stopped) return;
    this.started = true;
    this.baselineGen = this.deps.getWriteGeneration();
    this.lastCompletedGen = this.baselineGen;
    if (this.intervalMs > 0) this.armWakeUp(this.intervalMs, false);
    void this.runStartupCatchUp();
  }

  stop(): void {
    this.stopped = true;
    this.timer.cancel();
  }

  /** Called after each committed write; only schedules work in the background. */
  noteWrite(): void {
    if (this.stopped || !this.started || this.inFlight) return;
    if (this.deps.getWriteGeneration() - this.baselineGen < this.afterWrites) return;

    if (!this.deps.canRun() || this.deps.isReindexing()) {
      this.armWakeUp(this.retryDelayMs, true);
      return;
    }
    const remainingCooldown = this.remainingCooldownMs();
    if (remainingCooldown > 0) {
      this.armWakeUp(remainingCooldown, true);
      return;
    }
    void this.runPass("write-threshold", { indexFoldOnly: true, targets: ["L1", "L0"] });
  }

  private armWakeUp(delayMs: number, onlyAdvance: boolean): void {
    if (this.stopped) return;
    const cb = () => {
      if (this.stopped) return;
      if (this.intervalMs > 0) this.armWakeUp(this.intervalMs, false);
      void this.runTimerPass();
    };
    const ms = Math.max(0, delayMs);
    if (onlyAdvance) this.timer.tryAdvanceTo(Date.now() + ms, cb);
    else this.timer.schedule(ms, cb);
  }

  private remainingCooldownMs(): number {
    if (this.lastRunStartedAt <= 0 || this.minIntervalMs <= 0) return 0;
    const elapsed = Date.now() - this.lastRunStartedAt;
    return Math.max(0, this.minIntervalMs - elapsed);
  }

  private async runTimerPass(): Promise<void> {
    if (this.stopped || this.inFlight) return;
    if (!this.deps.canRun()) return;
    if (this.deps.isReindexing()) {
      this.armWakeUp(this.retryDelayMs, true);
      return;
    }
    // Skip idle passes: nothing was written since the last completed fold.
    if (this.deps.getWriteGeneration() === this.lastCompletedGen) return;

    const cooldown = this.remainingCooldownMs();
    if (cooldown > 0) {
      this.armWakeUp(cooldown, true);
      return;
    }
    await this.runPass(
      "interval",
      this.cleanupOlderThanDays !== undefined
        ? { cleanupOlderThanDays: this.cleanupOlderThanDays, targets: ["L1", "L0"] }
        : { indexFoldOnly: true, targets: ["L1", "L0"] },
    );
  }

  private async runStartupCatchUp(): Promise<void> {
    if (this.stopped || this.inFlight) return;
    if (!this.deps.canRun() || this.deps.isReindexing()) {
      this.armWakeUp(this.retryDelayMs, true);
      return;
    }
    try {
      let unindexed = 0;
      for (const [, table] of this.deps.getHotTables()) {
        if (!table) continue;
        const indices = await table.listIndices();
        const ftsIndices = indices.filter((i) => i.indexType.toLowerCase().includes("fts"));
        for (const idx of ftsIndices) {
          const stats = await table.indexStats(idx.name);
          unindexed += stats?.numUnindexedRows ?? 0;
        }
      }
      if (unindexed >= this.afterWrites) {
        await this.runPass("startup-catch-up", { indexFoldOnly: true, targets: ["L1", "L0"] });
      }
    } catch (err) {
      // indexStats is best-effort; normal threshold/timer triggers still cover it.
      this.deps.logger?.debug?.(
        `${TAG} startup unindexed-row check skipped: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  }

  private async runPass(reason: string, options: LanceOptimizeOptions): Promise<void> {
    if (this.stopped || this.inFlight) return;
    this.inFlight = true;
    const prevBaseline = this.baselineGen;
    const startGen = this.deps.getWriteGeneration();
    this.baselineGen = startGen;
    this.lastRunStartedAt = Date.now();

    try {
      const res = await this.deps.runOptimize(options);
      if (res.failedTables.length === 0) {
        this.lastCompletedGen = startGen;
        this.deps.logger?.debug?.(
          `${TAG} background maintenance completed (reason=${reason}, tables=${res.optimizedTables.join(",")})`,
        );
      } else {
        // Re-arm unfulfilled write ops (the finally block schedules the retry).
        this.baselineGen = prevBaseline;
        this.deps.logger?.warn?.(
          `${TAG} background maintenance incomplete (reason=${reason}, failed=${res.failedTables.join(",")}); will retry`,
        );
      }
    } catch (err) {
      this.baselineGen = prevBaseline;
      this.deps.logger?.warn?.(
        `${TAG} background maintenance failed (reason=${reason}): ${err instanceof Error ? err.message : String(err)}`,
      );
    } finally {
      this.inFlight = false;
      // Cover writes that landed while this pass was running, failed work, or
      // work deferred during reindex — even when the periodic timer is disabled.
      if (!this.stopped && this.deps.getWriteGeneration() !== this.lastCompletedGen) {
        this.armWakeUp(Math.max(this.retryDelayMs, this.remainingCooldownMs()), true);
      }
    }
  }
}
