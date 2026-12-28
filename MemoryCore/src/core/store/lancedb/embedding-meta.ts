import fs from "node:fs";
import path from "node:path";
import type { Table } from "@lancedb/lancedb";
import type { StoreLogger } from "../types.js";

const TAG = "[lancedb-store]";
const META_FILE = "embedding_meta.json";
export const EMBEDDING_META_TABLE = "_memory_meta";
const EMBEDDING_META_KEY = "embedding";

/** Persisted description of the embedding space used for this dataset. */
export interface LanceEmbeddingMeta {
  provider?: string;
  model?: string;
  dimensions: number;
  pendingReindex?: boolean;
  pendingReason?: string;
}

/** Parse the JSON payload stored in `_memory_meta` / `embedding_meta.json`. */
export function parseLanceEmbeddingMeta(raw: string): LanceEmbeddingMeta | null {
  try {
    const parsed = JSON.parse(raw) as Partial<LanceEmbeddingMeta> | null;
    if (!parsed || typeof parsed.dimensions !== "number") return null;
    return {
      provider: typeof parsed.provider === "string" ? parsed.provider : undefined,
      model: typeof parsed.model === "string" ? parsed.model : undefined,
      dimensions: parsed.dimensions,
      pendingReindex: parsed.pendingReindex === true ? true : undefined,
      pendingReason: typeof parsed.pendingReason === "string" ? parsed.pendingReason : undefined,
    };
  } catch {
    return null;
  }
}

export interface LanceEmbeddingMetaStoreOptions {
  uri: string;
  isRemote: boolean;
  logger?: StoreLogger;
  /** The `_memory_meta` table, once initialized. */
  getTable: () => Table | undefined;
  /** Refresh the table handle before reading so stale remote snapshots cannot look empty. */
  refreshTable?: () => Promise<void>;
  /** Retry transient LanceDB commit conflicts around metadata writes. */
  retry: <T>(label: string, fn: () => Promise<T>) => Promise<T>;
}

/**
 * Reads/writes the embedding metadata.
 *
 * The canonical store is the `_memory_meta` table so object-storage datasets
 * keep their metadata without a local filesystem. Local datasets also mirror
 * the payload to `embedding_meta.json` for backwards compatibility, and read
 * it as a legacy fallback when the table has no entry yet.
 */
export class LanceEmbeddingMetaStore {
  private readonly uri: string;
  private readonly isRemote: boolean;
  private readonly logger?: StoreLogger;
  private readonly getTable: () => Table | undefined;
  private readonly refreshTable?: () => Promise<void>;
  private readonly retry: <T>(label: string, fn: () => Promise<T>) => Promise<T>;
  private cached: LanceEmbeddingMeta | null = null;

  constructor(opts: LanceEmbeddingMetaStoreOptions) {
    this.uri = opts.uri;
    this.isRemote = opts.isRemote;
    this.logger = opts.logger;
    this.getTable = opts.getTable;
    this.refreshTable = opts.refreshTable;
    this.retry = opts.retry;
  }

  /** Forget the in-memory snapshot (close / failed init). */
  reset(): void {
    this.cached = null;
  }

  private _path(): string {
    return path.join(this.uri, META_FILE);
  }

  private _readLocalFile(): LanceEmbeddingMeta | null {
    try {
      return parseLanceEmbeddingMeta(fs.readFileSync(this._path(), "utf8"));
    } catch {
      return null;
    }
  }

  async read(): Promise<LanceEmbeddingMeta | null> {
    const table = this.getTable();
    if (table) {
      try {
        await this.refreshTable?.();
        const rows = await table
          .query()
          .where(`key = '${EMBEDDING_META_KEY}'`)
          .limit(1)
          .toArray();
        if (rows.length > 0) {
          const payload = rows[0].payload;
          const parsed = parseLanceEmbeddingMeta(typeof payload === "string" ? payload : "");
          if (!parsed) {
            const message = `${TAG} embedding metadata row is invalid; refusing to treat it as a legacy dataset`;
            this.logger?.warn?.(message);
            throw new Error(message);
          }
          this.cached = parsed;
          return parsed;
        }
      } catch (err) {
        this.logger?.warn?.(
          `${TAG} failed to read embedding metadata table: ${err instanceof Error ? err.message : String(err)}`,
        );
        // Returning null here would enter the "legacy dataset without metadata"
        // path and migrate/drop the vector column. Surface storage failures instead.
        throw err;
      }
    }
    // Backward compatibility: migrate legacy local embedding_meta.json into `_memory_meta`.
    if (!this.isRemote) {
      const legacy = this._readLocalFile();
      if (legacy) {
        this.cached = legacy;
        return legacy;
      }
    }
    this.cached = null;
    return null;
  }

  async write(meta: LanceEmbeddingMeta): Promise<void> {
    const serialized = JSON.stringify(meta);
    const table = this.getTable();
    let tablePersisted = false;

    if (table) {
      try {
        await this.retry("_writeEmbeddingMeta", () =>
          table
            .mergeInsert("key")
            .whenMatchedUpdateAll()
            .whenNotMatchedInsertAll()
            .execute([{ key: EMBEDDING_META_KEY, payload: serialized }]),
        );
        tablePersisted = true;
      } catch (err) {
        this.logger?.warn?.(
          `${TAG} failed to persist embedding metadata to table: ${err instanceof Error ? err.message : String(err)}`,
        );
        if (this.isRemote) {
          throw err;
        }
      }
    } else if (this.isRemote) {
      throw new Error(`${TAG} embedding metadata table is not initialized`);
    }

    let localPersisted = false;
    // Keep local JSON mirror for backward compatibility with existing local tooling/tests.
    if (!this.isRemote) {
      try {
        fs.writeFileSync(this._path(), serialized, "utf8");
        localPersisted = true;
      } catch (err) {
        this.logger?.warn?.(
          `${TAG} failed to persist embedding metadata: ${err instanceof Error ? err.message : String(err)}`,
        );
      }
    }

    // Update in-memory cache only after persistence succeeds so memory never diverges from storage.
    if (tablePersisted || localPersisted) {
      this.cached = { ...meta };
    }
  }

  hasPending(): boolean {
    if (this.cached !== null) return this.cached.pendingReindex === true;
    return !this.isRemote && this._readLocalFile()?.pendingReindex === true;
  }

  async clearPending(): Promise<void> {
    const saved = await this.read();
    if (!saved?.pendingReindex) return;
    await this.write({
      ...(saved.provider !== undefined ? { provider: saved.provider } : {}),
      ...(saved.model !== undefined ? { model: saved.model } : {}),
      dimensions: saved.dimensions,
    });
  }

  /** Persist a pending reindex left behind by a pass that raced with a write. */
  async markPending(reason: string, dimensions: number): Promise<void> {
    const saved = await this.read();
    await this.write({
      ...(saved?.provider !== undefined ? { provider: saved.provider } : {}),
      ...(saved?.model !== undefined ? { model: saved.model } : {}),
      dimensions,
      pendingReindex: true,
      pendingReason: reason,
    });
  }
}
