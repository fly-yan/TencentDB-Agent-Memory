import fs from "node:fs";
import path from "node:path";
import type { StoreLogger } from "../types.js";

const TAG = "[lancedb-store]";
const META_FILE = "embedding_meta.json";

/** Persisted description of the embedding space used for this dataset. */
export interface LanceEmbeddingMeta {
  provider?: string;
  model?: string;
  dimensions: number;
  pendingReindex?: boolean;
  pendingReason?: string;
}

/**
 * Reads/writes the local embedding metadata file (`embedding_meta.json`).
 *
 * Separated from LanceMemoryStore so embedding-space reconciliation and the
 * `pendingReindex` flag transitions live in one place. In-memory cache mirrors
 * the last persisted payload for cheap synchronous `hasPendingReindex()` checks.
 */
export class LanceEmbeddingMetaStore {
  private readonly uri: string;
  private readonly logger?: StoreLogger;
  private cached: LanceEmbeddingMeta | null = null;

  constructor(opts: { uri: string; logger?: StoreLogger }) {
    this.uri = opts.uri;
    this.logger = opts.logger;
  }

  /** Forget the in-memory snapshot (close / failed init). */
  reset(): void {
    this.cached = null;
  }

  private _path(): string {
    return path.join(this.uri, META_FILE);
  }

  private _readDisk(): LanceEmbeddingMeta | null {
    try {
      const raw = fs.readFileSync(this._path(), "utf8");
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

  async read(): Promise<LanceEmbeddingMeta | null> {
    const parsed = this._readDisk();
    this.cached = parsed;
    return parsed;
  }

  async write(meta: LanceEmbeddingMeta): Promise<void> {
    try {
      fs.writeFileSync(this._path(), JSON.stringify(meta), "utf8");
      this.cached = { ...meta };
    } catch (err) {
      this.logger?.warn?.(
        `${TAG} failed to persist embedding metadata: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  }

  hasPending(): boolean {
    if (this.cached !== null) return this.cached.pendingReindex === true;
    return this._readDisk()?.pendingReindex === true;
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
