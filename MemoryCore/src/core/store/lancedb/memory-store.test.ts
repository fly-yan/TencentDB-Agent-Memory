/**
 * LanceDB store tests: the shared IMemoryStore contract suite plus a few
 * LanceDB-specific assertions (vector search + isolation post-filter).
 */
import { describe, it, expect, afterEach, vi } from "vitest";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import * as lance from "@lancedb/lancedb";
import { DEFAULT_REMOTE_READ_CONSISTENCY_INTERVAL_MS, LanceMemoryStore, isRetryableCommitConflict } from "./memory-store.js";
import type { LanceRedisCoordinator, RedisLikeClient } from "./redis-coordination.js";
import {
  isRemoteLanceUri,
  joinLanceUri,
  resolveLanceConnectionConfig,
  sanitizeLanceUri,
} from "./uri.js";
import { buildStoreInfo, diffStoreBinding } from "../../../utils/manifest.js";
import { runMemoryStoreContract } from "../__contract__/memory-store.contract.js";
import { ProfileRowStorageBackend } from "../../storage/profile-row-backend.js";
import { parseConfig } from "../../../config.js";
import { createStoreBundle } from "../factory.js";
import { StorePool } from "../store-pool.js";
import { VectorStore } from "../sqlite/memory-store.js";
import type { IMemoryStore } from "../types.js";

const tempDirs: string[] = [];
function freshDir(): string {
  const d = fs.mkdtempSync(path.join(os.tmpdir(), "lance-store-test-"));
  tempDirs.push(d);
  return d;
}
afterEach(() => {
  while (tempDirs.length) {
    const d = tempDirs.pop()!;
    try { fs.rmSync(d, { recursive: true, force: true }); } catch { /* ignore */ }
  }
});


const l1 = (id: string, updatedAt: string, extra: Record<string, string> = {}) => ({
  id, content: id, type: "persona" as const, priority: 50, scene_name: "",
  source_message_ids: [], metadata: {}, timestamps: [updatedAt], createdAt: updatedAt, updatedAt,
  sessionKey: "sk", sessionId: id, ...extra,
});
const l0 = (id: string, recordedAt: string, timestamp: number, extra: Record<string, string> = {}) => ({
  id, sessionKey: "sk", sessionId: id, role: "user", messageText: id, recordedAt, timestamp, ...extra,
});

runMemoryStoreContract({
  backend: "lancedb",
  createStore: async (): Promise<IMemoryStore> => {
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 8 });
    await store.init();
    return store;
  },
  disposeStore: async (store) => store.close(),
});

describe("LanceMemoryStore vector search + isolation", () => {
  const now = () => new Date().toISOString();

  it("vector search returns cosine-ranked results and honours isolation", async () => {
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 3 });
    await store.init();
    const ts = now();
    const rec = (id: string, team: string, vec: number[]) => ({
      id, content: id, type: "persona" as const, priority: 50, scene_name: "",
      source_message_ids: [], metadata: {}, timestamps: [ts], createdAt: ts, updatedAt: ts,
      sessionKey: "sk", sessionId: "sid", teamId: team, agentId: "agent", userId: "u",
    });
    await store.upsertL1(rec("a", "team-a", [1, 0, 0]), new Float32Array([1, 0, 0]));
    await store.upsertL1(rec("b", "team-b", [1, 0, 0]), new Float32Array([1, 0, 0]));

    const all = await store.searchL1Vector(new Float32Array([1, 0, 0]), 10);
    expect(all.map((r) => r.record_id).sort()).toEqual(["a", "b"]);
    expect(all[0].score).toBeGreaterThan(0.9);

    const scoped = await store.searchL1Vector(new Float32Array([1, 0, 0]), 10, undefined, { teamId: "team-a" });
    expect(scoped.map((r) => r.record_id)).toEqual(["a"]);
    store.close();
  });

  it("supports deferred L0 embedding updates", async () => {
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 3 });
    await store.init();
    const ts = now();
    await store.upsertL0({
      id: "l0", sessionKey: "sk", sessionId: "sid", role: "user",
      messageText: "hello", recordedAt: ts, timestamp: Date.now(),
    });
    expect((await store.searchL0Vector(new Float32Array([1, 0, 0]), 5)).length).toBe(0);
    await store.updateL0Embedding!("l0", new Float32Array([1, 0, 0]));
    const hits = await store.searchL0Vector(new Float32Array([1, 0, 0]), 5);
    expect(hits.map((r) => r.record_id)).toEqual(["l0"]);
    store.close();
  });

  it("reindexAll preserves rows and refreshes vectors", async () => {
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 3 });
    await store.init();
    const ts = now();
    await store.upsertL1({
      id: "l1", content: "keep me", type: "persona", priority: 50, scene_name: "",
      source_message_ids: [], metadata: {}, timestamps: [ts], createdAt: ts, updatedAt: ts,
      sessionKey: "sk", sessionId: "sid",
    });
    const result = await store.reindexAll(async () => new Float32Array([0, 1, 0]));
    expect(result.l1Count).toBe(1);
    expect((await store.queryL1Records()).map((r) => r.record_id)).toEqual(["l1"]);
    expect((await store.searchL1Vector(new Float32Array([0, 1, 0]), 5)).map((r) => r.record_id)).toEqual(["l1"]);
    store.close();
  });
});

describe("LanceDB S3 / MinIO URI & metadata helpers", () => {
  it("detects remote URIs and joins segments without mangling s3:// scheme", () => {
    expect(isRemoteLanceUri("s3://my-bucket/agent-memory")).toBe(true);
    expect(isRemoteLanceUri("S3://my-bucket/prefix")).toBe(true);
    expect(isRemoteLanceUri("/tmp/lance")).toBe(false);
    expect(joinLanceUri("s3://my-bucket/agent-memory/", "instances", "svc-1"))
      .toBe("s3://my-bucket/agent-memory/instances/svc-1");
    expect(joinLanceUri("/tmp/data", "instances", "svc-1"))
      .toBe(path.join("/tmp/data", "instances", "svc-1"));
    expect(sanitizeLanceUri("s3://ak:sk@bucket/prefix")).toBe("s3://***@bucket/prefix");
  });

  it("merges env + YAML storageOptions, strips blanks, and never leaks secrets into manifest", () => {
    const resolved = resolveLanceConnectionConfig(
      {
        uri: "s3://lake/memory",
        storageOptions: {
          endpoint: "http://minio:9000",
          allow_http: "true",
          virtual_hosted_style_request: "false",
          access_key_id: "",
        },
        readConsistencyIntervalMs: 5000,
      },
      {
        uri: "",
        endpoint: "",
        region: "us-east-1",
        accessKeyId: "",
        secretAccessKey: "",
        sessionToken: "",
        allowHttp: "",
        virtualHostedStyle: "",
      },
    );
    expect(resolved.baseUri).toBe("s3://lake/memory");
    expect(resolved.storageOptions).toEqual({
      region: "us-east-1",
      endpoint: "http://minio:9000",
      allow_http: "true",
      virtual_hosted_style_request: "false",
    });
    expect(resolved.storageOptions?.access_key_id).toBeUndefined();
    expect(resolved.safeEndpoint).toBe("http://minio:9000");

    const infoA = buildStoreInfo({
      type: "lancedb",
      lancedbUri: "s3://lake/memory",
      lancedbEndpoint: "http://minio:9000",
    });
    const infoB = buildStoreInfo({
      type: "lancedb",
      lancedbUri: "s3://lake/other",
      lancedbEndpoint: "http://minio:9000",
    });
    expect(JSON.stringify(infoA)).not.toContain("secret");
    expect(diffStoreBinding(infoA, infoB)).toContain(
      "lancedb uri changed: s3://lake/memory → s3://lake/other",
    );
  });

  it("persists embedding metadata in the _memory_meta table even if local JSON is absent", async () => {
    const dir = freshDir();
    const s1 = new LanceMemoryStore({ uri: dir, dimensions: 4 });
    await s1.init({ provider: "openai", model: "m1" });
    await s1.upsertL1(
      l1("r1", "2026-01-01T00:00:00Z", { content: "meta table persistence test" }),
      new Float32Array([1, 0, 0, 0]),
    );
    s1.close();

    // Remove the local JSON mirror to simulate an object-storage environment
    // where only LanceDB tables exist.
    fs.rmSync(path.join(dir, "embedding_meta.json"), { force: true });

    const s2 = new LanceMemoryStore({ uri: dir, dimensions: 4 });
    const res = await s2.init({ provider: "openai", model: "m1" });
    expect(res.needsReindex).toBe(false);
    s2.close();
  });

  it("skips fs.mkdirSync for remote URIs and forwards storageOptions + readConsistencyInterval", async () => {
    const mkdirSpy = vi.spyOn(fs, "mkdirSync");
    const connectSpy = vi.spyOn(lance, "connect").mockRejectedValueOnce(new Error("mock s3 offline"));
    try {
      const store = new LanceMemoryStore({
        uri: "s3://test-bucket/agent-memory",
        dimensions: 0,
        storageOptions: {
          endpoint: "http://127.0.0.1:9000",
          region: "us-east-1",
          allow_http: "true",
          virtual_hosted_style_request: "false",
        },
        readConsistencyIntervalMs: 2500,
      });
      await store.init();
      expect(mkdirSpy).not.toHaveBeenCalledWith("s3://test-bucket/agent-memory", expect.anything());
      expect(connectSpy).toHaveBeenCalledWith("s3://test-bucket/agent-memory", {
        storageOptions: {
          endpoint: "http://127.0.0.1:9000",
          region: "us-east-1",
          allow_http: "true",
          virtual_hosted_style_request: "false",
        },
        readConsistencyInterval: 2.5,
      });
      store.close();
    } finally {
      mkdirSpy.mockRestore();
      connectSpy.mockRestore();
    }
  });

  it("retries transient commit conflicts on upsert and does not retry non-conflict errors", async () => {
    expect(isRetryableCommitConflict(new Error("Retryable commit conflict for version 12"))).toBe(true);
    expect(isRetryableCommitConflict(new Error("profile optimistic-lock conflict id=p1"))).toBe(false);

    const dir = freshDir();
    const store = new LanceMemoryStore({ uri: dir, dimensions: 0 });
    await store.init();
    const l1Table = (store as unknown as { l1: { mergeInsert: (...args: unknown[]) => unknown } }).l1;
    const origMergeInsert = l1Table.mergeInsert.bind(l1Table);
    let attempts = 0;
    l1Table.mergeInsert = ((...args: unknown[]) => {
      attempts++;
      if (attempts <= 2) {
        return {
          whenMatchedUpdateAll() { return this; },
          whenNotMatchedInsertAll() { return this; },
          async execute() { throw new Error("Retryable commit conflict for version 3"); },
        };
      }
      return origMergeInsert(...args);
    }) as typeof l1Table.mergeInsert;

    const ok = await store.upsertL1(
      l1("retry-1", "2026-01-01T00:00:00Z", { content: "succeeds after transient conflict" }),
    );
    expect(ok).toBe(true);
    expect(attempts).toBe(3);
    store.close();
  });

  it("optimize() compacts and prunes all initialized tables", async () => {
    const dir = freshDir();
    const store = new LanceMemoryStore({ uri: dir, dimensions: 0 });
    await store.init();
    const res = await store.optimize({ cleanupOlderThanDays: 1 });
    expect(res.failedTables).toEqual([]);
    expect(res.optimizedTables).toContain("l1_records");
    expect(res.optimizedTables).toContain("l0_conversations");
    store.close();
  });

  it("handles concurrent cold-start init across 8 independent connections with zero degraded and full FTS", async () => {
    const dir = freshDir();
    const stores = Array.from({ length: 8 }, () => new LanceMemoryStore({ uri: dir, dimensions: 0 }));
    try {
      await Promise.all(stores.map((s) => s.init()));
      const degradedCount = stores.filter((s) => s.isDegraded()).length;
      const ftsReadyCount = stores.filter((s) => s.getCapabilities().ftsSearch).length;
      expect(degradedCount).toBe(0);
      expect(ftsReadyCount).toBe(stores.length);
      // Verify no residual __seed__ rows exist in any table.
      expect(await stores[0].countL1()).toBe(0);
      expect(await stores[0].countL0()).toBe(0);
    } finally {
      for (const s of stores) s.close();
    }
  });

  it("defaults readConsistencyInterval to 5s on remote URIs when omitted", async () => {
    const connectSpy = vi.spyOn(lance, "connect").mockRejectedValueOnce(new Error("mock s3 offline"));
    try {
      const store = new LanceMemoryStore({
        uri: "s3://test-bucket/default-consistency",
        dimensions: 0,
      });
      await store.init();
      expect(connectSpy).toHaveBeenCalledWith("s3://test-bucket/default-consistency", {
        readConsistencyInterval: DEFAULT_REMOTE_READ_CONSISTENCY_INTERVAL_MS / 1000,
      });
      store.close();
    } finally {
      connectSpy.mockRestore();
    }
  });

  it("recovers from a transient init failure and StorePool does not cache degraded LanceDB instances", async () => {
    const dataDir = freshDir();
    const noopLogger = { info: () => {}, warn: () => {}, error: () => {} };
    const cfg = parseConfig({ storeBackend: "lancedb", embedding: { enabled: false } });
    const pool = new StorePool({ mode: "lancedb", memoryCfg: cfg, dataDir, logger: noopLogger });
    pool.setGraceCloseDelay(0);
    const connectSpy = vi.spyOn(lance, "connect").mockRejectedValueOnce(new Error("transient network timeout"));
    try {
      const first = await pool.getStore("inst-retry", null);
      expect(first.store.isDegraded?.()).toBe(true);
      const internalPool = (pool as unknown as { pool: Map<string, unknown> }).pool;
      expect(internalPool.has("inst-retry")).toBe(false);

      const second = await pool.getStore("inst-retry", null);
      expect(second.store.isDegraded?.()).toBe(false);
      expect(internalPool.has("inst-retry")).toBe(true);
    } finally {
      connectSpy.mockRestore();
      await pool.closeAll();
    }
  });

  it("enforces syncProfiles optimistic lock atomically across two independent LanceMemoryStore connections", async () => {
    const dir = freshDir();
    const s1 = new LanceMemoryStore({ uri: dir, dimensions: 0 });
    const s2 = new LanceMemoryStore({ uri: dir, dimensions: 0 });
    try {
      await Promise.all([s1.init(), s2.init()]);
      const now = Date.now();
      await s1.syncProfiles([{
        id: "prof-race",
        type: "l3",
        filename: "persona.md",
        content: "v1",
        contentMd5: "m1",
        teamId: "t1",
        agentId: "a1",
        userId: "u1",
        version: 1,
        createdAtMs: now,
        updatedAtMs: now,
      }]);

      let both = 0;
      let one = 0;
      let neither = 0;
      for (let round = 1; round <= 20; round++) {
        const baseline = round;
        const nextVersion = round + 1;
        const [r1, r2] = await Promise.allSettled([
          s1.syncProfiles([{
            id: "prof-race",
            type: "l3",
            filename: "persona.md",
            content: `s1-v${nextVersion}`,
            contentMd5: `s1-${nextVersion}`,
            teamId: "t1",
            agentId: "a1",
            userId: "u1",
            version: nextVersion,
            baselineVersion: baseline,
            createdAtMs: now,
            updatedAtMs: now + round,
          }]),
          s2.syncProfiles([{
            id: "prof-race",
            type: "l3",
            filename: "persona.md",
            content: `s2-v${nextVersion}`,
            contentMd5: `s2-${nextVersion}`,
            teamId: "t1",
            agentId: "a1",
            userId: "u1",
            version: nextVersion,
            baselineVersion: baseline,
            createdAtMs: now,
            updatedAtMs: now + round,
          }]),
        ]);
        const okCount = [r1, r2].filter((r) => r.status === "fulfilled").length;
        if (okCount === 2) both++;
        else if (okCount === 1) one++;
        else neither++;
      }

      expect({ both, one, neither }).toEqual({ both: 0, one: 20, neither: 0 });
    } finally {
      s1.close();
      s2.close();
    }
  });

  it("does not update in-memory embedding meta cache when remote table write fails", async () => {
    const { LanceEmbeddingMetaStore } = await import("./embedding-meta.js");
    const fakeTable = {
      mergeInsert() {
        return {
          whenMatchedUpdateAll() { return this; },
          whenNotMatchedInsertAll() { return this; },
          async execute() { throw new Error("s3 access denied"); },
        };
      },
    };
    const metaStore = new LanceEmbeddingMetaStore({
      uri: "s3://bucket/prefix",
      isRemote: true,
      getTable: () => fakeTable as unknown as import("@lancedb/lancedb").Table,
      retry: async (_label, fn) => fn(),
    });
    await expect(
      metaStore.write({ dimensions: 4, pendingReindex: true, pendingReason: "test" }),
    ).rejects.toThrow("s3 access denied");
    expect(metaStore.hasPending()).toBe(false);
  });

  it("refreshes the metadata table before reading so a stale remote snapshot is not mistaken for legacy", async () => {
    const { LanceEmbeddingMetaStore } = await import("./embedding-meta.js");
    const events: string[] = [];
    let rows: Array<{ payload: string }> = [];
    const fakeTable = {
      query() {
        events.push("query");
        return {
          where() { return this; },
          limit() { return this; },
          async toArray() { return rows; },
        };
      },
    };
    const metaStore = new LanceEmbeddingMetaStore({
      uri: "s3://bucket/prefix",
      isRemote: true,
      getTable: () => fakeTable as unknown as import("@lancedb/lancedb").Table,
      refreshTable: async () => {
        events.push("refresh");
        rows = [{ payload: JSON.stringify({ provider: "openai", model: "m1", dimensions: 3 }) }];
      },
      retry: async (_label, fn) => fn(),
    });

    const meta = await metaStore.read();
    expect(meta).toEqual({ provider: "openai", model: "m1", dimensions: 3 });
    expect(events).toEqual(["refresh", "query"]);
  });
});

describe.skipIf(!process.env.LANCEDB_S3_TEST_URI)("LanceMemoryStore S3 / MinIO integration", () => {
  it("runs basic L1 upsert, vector search, and reopen against S3/MinIO", async () => {
    const baseUri = process.env.LANCEDB_S3_TEST_URI!;
    const runUri = joinLanceUri(baseUri, `it-${Date.now()}`);
    const resolved = resolveLanceConnectionConfig({ uri: runUri });
    const store = new LanceMemoryStore({
      uri: runUri,
      dimensions: 4,
      storageOptions: resolved.storageOptions,
      readConsistencyIntervalMs: resolved.readConsistencyIntervalMs,
    });
    const initRes = await store.init({ provider: "openai", model: "test-s3" });
    expect(store.isDegraded()).toBe(false);
    expect(initRes.needsReindex).toBe(false);

    await store.upsertL1(
      l1("s3-r1", "2026-01-01T00:00:00Z", {
        content: "stored on s3 data lake",
        teamId: "team-1",
        userId: "user-1",
        agentId: "agent-1",
      }),
      new Float32Array([1, 0, 0, 0]),
    );

    const hits = await store.searchL1Vector(new Float32Array([1, 0, 0, 0]), 5, undefined, { teamId: "team-1" });
    expect(hits.map((h) => h.record_id)).toContain("s3-r1");
    store.close();
  });

  it("survives concurrent cold-start init and exposes cross-connection writes on S3/MinIO", async () => {
    const baseUri = process.env.LANCEDB_S3_TEST_URI!;
    const runUri = joinLanceUri(baseUri, `it-concurrent-${Date.now()}`);
    const resolved = resolveLanceConnectionConfig({ uri: runUri, readConsistencyIntervalMs: 0 });
    const stores = Array.from({ length: 4 }, () => new LanceMemoryStore({
      uri: runUri,
      dimensions: 4,
      storageOptions: resolved.storageOptions,
      readConsistencyIntervalMs: 0,
    }));
    try {
      await Promise.all(stores.map((s) => s.init({ provider: "openai", model: "test-s3" })));
      expect(stores.every((s) => !s.isDegraded())).toBe(true);
      expect(stores.every((s) => s.getCapabilities().ftsSearch)).toBe(true);

      const [reader, writer] = stores;
      await writer.upsertL1(
        l1("s3-vis-1", "2026-01-01T00:00:00Z", { content: "visible across connections" }),
        new Float32Array([0, 1, 0, 0]),
      );
      const seen = await reader.queryL1Records({ recordIds: ["s3-vis-1"] });
      expect(seen.map((r) => r.record_id)).toEqual(["s3-vis-1"]);
    } finally {
      for (const s of stores) s.close();
    }
  });

  it("supports single-node S3 auto maintenance folding writes without Redis", async () => {
    const baseUri = process.env.LANCEDB_S3_TEST_URI!;
    const runUri = joinLanceUri(baseUri, `it-automaint-${Date.now()}`);
    const resolved = resolveLanceConnectionConfig({ uri: runUri });
    const store = new LanceMemoryStore({
      uri: runUri,
      dimensions: 4,
      storageOptions: resolved.storageOptions,
      readConsistencyIntervalMs: resolved.readConsistencyIntervalMs,
      autoOptimize: { afterWrites: 2, minIntervalMs: 0, intervalMs: 0, retryDelayMs: 500 },
    });
    await store.init({ provider: "openai", model: "test-s3-auto" });
    const origOptimize = store.optimize.bind(store);
    let autoRuns = 0;
    let active = 0;
    let failedRuns = 0;
    store.optimize = async (opts) => {
      autoRuns += 1;
      active += 1;
      try {
        const res = await origOptimize(opts);
        if (res.failedTables.length > 0) failedRuns += 1;
        return res;
      } finally {
        active -= 1;
      }
    };
    try {
      const ts = new Date().toISOString();
      await store.upsertL1(l1("auto-1", ts, { content: "alpha-s3-auto" }), new Float32Array([1, 0, 0, 0]));
      expect(autoRuns).toBe(0);
      await store.upsertL1(l1("auto-2", ts, { content: "beta-s3-auto" }), new Float32Array([0, 1, 0, 0]));

      const deadline = Date.now() + 20_000;
      while ((autoRuns === 0 || active > 0) && Date.now() < deadline) {
        await new Promise((r) => setTimeout(r, 50));
      }
      expect(autoRuns).toBeGreaterThanOrEqual(1);
      expect(failedRuns).toBe(0);
      expect(await store.countL1()).toBe(2);
      const hits = await store.searchL1Vector(new Float32Array([1, 0, 0, 0]), 5);
      expect(hits.map((h) => h.record_id)).toContain("auto-1");

      store.close();
      const runsAtClose = autoRuns;
      await new Promise((r) => setTimeout(r, 200));
      expect(autoRuns).toBe(runsAtClose);
    } finally {
      store.close();
    }
  });

  it("cluster coordination prevents duplicate first-time profile inserts across two S3 store instances", async () => {
    const baseUri = process.env.LANCEDB_S3_TEST_URI!;
    const runUri = joinLanceUri(baseUri, `it-cluster-prof-${Date.now()}`);
    const resolved = resolveLanceConnectionConfig({ uri: runUri });
    const redisServer = new FakeRedisServer();

    const mkStore = () => {
      const s = new LanceMemoryStore({
        uri: runUri,
        dimensions: 4,
        storageOptions: resolved.storageOptions,
        readConsistencyIntervalMs: resolved.readConsistencyIntervalMs,
        cluster: { enabled: true, lockProfiles: true, lockWaitMs: 5000, pubsub: true, refreshDebounceMs: 20 },
        clusterClient: asRedisLike(new FakeRedisClient(redisServer)),
      });
      return s;
    };
    const s1 = mkStore();
    const s2 = mkStore();
    try {
      await Promise.all([
        s1.init({ provider: "openai", model: "test-s3-cluster" }),
        s2.init({ provider: "openai", model: "test-s3-cluster" }),
      ]);
      const rec = (content: string) => ({
        id: "shared-first-profile", type: "l2" as const, filename: "p.md",
        content, contentMd5: content, teamId: "t1", agentId: "a1", userId: "u1",
        version: 1, createdAtMs: 1, updatedAtMs: 1,
      });
      // Fire 6 concurrent first-time syncs from two independent connections on same baseline=0.
      const outcomes = await Promise.allSettled([
        s1.syncProfiles([{ ...rec("from-s1-a"), baselineVersion: 0 }]),
        s2.syncProfiles([{ ...rec("from-s2-a"), baselineVersion: 0 }]),
        s1.syncProfiles([{ ...rec("from-s1-b"), baselineVersion: 0 }]),
        s2.syncProfiles([{ ...rec("from-s2-b"), baselineVersion: 0 }]),
      ]);
      // At least one succeeded, and no cross-connection duplicate rows exist.
      expect(outcomes.some((o) => o.status === "fulfilled")).toBe(true);
      const profiles = await s1.queryProfiles({ pathPrefix: "p.md" });
      expect(profiles.filter((p) => p.id === "shared-first-profile")).toHaveLength(1);

      // Maintenance lock blocks concurrent optimize across two cluster nodes.
      const internals = s1 as unknown as { clusterCoord?: LanceRedisCoordinator };
      const coord1 = internals.clusterCoord!;
      await coord1.runExclusive("maint", { ttlMs: 5000, waitMs: 0 }, async () => {
        const skipped = await s2.optimize();
        expect(skipped.skipped).toBe(true);
      });
    } finally {
      s1.close();
      s2.close();
      await new Promise((r) => setTimeout(r, 50));
    }
  });
});

describe("LanceMemoryStore review regressions", () => {
  it("L0 cursor uses recorded_at (not timestamp) and returns oldest-first rows", async () => {
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 0 });
    await store.init();
    const base = Date.parse("2026-01-01T00:00:00.000Z");
    await store.upsertL0(l0("m1", new Date(base + 1000).toISOString(), 3000));
    await store.upsertL0(l0("m2", new Date(base + 2000).toISOString(), 2000));
    await store.upsertL0(l0("m3", new Date(base + 3000).toISOString(), 1000));

    expect((await store.queryL0ForL1("sk", undefined, 2)).map((r) => r.record_id)).toEqual(["m1", "m2"]);
    expect((await store.queryL0ForL1("sk", base + 1000, 2)).map((r) => r.record_id)).toEqual(["m2", "m3"]);

    const groups = await store.queryL0GroupedBySessionId("sk", undefined, 3);
    expect(groups.map((g) => g.sessionId)).toEqual(["m3", "m2", "m1"]);
    store.close();
  });

  it("queryL0Paginated honours filters, DESC order and offset", async () => {
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 0 });
    await store.init();
    const base = Date.parse("2026-02-01T00:00:00.000Z");
    for (let i = 1; i <= 5; i++) {
      await store.upsertL0(l0(`n${i}`, new Date(base + i).toISOString(), i, { sessionKey: i === 5 ? "other" : "sk" }));
    }
    const page1 = await store.queryL0Paginated({ limit: 2, offset: 0 });
    expect(page1.total).toBe(5);
    expect(page1.rows.map((r) => r.record_id)).toEqual(["n5", "n4"]);
    const page2 = await store.queryL0Paginated({ limit: 2, offset: 2 });
    expect(page2.rows.map((r) => r.record_id)).toEqual(["n3", "n2"]);

    const filtered = { limit: 10, offset: 0, sessionId: "sk", timeStartMs: 2, timeEndMs: 4 };
    expect((await store.queryL0Paginated(filtered)).rows.map((r) => r.record_id).sort()).toEqual(["n2", "n3", "n4"]);
    expect(await store.countL0(filtered)).toBe(3);
    expect(await store.countL0({ sessionId: "n5" })).toBe(1);
    store.close();
  });

  it("countL1/queryL1Paginated apply time range, DESC order and offset", async () => {
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 0 });
    await store.init();
    for (const [id, sec] of [["a", "1"], ["b", "3"], ["c", "5"]] as const) {
      await store.upsertL1(l1(id, `2026-03-01T00:00:0${sec}.000Z`));
    }
    expect(await store.countL1({ timeStart: "2026-03-01T00:00:02.000Z", timeEnd: "2026-03-01T00:00:04.000Z" })).toBe(1);
    const page = await store.queryL1Paginated({
      limit: 1, offset: 1, timeStart: "2026-03-01T00:00:00.000Z", timeEnd: "2026-03-01T00:00:09.000Z",
    });
    expect(page.total).toBe(3);
    expect(page.rows.map((r) => r.record_id)).toEqual(["b"]);
    store.close();
  });

  it("clearMemoryContent narrows to the supplied userId", async () => {
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 0 });
    await store.init();
    for (const user of ["u1", "u2"]) {
      const ts = new Date().toISOString();
      const scope = { teamId: "team", agentId: "agent", userId: user };
      await store.upsertL0({ ...l0(`l0-${user}`, ts, 1), ...scope });
      await store.upsertL1({ ...l1(`l1-${user}`, ts), ...scope });
      await store.syncProfiles!([{
        id: `p-${user}`, type: "l2", filename: "f", content: user, contentMd5: "",
        version: 1, createdAtMs: 1, updatedAtMs: 1, ...scope,
      }]);
    }
    expect(await store.clearMemoryContent!({ teamId: "team", agentId: "agent", userId: "u1" }))
      .toEqual({ l0Deleted: 1, l1Deleted: 1, profilesDeleted: 1 });
    expect(await store.countL0({ teamId: "team", agentId: "agent" })).toBe(1);
    expect(await store.countL1({ teamId: "team", agentId: "agent" })).toBe(1);
    expect((await store.queryProfiles!({ teamId: "team", agentId: "agent" })).map((p) => p.id)).toEqual(["p-u2"]);
    store.close();
  });

  it("deleteL0BySession rejects empty ids and matches either session column", async () => {
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 0 });
    await store.init();
    const ts = new Date().toISOString();
    await store.upsertL0({ ...l0("a", ts, 1), sessionKey: "target", sessionId: "" });
    await store.upsertL0({ ...l0("b", ts, 2), sessionKey: "other", sessionId: "target" });
    await store.upsertL0({ ...l0("c", ts, 3), sessionKey: "", sessionId: "" });

    await expect(store.deleteL0BySession!("  ")).rejects.toThrow(/non-empty sessionId/);
    expect(await store.deleteL0BySession!("target")).toBe(2);
    expect((await store.getAllL0Texts()).map((r) => r.record_id)).toEqual(["c"]);
    store.close();
  });

  it("does not advertise FTS when index creation fails", async () => {
    const spy = vi.spyOn(lance.Index, "fts").mockImplementation(() => { throw new Error("fts unavailable"); });
    try {
      const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 0 });
      await store.init();
      expect(store.isFtsAvailable()).toBe(false);
      expect(store.getCapabilities().ftsSearch).toBe(false);
      store.close();
    } finally {
      spy.mockRestore();
    }
  });

  it("a failed upsert leaves the previous row intact", async () => {
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 3 });
    await store.init();
    const ts = new Date().toISOString();
    const record = l1("keep", ts);
    expect(await store.upsertL1(record, new Float32Array([1, 0, 0]))).toBe(true);
    // Force the transactional write itself to fail (delete-then-add used to
    // lose the old row in exactly this situation).
    const probe = await lance.connect(freshDir());
    const probeTable = await probe.createTable("probe", [{ id: "p" }], { mode: "overwrite" });
    const proto = Object.getPrototypeOf(probeTable) as any;
    const spy = vi.spyOn(proto, "mergeInsert").mockImplementation(() => {
      throw new Error("write failed");
    });
    try {
      expect(await store.upsertL1({ ...record, content: "replacement" })).toBe(false);
    } finally {
      spy.mockRestore();
    }
    expect((await store.queryL1Records()).map((r) => r.content)).toEqual(["keep"]);
    store.close();
  });
});

describe("LanceMemoryStore follow-up review fixes", () => {
  it("reuses an existing FTS index on reopen instead of rebuilding it", async () => {
    const dir = freshDir();
    const s1 = new LanceMemoryStore({ uri: dir, dimensions: 0 });
    await s1.init();
    s1.close();

    const probe = await lance.connect(freshDir());
    const probeTable = await probe.createTable("probe", [{ id: "p" }], { mode: "overwrite" });
    const proto = Object.getPrototypeOf(probeTable) as any;
    const spy = vi.spyOn(proto, "createIndex");
    try {
      const s2 = new LanceMemoryStore({ uri: dir, dimensions: 0 });
      await s2.init();
      expect(spy).not.toHaveBeenCalled();
      s2.close();
    } finally {
      spy.mockRestore();
    }
  });

  it("deleteL0/deleteL1 only report success when a row was actually removed", async () => {
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 0 });
    await store.init();
    const ts = new Date().toISOString();

    await store.upsertL0({ ...l0("l0-a", ts, 1), teamId: "team-a" });
    expect(await store.deleteL0("missing")).toBe(false);
    expect(await store.deleteL0("l0-a", { teamId: "team-b" })).toBe(false);
    expect(await store.countL0()).toBe(1);
    expect(await store.deleteL0("l0-a", { teamId: "team-a" })).toBe(true);
    expect(await store.countL0()).toBe(0);

    await store.upsertL1({ ...l1("l1-a", ts), teamId: "team-a" });
    expect(await store.deleteL1("missing")).toBe(false);
    expect(await store.deleteL1("l1-a", { teamId: "team-b" })).toBe(false);
    expect(await store.countL1()).toBe(1);
    expect(await store.deleteL1("l1-a", { teamId: "team-a" })).toBe(true);
    expect(await store.countL1()).toBe(0);
    store.close();
  });

  it("syncProfiles enforces baselineVersion to reject stale writes", async () => {
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 0 });
    await store.init();
    const base = {
      type: "l2" as const, filename: "f", contentMd5: "", teamId: "team", agentId: "agent",
      createdAtMs: 1, updatedAtMs: 1,
    };
    await store.syncProfiles!([{ ...base, id: "p", content: "v1", version: 1 }]);

    await expect(
      store.syncProfiles!([{ ...base, id: "p", content: "stale", version: 2, baselineVersion: 0 }]),
    ).rejects.toThrow(/conflict/i);
    expect((await store.pullProfiles!()).map((p) => p.content)).toEqual(["v1"]);

    await store.syncProfiles!([{ ...base, id: "p", content: "v2", version: 2, baselineVersion: 1 }]);
    expect((await store.pullProfiles!()).map((p) => p.content)).toEqual(["v2"]);

    // A new row may be created with a zero baseline.
    await store.syncProfiles!([{ ...base, id: "q", content: "new", version: 1, baselineVersion: 0 }]);
    expect((await store.pullProfiles!()).map((p) => p.id).sort()).toEqual(["p", "q"]);

    // Without a baseline the write stays an unconditional upsert.
    await store.syncProfiles!([{ ...base, id: "p", content: "v3", version: 3 }]);
    expect((await store.pullProfiles!()).find((p) => p.id === "p")!.content).toBe("v3");
    store.close();
  });

  it("syncProfiles warns when a baseline CAS updates duplicate profile rows", async () => {
    const warn = vi.fn();
    const store = new LanceMemoryStore({
      uri: freshDir(),
      dimensions: 0,
      logger: { debug: vi.fn(), info: vi.fn(), warn, error: vi.fn() },
    });
    await store.init();
    const base = {
      type: "l2" as const, filename: "f", contentMd5: "", teamId: "team", agentId: "agent",
      createdAtMs: 1, updatedAtMs: 1,
    };
    await store.syncProfiles!([{ ...base, id: "dup", content: "v1", version: 1 }]);
    const profiles = (store as unknown as { profiles: lance.Table }).profiles;
    const rows = await profiles.query().toArray();
    expect(rows).toHaveLength(1);
    await profiles.add(rows as Record<string, unknown>[]);
    warn.mockClear();

    await store.syncProfiles!([
      { ...base, id: "dup", content: "v2", version: 2, baselineVersion: 1 },
    ]);
    expect(warn).toHaveBeenCalledWith(expect.stringContaining("updated 2 rows for id=dup"));
    expect(warn).toHaveBeenCalledWith(expect.stringContaining("duplicate profile rows exist"));
    store.close();
  });

  it("TTL cleanup ignores empty timestamps and blocks deleting more than 80% at once", async () => {
    const cutoff = "2026-01-01T00:00:00.000Z";

    const l0Store = new LanceMemoryStore({ uri: freshDir(), dimensions: 0 });
    await l0Store.init();
    await l0Store.upsertL0(l0("empty", "", 1));
    await l0Store.upsertL0(l0("old", "2020-01-01T00:00:00.000Z", 2));
    await l0Store.upsertL0(l0("new", "2030-01-01T00:00:00.000Z", 3));
    expect(await l0Store.deleteL0Expired(cutoff)).toBe(1);
    expect((await l0Store.getAllL0Texts()).map((r) => r.record_id).sort()).toEqual(["empty", "new"]);
    l0Store.close();

    const l0Bulk = new LanceMemoryStore({ uri: freshDir(), dimensions: 0 });
    await l0Bulk.init();
    for (const id of ["a", "b", "c", "d", "e"]) {
      await l0Bulk.upsertL0(l0(id, "2020-01-01T00:00:00.000Z", 1));
    }
    expect(await l0Bulk.deleteL0Expired(cutoff)).toBe(0);
    expect(await l0Bulk.countL0()).toBe(5);
    l0Bulk.close();

    const l1Store = new LanceMemoryStore({ uri: freshDir(), dimensions: 0 });
    await l1Store.init();
    await l1Store.upsertL1(l1("empty", ""));
    await l1Store.upsertL1(l1("old", "2020-01-01T00:00:00.000Z"));
    await l1Store.upsertL1(l1("new", "2030-01-01T00:00:00.000Z"));
    expect(await l1Store.deleteL1Expired(cutoff)).toBe(1);
    expect((await l1Store.queryL1Records()).map((r) => r.record_id).sort()).toEqual(["empty", "new"]);
    l1Store.close();

    const l1Bulk = new LanceMemoryStore({ uri: freshDir(), dimensions: 0 });
    await l1Bulk.init();
    for (const id of ["a", "b", "c", "d", "e"]) {
      await l1Bulk.upsertL1(l1(id, "2020-01-01T00:00:00.000Z"));
    }
    expect(await l1Bulk.deleteL1Expired(cutoff)).toBe(0);
    expect(await l1Bulk.countL1()).toBe(5);
    l1Bulk.close();
  });

  it("adds a vector column and requests reindex when enabling embeddings later", async () => {
    const dir = freshDir();
    const s1 = new LanceMemoryStore({ uri: dir, dimensions: 0 });
    await s1.init();
    await s1.upsertL1(l1("a", "2026-01-01T00:00:00.000Z"));
    await s1.upsertL0(l0("m", "2026-01-01T00:00:00.000Z", 1));
    s1.close();

    const s2 = new LanceMemoryStore({ uri: dir, dimensions: 3 });
    const info = await s2.init({ provider: "openai", model: "m1" });
    expect(info.needsReindex).toBe(true);
    expect(s2.getCapabilities().vectorSearch).toBe(true);
    expect(await s2.upsertL1(l1("b", "2026-01-01T00:00:00.000Z"), new Float32Array([1, 0, 0]))).toBe(true);
    expect((await s2.searchL1Vector(new Float32Array([1, 0, 0]), 5)).map((r) => r.record_id)).toEqual(["b"]);
    const re = await s2.reindexAll(async () => new Float32Array([1, 0, 0]));
    expect(re).toEqual({ l1Count: 2, l0Count: 1 });
    expect((await s2.searchL1Vector(new Float32Array([1, 0, 0]), 5)).map((r) => r.record_id).sort()).toEqual(["a", "b"]);
    expect((await s2.searchL0Vector(new Float32Array([1, 0, 0]), 5)).map((r) => r.record_id)).toEqual(["m"]);
    s2.close();
  });

  it("migrates the vector column and requests reindex when dimensions change", async () => {
    const dir = freshDir();
    const s1 = new LanceMemoryStore({ uri: dir, dimensions: 3 });
    await s1.init({ provider: "openai", model: "m1" });
    expect(await s1.upsertL1(l1("a", "2026-01-01T00:00:00.000Z", { content: "lantern" }), new Float32Array([1, 0, 0]))).toBe(true);
    expect(await s1.upsertL0(l0("m", "2026-01-01T00:00:00.000Z", 1), new Float32Array([1, 0, 0]))).toBe(true);
    expect((await s1.searchL1Fts("lantern", 5)).map((r) => r.record_id)).toEqual(["a"]);
    s1.close();

    const s2 = new LanceMemoryStore({ uri: dir, dimensions: 4 });
    const info = await s2.init({ provider: "openai", model: "m1" });
    expect(info.needsReindex).toBe(true);
    // The old 3-dim column must be gone: stale vectors are not searchable.
    expect(await s2.searchL1Vector(new Float32Array([1, 0, 0, 0]), 5)).toEqual([]);
    expect(await s2.searchL0Vector(new Float32Array([1, 0, 0, 0]), 5)).toEqual([]);
    // FTS survives the vector-column migration.
    expect((await s2.searchL1Fts("lantern", 5)).map((r) => r.record_id)).toEqual(["a"]);
    expect(await s2.upsertL1(l1("b", "2026-01-01T00:00:00.000Z"), new Float32Array([0, 1, 0, 0]))).toBe(true);
    expect((await s2.searchL1Vector(new Float32Array([0, 1, 0, 0]), 5)).map((r) => r.record_id)).toEqual(["b"]);
    const re = await s2.reindexAll(async () => new Float32Array([0, 1, 0, 0]));
    expect(re).toEqual({ l1Count: 2, l0Count: 1 });
    expect((await s2.searchL1Vector(new Float32Array([0, 1, 0, 0]), 5)).map((r) => r.record_id).sort()).toEqual(["a", "b"]);
    expect((await s2.searchL0Vector(new Float32Array([0, 1, 0, 0]), 5)).map((r) => r.record_id)).toEqual(["m"]);
    s2.close();
  });

  it("clears stale vectors and requests reindex when the embedding model changes", async () => {
    const dir = freshDir();
    const s1 = new LanceMemoryStore({ uri: dir, dimensions: 3 });
    await s1.init({ provider: "openai", model: "m1" });
    await s1.upsertL1(l1("a", "2026-01-01T00:00:00.000Z"), new Float32Array([1, 0, 0]));
    s1.close();

    const s2 = new LanceMemoryStore({ uri: dir, dimensions: 3 });
    const info = await s2.init({ provider: "openai", model: "m2" });
    expect(info.needsReindex).toBe(true);
    expect(await s2.searchL1Vector(new Float32Array([1, 0, 0]), 5)).toEqual([]);
    expect((await s2.reindexAll(async () => new Float32Array([0, 1, 0]))).l1Count).toBe(1);
    expect((await s2.searchL1Vector(new Float32Array([0, 1, 0]), 5)).map((r) => r.record_id)).toEqual(["a"]);
    s2.close();

    const s3 = new LanceMemoryStore({ uri: dir, dimensions: 3 });
    const info3 = await s3.init({ provider: "openai", model: "m2" });
    expect(info3.needsReindex).toBe(false);
    expect((await s3.searchL1Vector(new Float32Array([0, 1, 0]), 5)).map((r) => r.record_id)).toEqual(["a"]);
    s3.close();
  });

  it("stores timestamp_start/end as the min/max timestamps", async () => {
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 0 });
    await store.init();
    await store.upsertL1({
      ...l1("a", "2026-01-03T00:00:00.000Z"),
      timestamps: [
        "2026-01-03T00:00:00.000Z",
        "2026-01-01T00:00:00.000Z",
        "2026-01-02T00:00:00.000Z",
      ],
    });
    const [row] = await store.queryL1Records({ recordIds: ["a"] });
    expect(row.timestamp_str).toBe("2026-01-03T00:00:00.000Z");
    expect(row.timestamp_start).toBe("2026-01-01T00:00:00.000Z");
    expect(row.timestamp_end).toBe("2026-01-03T00:00:00.000Z");
    store.close();
  });

  it("close() releases the connection so the same instance can be re-initialized", async () => {
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 0 });
    await store.init();
    await store.upsertL0(l0("a", new Date().toISOString(), 1));
    expect(await store.countL0()).toBe(1);
    store.close();
    expect(store.isDegraded()).toBe(false);
    const res = await store.init();
    expect(res.needsReindex).toBe(false);
    expect(await store.countL0()).toBe(1);
    store.close();
  });

  it("insertL0Batch rejects duplicate record ids instead of appending duplicate rows", async () => {
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 0 });
    await store.init();
    const ts = new Date().toISOString();
    expect(await store.insertL0Batch!([l0("a", ts, 1), l0("b", ts, 2)])).toBe(2);
    await expect(store.insertL0Batch!([l0("b", ts, 3)])).rejects.toThrow(/duplicate/i);
    expect(await store.countL0()).toBe(2);
    // Duplicates inside the same batch are rejected too.
    await expect(store.insertL0Batch!([l0("c", ts, 4), l0("c", ts, 5)])).rejects.toThrow(/duplicate/i);
    expect(await store.countL0()).toBe(2);
    store.close();
  });

  it("defaults task_id to an empty string like SQLite", async () => {
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 0 });
    await store.init();
    const ts = new Date().toISOString();
    await store.upsertL1(l1("l1", ts));
    await store.upsertL0(l0("l0", ts, 1));
    const [r1] = await store.queryL1Records({ recordIds: ["l1"] });
    const [r0] = await store.queryL0ForL1("sk");
    expect(r1.task_id).toBe("");
    expect(r0.task_id).toBe("");
    expect((await store.queryL1Records({ taskId: "" })).map((r) => r.record_id)).toEqual(["l1"]);
    store.close();
  });
});

describe("LanceMemoryStore L2ncE review regressions", () => {
  const logger = { debug: () => {}, info: () => {}, warn: () => {}, error: () => {} };

  it("supports rowfs roundtrip when teamId (or agentId) is omitted", async () => {
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 0 });
    await store.init();

    const rowfs = new ProfileRowStorageBackend({
      store,
      isolation: { userId: "alice", agentId: "bot1" },
    });
    await rowfs.putObject("scene_blocks/work.md", "# Work\nhello");
    await rowfs.putObject("persona.md", "# Persona\nalice");

    expect((await rowfs.getObject("scene_blocks/work.md"))?.content.toString()).toBe("# Work\nhello");
    expect((await rowfs.getObject("persona.md"))?.content.toString()).toBe("# Persona\nalice");
    const listed = await rowfs.listObjects("scene_blocks/", { recursive: true });
    expect(listed.entries.map((e) => e.key)).toEqual(["scene_blocks/work.md"]);

    const [profile] = await store.pullProfiles!();
    expect(profile.teamId).toBeUndefined();

    // When both teamId and agentId are absent, lookup + listing still agree.
    const userOnly = new ProfileRowStorageBackend({ store, isolation: { userId: "bob" } });
    await userOnly.putObject("scene_blocks/life.md", "# Life");
    expect((await userOnly.getObject("scene_blocks/life.md"))?.content.toString()).toBe("# Life");
    expect((await userOnly.listObjects("scene_blocks/")).entries.map((e) => e.key)).toEqual([
      "scene_blocks/life.md",
    ]);
    store.close();
  });

  it("deleteL1Batch handles empty isolation filters and rejects calls after close()", async () => {
    const dir = freshDir();
    const store = new LanceMemoryStore({ uri: dir, dimensions: 0 });
    await store.init();
    const ts = new Date().toISOString();

    await store.upsertL1(l1("rec-1", ts));
    expect(await store.deleteL1Batch(["rec-1"], {})).toBe(true);
    expect(await store.countL1()).toBe(0);

    await store.upsertL1(l1("rec-2", ts));
    expect(await store.deleteL1Batch(["rec-2"], { teamId: undefined })).toBe(true);
    expect(await store.countL1()).toBe(0);

    await store.upsertL1(l1("rec-3", ts));
    store.close();
    expect(await store.deleteL1Batch(["rec-3"])).toBe(false);
    expect(await store.deleteL1Batch([])).toBe(false);

    const reopened = new LanceMemoryStore({ uri: dir, dimensions: 0 });
    await reopened.init();
    expect(await reopened.countL1()).toBe(1);
    reopened.close();
  });

  it("syncProfiles serializes concurrent optimistic-lock writes and propagates write errors", async () => {
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 0 });
    await store.init();
    const base = {
      id: "p-race", type: "l2" as const, filename: "race.md", contentMd5: "md5",
      teamId: "team", agentId: "agent", createdAtMs: 1, updatedAtMs: 1,
    };
    await store.syncProfiles!([{ ...base, content: "v1", version: 1 }]);

    const results = await Promise.allSettled([
      store.syncProfiles!([{ ...base, content: "writer-a", version: 2, baselineVersion: 1 }]),
      store.syncProfiles!([{ ...base, content: "writer-b", version: 2, baselineVersion: 1 }]),
    ]);
    const fulfilled = results.filter((r) => r.status === "fulfilled");
    const rejected = results.filter((r): r is PromiseRejectedResult => r.status === "rejected");
    expect(fulfilled).toHaveLength(1);
    expect(rejected).toHaveLength(1);
    expect(String(rejected[0].reason)).toMatch(/conflict/i);

    const probe = await lance.connect(freshDir());
    const probeTable = await probe.createTable("probe", [{ id: "p" }], { mode: "overwrite" });
    const proto = Object.getPrototypeOf(probeTable) as any;
    const spy = vi.spyOn(proto, "mergeInsert").mockImplementation(() => {
      throw new Error("disk full");
    });
    try {
      await expect(
        store.syncProfiles!([{ ...base, content: "v3", version: 3 }]),
      ).rejects.toThrow("disk full");
    } finally {
      spy.mockRestore();
      probe.close();
    }
    store.close();
  });

  it("updates embedding_meta.json dimensions on schema migration even without providerInfo", async () => {
    const dir = freshDir();
    const s1 = new LanceMemoryStore({ uri: dir, dimensions: 3 });
    await s1.init({ provider: "openai", model: "m1" });
    s1.close();

    const s2 = new LanceMemoryStore({ uri: dir, dimensions: 4 });
    await s2.init();
    s2.close();
    expect(JSON.parse(fs.readFileSync(path.join(dir, "embedding_meta.json"), "utf8"))).toEqual({
      provider: "openai",
      model: "m1",
      dimensions: 4,
    });

    const s3 = new LanceMemoryStore({ uri: dir, dimensions: 0 });
    await s3.init();
    s3.close();
    expect(JSON.parse(fs.readFileSync(path.join(dir, "embedding_meta.json"), "utf8"))).toEqual({
      dimensions: 0,
    });
  });

  it("factory and StorePool disable vectorSearch when embedding.enabled is false", async () => {
    const dataDir = freshDir();
    const cfg = parseConfig({
      storeBackend: "lancedb",
      embedding: {
        enabled: false,
        provider: "openai",
        baseUrl: "https://example.invalid/v1",
        apiKey: "test-key",
        model: "text-embedding-3-small",
        dimensions: 1536,
      },
    });

    const bundle = createStoreBundle(cfg, { dataDir, logger });
    await bundle.store.init();
    expect(bundle.embedding).toBeUndefined();
    expect(bundle.store.getCapabilities().vectorSearch).toBe(false);
    bundle.store.close();

    const poolDir = freshDir();
    const pool = new StorePool({ mode: "lancedb", memoryCfg: cfg, dataDir: poolDir, logger });
    pool.setGraceCloseDelay(0);
    const pooled = await pool.getStore("default", null);
    expect(pooled.store.getCapabilities().vectorSearch).toBe(false);
    await pool.closeAll();
  });

  it("StorePool passes sendDimensions + providerInfo and triggers reindex on same-dim model change", async () => {
    const dataDir = freshDir();
    const fetchBodies: Array<Record<string, unknown>> = [];
    vi.stubGlobal("fetch", async (_url: unknown, init?: RequestInit) => {
      fetchBodies.push(JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>);
      return new Response(
        JSON.stringify({ data: [{ embedding: [0, 1, 0], index: 0 }] }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    });

    const makeCfg = (model: string) => parseConfig({
      storeBackend: "lancedb",
      embedding: {
        enabled: true,
        provider: "openai",
        baseUrl: "https://example.invalid/v1",
        apiKey: "test-key",
        model,
        dimensions: 3,
        sendDimensions: false,
      },
    });

    const pool1 = new StorePool({ mode: "lancedb", memoryCfg: makeCfg("m1"), dataDir, logger });
    pool1.setGraceCloseDelay(0);
    const p1 = await pool1.getStore("default", null);
    expect(p1.needsReindex).toBeUndefined();
    await p1.embedding.embed("hello");
    expect(fetchBodies[0]).not.toHaveProperty("dimensions");

    const ts = new Date().toISOString();
    await p1.store.upsertL1(l1("row-1", ts, { content: "lantern" }), new Float32Array([1, 0, 0]));
    await pool1.closeAll();

    const pool2 = new StorePool({ mode: "lancedb", memoryCfg: makeCfg("m2"), dataDir, logger });
    pool2.setGraceCloseDelay(0);
    const p2 = await pool2.getStore("default", null);
    expect(p2.needsReindex).toBe(true);
    // closeAll waits for background reindex before closing the store.
    await pool2.closeAll();

    const meta = JSON.parse(fs.readFileSync(path.join(dataDir, "lance", "embedding_meta.json"), "utf8"));
    expect(meta).toEqual({ provider: "openai", model: "m2", dimensions: 3 });

    const verify = new LanceMemoryStore({ uri: path.join(dataDir, "lance"), dimensions: 3 });
    await verify.init({ provider: "openai", model: "m2" });
    const oldQueryHits = await verify.searchL1Vector(new Float32Array([1, 0, 0]), 5);
    expect(oldQueryHits[0]?.score ?? 0).toBeLessThan(0.01);
    const newQueryHits = await verify.searchL1Vector(new Float32Array([0, 1, 0]), 5);
    expect(newQueryHits.map((r) => r.record_id)).toEqual(["row-1"]);
    expect(newQueryHits[0].score).toBeGreaterThan(0.9);
    expect(fetchBodies).toHaveLength(2);
    expect(fetchBodies[1]).not.toHaveProperty("dimensions");
    verify.close();
  });
});

describe("LanceMemoryStore concurrent safety & pending reindex", () => {
  const logger = { debug: () => {}, info: () => {}, warn: () => {}, error: () => {} };

  it("coalesces concurrent cold StorePool.getStore calls for lancedb", async () => {
    const dataDir = freshDir();
    const cfg = parseConfig({ storeBackend: "lancedb" });
    const pool = new StorePool({ mode: "lancedb", memoryCfg: cfg, dataDir, logger });
    pool.setGraceCloseDelay(0);

    const [p1, p2] = await Promise.all([
      pool.getStore("default", null),
      pool.getStore("default", null),
    ]);
    expect(p1).toBe(p2);
    expect(p1.store).toBe(p2.store);
    expect(p1.store.isDegraded()).toBe(false);

    const ts = new Date().toISOString();
    expect(await p1.store.upsertL1(l1("c1", ts))).toBe(true);
    expect(await p2.store.countL1()).toBe(1);
    await pool.closeAll();
  });

  it("reindexAll updates only vectors and does not overwrite concurrent content updates", async () => {
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 3 });
    await store.init({ provider: "openai", model: "m1" });
    const ts = new Date().toISOString();
    const r1 = l1("r1", ts, { content: "old" });
    const r2 = l1("r2", ts, { content: "keep" });
    await store.upsertL1(r1, new Float32Array([1, 0, 0]));
    await store.upsertL1(r2, new Float32Array([1, 0, 0]));

    let releaseOld!: () => void;
    const oldGate = new Promise<void>((resolve) => { releaseOld = resolve; });
    let oldEnteredResolve!: () => void;
    const oldEntered = new Promise<void>((resolve) => { oldEnteredResolve = resolve; });

    const reindexPromise = store.reindexAll(async (text) => {
      if (text === "old") {
        oldEnteredResolve();
        await oldGate;
      }
      return new Float32Array([0, 1, 0]);
    });

    await oldEntered;
    await store.upsertL1({ ...r1, content: "new" }, new Float32Array([0, 0, 1]));
    releaseOld();

    const res = await reindexPromise;
    expect(res.l1Count).toBe(1);

    const [row1] = await store.queryL1Records({ recordIds: ["r1"] });
    expect(row1.content).toBe("new");
    expect((await store.searchL1Vector(new Float32Array([0, 0, 1]), 1)).map((r) => r.record_id)).toEqual(["r1"]);
    expect((await store.searchL1Vector(new Float32Array([0, 1, 0]), 1)).map((r) => r.record_id)).toEqual(["r2"]);
    store.close();
  });

  it("persists pendingReindex across failed reindexAll attempts and retries via StorePool", async () => {
    const dir = freshDir();
    const s1 = new LanceMemoryStore({ uri: dir, dimensions: 3 });
    await s1.init({ provider: "openai", model: "m1" });
    await s1.upsertL1(l1("a", new Date().toISOString()), new Float32Array([1, 0, 0]));
    s1.close();

    const s2 = new LanceMemoryStore({ uri: dir, dimensions: 3 });
    const info2 = await s2.init({ provider: "openai", model: "m2" });
    expect(info2.needsReindex).toBe(true);
    expect(JSON.parse(fs.readFileSync(path.join(dir, "embedding_meta.json"), "utf8")).pendingReindex).toBe(true);
    await expect(s2.reindexAll(async () => { throw new Error("embed down"); })).rejects.toThrow("embed down");
    s2.close();

    // Reopen with same m2: pendingReindex must still trigger needsReindex=true.
    const s3 = new LanceMemoryStore({ uri: dir, dimensions: 3 });
    const info3 = await s3.init({ provider: "openai", model: "m2" });
    expect(info3.needsReindex).toBe(true);
    expect((await s3.reindexAll(async () => new Float32Array([0, 1, 0]))).l1Count).toBe(1);
    expect(JSON.parse(fs.readFileSync(path.join(dir, "embedding_meta.json"), "utf8")).pendingReindex).toBeUndefined();
    s3.close();

    const s4 = new LanceMemoryStore({ uri: dir, dimensions: 3 });
    const info4 = await s4.init({ provider: "openai", model: "m2" });
    expect(info4.needsReindex).toBe(false);
    expect((await s4.searchL1Vector(new Float32Array([0, 1, 0]), 5)).map((r) => r.record_id)).toEqual(["a"]);
    s4.close();

    // Same retry durability through StorePool background reindex:
    const dataDir = freshDir();
    const makeCfg = (model: string) => parseConfig({
      storeBackend: "lancedb",
      embedding: {
        enabled: true,
        provider: "openai",
        baseUrl: "https://example.invalid/v1",
        apiKey: "test-key",
        model,
        dimensions: 3,
      },
    });
    let failEmbed = false;
    vi.stubGlobal("fetch", async () => {
      if (failEmbed) {
        return new Response("bad request", { status: 400 });
      }
      return new Response(
        JSON.stringify({ data: [{ embedding: [0, 1, 0], index: 0 }] }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    });

    const pool1 = new StorePool({ mode: "lancedb", memoryCfg: makeCfg("m1"), dataDir, logger });
    pool1.setGraceCloseDelay(0);
    const p1 = await pool1.getStore("default", null);
    await p1.store.upsertL1(l1("row-p", new Date().toISOString()), new Float32Array([1, 0, 0]));
    await pool1.closeAll();

    failEmbed = true;
    const pool2 = new StorePool({ mode: "lancedb", memoryCfg: makeCfg("m2"), dataDir, logger });
    pool2.setGraceCloseDelay(0);
    const p2 = await pool2.getStore("default", null);
    expect(p2.needsReindex).toBe(true);
    await pool2.closeAll();
    expect(
      JSON.parse(fs.readFileSync(path.join(dataDir, "lance", "embedding_meta.json"), "utf8")).pendingReindex,
    ).toBe(true);

    failEmbed = false;
    const pool3 = new StorePool({ mode: "lancedb", memoryCfg: makeCfg("m2"), dataDir, logger });
    pool3.setGraceCloseDelay(0);
    const p3 = await pool3.getStore("default", null);
    expect(p3.needsReindex).toBe(true);
    await pool3.closeAll();
    expect(
      JSON.parse(fs.readFileSync(path.join(dataDir, "lance", "embedding_meta.json"), "utf8")).pendingReindex,
    ).toBeUndefined();
  });

  it("StorePool keeps sqlite init() without providerInfo so legacy sqlite DBs are untouched", async () => {
    const dataDir = freshDir();
    const cfg = parseConfig({
      storeBackend: "sqlite",
      embedding: {
        enabled: true,
        provider: "openai",
        baseUrl: "https://example.invalid/v1",
        apiKey: "test-key",
        model: "m1",
        dimensions: 3,
      },
    });
    const initSpy = vi.spyOn(VectorStore.prototype, "init");
    const pool = new StorePool({ mode: "sqlite", memoryCfg: cfg, dataDir, logger });
    pool.setGraceCloseDelay(0);
    try {
      const pooled = await pool.getStore("default", null);
      expect(initSpy).toHaveBeenCalledWith();
      expect(pooled.needsReindex).toBeUndefined();
    } finally {
      initSpy.mockRestore();
      await pool.closeAll();
    }
  });

  it("reindexAll preserves pendingReindex when a concurrent upsert modifies row text", async () => {
    const dir = freshDir();
    const s1 = new LanceMemoryStore({ uri: dir, dimensions: 3 });
    await s1.init({ provider: "openai", model: "m1" });
    const ts = new Date().toISOString();
    const r1 = l1("r1", ts, { content: "old" });
    await s1.upsertL1(r1, new Float32Array([1, 0, 0]));
    s1.close();

    const s2 = new LanceMemoryStore({ uri: dir, dimensions: 3 });
    const info = await s2.init({ provider: "openai", model: "m2" });
    expect(info.needsReindex).toBe(true);

    let release!: () => void;
    const gate = new Promise<void>((resolve) => { release = resolve; });
    let enteredResolve!: () => void;
    const entered = new Promise<void>((resolve) => { enteredResolve = resolve; });

    const reindexPromise = s2.reindexAll(async () => {
      enteredResolve();
      await gate;
      return new Float32Array([0, 1, 0]);
    });

    await entered;
    await s2.upsertL1({ ...r1, content: "new" });
    release();

    const res = await reindexPromise;
    expect(res.l1Count).toBe(0);
    expect(s2.hasPendingReindex()).toBe(true);
    expect(JSON.parse(fs.readFileSync(path.join(dir, "embedding_meta.json"), "utf8")).pendingReindex).toBe(true);

    // Follow-up pass succeeds cleanly and clears pendingReindex.
    const res2 = await s2.reindexAll(async () => new Float32Array([0, 1, 0]));
    expect(res2.l1Count).toBe(1);
    expect(s2.hasPendingReindex()).toBe(false);
    expect(JSON.parse(fs.readFileSync(path.join(dir, "embedding_meta.json"), "utf8")).pendingReindex).toBeUndefined();
    s2.close();
  });

  it("reindexAll keeps pendingReindex when a metadata-only upsert lands after a row was refreshed", async () => {
    const dir = freshDir();
    const ts = new Date().toISOString();
    const s1 = new LanceMemoryStore({ uri: dir, dimensions: 3 });
    await s1.init({ provider: "openai", model: "m1" });
    const r1 = l1("r1", ts, { content: "old-1" });
    const r2 = l1("r2", ts, { content: "old-2" });
    await s1.upsertL1(r1, new Float32Array([1, 0, 0]));
    await s1.upsertL1(r2, new Float32Array([1, 0, 0]));
    s1.close();

    const s2 = new LanceMemoryStore({ uri: dir, dimensions: 3 });
    const info = await s2.init({ provider: "openai", model: "m2" });
    expect(info.needsReindex).toBe(true);

    let calls = 0;
    let firstText = "";
    let release!: () => void;
    const gate = new Promise<void>((resolve) => { release = resolve; });
    let enteredResolve!: () => void;
    const entered = new Promise<void>((resolve) => { enteredResolve = resolve; });
    const reindexPromise = s2.reindexAll(async (text) => {
      calls += 1;
      if (calls === 1) firstText = text;
      if (calls === 2) {
        enteredResolve();
        await gate;
      }
      return new Float32Array([0, 1, 0]);
    });

    await entered;
    // r1 has already been refreshed by the pass. This metadata-only upsert
    // changes its searchable text after that update without touching vector.
    const refreshed = firstText === r1.content ? r1 : r2;
    await s2.upsertL1({ ...refreshed, content: `rewritten-${refreshed.id}` });
    release();

    const res = await reindexPromise;
    expect(res.l1Count).toBe(2);
    expect(s2.hasPendingReindex()).toBe(true);

    const res2 = await s2.reindexAll(async () => new Float32Array([0, 1, 0]));
    expect(res2.l1Count).toBe(2);
    expect(s2.hasPendingReindex()).toBe(false);
    s2.close();
  });

  it("reindexAll keeps pendingReindex when an unembedded L1 row is inserted after the snapshot", async () => {
    const dir = freshDir();
    const ts = new Date().toISOString();
    const s1 = new LanceMemoryStore({ uri: dir, dimensions: 3 });
    await s1.init({ provider: "openai", model: "m1" });
    await s1.upsertL1(l1("r1", ts, { content: "old" }), new Float32Array([1, 0, 0]));
    s1.close();

    const s2 = new LanceMemoryStore({ uri: dir, dimensions: 3 });
    const info = await s2.init({ provider: "openai", model: "m2" });
    expect(info.needsReindex).toBe(true);

    let release!: () => void;
    const gate = new Promise<void>((resolve) => { release = resolve; });
    let enteredResolve!: () => void;
    const entered = new Promise<void>((resolve) => { enteredResolve = resolve; });
    const reindexPromise = s2.reindexAll(async () => {
      enteredResolve();
      await gate;
      return new Float32Array([0, 1, 0]);
    });

    await entered;
    await s2.upsertL1(l1("r-new", ts, { content: "new" }));
    release();

    const res = await reindexPromise;
    expect(res.l1Count).toBe(1);
    expect((await s2.queryL1Records()).length).toBe(2);
    expect(s2.hasPendingReindex()).toBe(true);

    const res2 = await s2.reindexAll(async () => new Float32Array([0, 1, 0]));
    expect(res2.l1Count).toBe(2);
    expect(s2.hasPendingReindex()).toBe(false);
    s2.close();
  });

  it("reindexAll keeps pendingReindex when insertL0Batch adds rows after the snapshot", async () => {
    const dir = freshDir();
    const ts = new Date().toISOString();
    const s1 = new LanceMemoryStore({ uri: dir, dimensions: 3 });
    await s1.init({ provider: "openai", model: "m1" });
    await s1.upsertL0(l0("m1", ts, 1, { messageText: "old-msg" }), new Float32Array([1, 0, 0]));
    s1.close();

    const s2 = new LanceMemoryStore({ uri: dir, dimensions: 3 });
    const info = await s2.init({ provider: "openai", model: "m2" });
    expect(info.needsReindex).toBe(true);

    let release!: () => void;
    const gate = new Promise<void>((resolve) => { release = resolve; });
    let enteredResolve!: () => void;
    const entered = new Promise<void>((resolve) => { enteredResolve = resolve; });
    const reindexPromise = s2.reindexAll(async () => {
      enteredResolve();
      await gate;
      return new Float32Array([0, 1, 0]);
    });

    await entered;
    await s2.insertL0Batch!([l0("m2", ts, 2, { messageText: "new-msg" })]);
    release();

    const res = await reindexPromise;
    expect(res.l0Count).toBe(1);
    expect(s2.hasPendingReindex()).toBe(true);

    const res2 = await s2.reindexAll(async () => new Float32Array([0, 1, 0]));
    expect(res2.l0Count).toBe(2);
    expect(s2.hasPendingReindex()).toBe(false);
    s2.close();
  });

  it("StorePool enforces maxStores under concurrent distinct-instance LanceDB cold starts", async () => {
    const dataDir = freshDir();
    const cfg = parseConfig({ storeBackend: "lancedb", embedding: { enabled: false } });
    const pool = new StorePool({ mode: "lancedb", memoryCfg: cfg, dataDir, maxStores: 1, logger });
    pool.setGraceCloseDelay(0);
    try {
      await Promise.all([
        pool.getStore("inst-a", null),
        pool.getStore("inst-b", null),
      ]);
      const internalPool = (pool as unknown as { pool: Map<string, unknown> }).pool;
      expect(internalPool.size).toBe(1);
    } finally {
      await pool.closeAll();
    }
  });

  it("StorePool.closeAll rejects concurrent getStore and leaves pool empty", async () => {
    const dataDir = freshDir();
    const cfg = parseConfig({ storeBackend: "lancedb", embedding: { enabled: false } });
    const pool = new StorePool({ mode: "lancedb", memoryCfg: cfg, dataDir, logger });
    pool.setGraceCloseDelay(0);
    await pool.getStore("inst-a", null);

    const closePromise = pool.closeAll();
    await expect(pool.getStore("inst-b", null)).rejects.toThrow(/closing/i);
    await closePromise;

    const internalPool = (pool as unknown as { pool: Map<string, unknown> }).pool;
    expect(internalPool.size).toBe(0);
  });

  it("StorePool.closeAll waits for a store whose initialization races pool shutdown", async () => {
    const dataDir = freshDir();
    const cfg = parseConfig({ storeBackend: "lancedb", embedding: { enabled: false } });
    const pool = new StorePool({ mode: "lancedb", memoryCfg: cfg, dataDir, maxStores: 1, logger });
    pool.setGraceCloseDelay(0);
    const internals = pool as unknown as {
      createLanceStore: (instanceId: string) => Promise<unknown>;
    };
    const originalCreate = internals.createLanceStore;
    let releaseInit!: () => void;
    const initGate = new Promise<void>((resolve) => { releaseInit = resolve; });
    let initEntered = false;
    let releaseClosed!: () => void;
    const closedGate = new Promise<void>((resolve) => { releaseClosed = resolve; });
    let closeCalls = 0;
    let whenClosedCalls = 0;
    const fakeStore = {
      init: async () => {
        initEntered = true;
        await initGate;
        return { needsReindex: false };
      },
      close: () => {
        closeCalls += 1;
      },
      whenClosed: async () => {
        whenClosedCalls += 1;
        await closedGate;
      },
      isDegraded: () => false,
    };
    internals.createLanceStore = async () => ({ store: fakeStore });

    let getPromise: Promise<unknown> | undefined;
    let closeAllPromise: Promise<void> | undefined;
    try {
      getPromise = pool.getStore("inst-racing-close", null).then(
        () => new Error("getStore should reject while the pool is closing"),
        (error: unknown) => error,
      );
      const instant = Date.now() + 4000;
      while (!initEntered && Date.now() < instant) await new Promise((r) => setTimeout(r, 5));
      expect(initEntered).toBe(true);

      let closeAllDone = false;
      closeAllPromise = pool.closeAll().then(() => { closeAllDone = true; });
      releaseInit();
      const deadline = Date.now() + 1000;
      while (whenClosedCalls === 0 && Date.now() < deadline) {
        await new Promise((r) => setTimeout(r, 5));
      }
      expect(closeCalls).toBe(1);
      expect(whenClosedCalls).toBe(1);
      expect(closeAllDone).toBe(false);

      releaseClosed();
      await closeAllPromise;
      expect(closeAllDone).toBe(true);
      const outcome = await getPromise;
      expect(outcome).toBeInstanceOf(Error);
      expect((outcome as Error).message).toMatch(/closing/i);
    } finally {
      releaseInit();
      releaseClosed();
      await getPromise;
      await closeAllPromise;
      internals.createLanceStore = originalCreate;
    }
  });
});

describe("LanceMemoryStore automatic maintenance (local & single-node S3)", () => {
  async function waitFor(cond: () => boolean, timeoutMs = 4000): Promise<void> {
    const deadline = Date.now() + timeoutMs;
    while (!cond()) {
      if (Date.now() > deadline) throw new Error("waitFor timed out");
      await new Promise((r) => setTimeout(r, 20));
    }
  }
  const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

  it("config.lancedb parses auto-maintenance fields and maps them for store options", async () => {
    const { resolveLanceAutoOptimize } = await import("./maintenance.js");
    const cfg = parseConfig({
      storeBackend: "lancedb",
      lancedb: {
        uri: "s3://my-bucket/agent-memory",
        autoOptimize: false,
        optimizeAfterWrites: 7,
        optimizeIntervalMs: 120_000,
        optimizeCleanupOlderThanDays: 14,
      },
    });
    expect(cfg.lancedb?.autoOptimize).toBe(false);
    expect(cfg.lancedb?.optimizeAfterWrites).toBe(7);
    expect(cfg.lancedb?.optimizeIntervalMs).toBe(120_000);
    expect(cfg.lancedb?.optimizeCleanupOlderThanDays).toBe(14);
    expect(resolveLanceAutoOptimize(cfg.lancedb)).toEqual({
      enabled: false,
      afterWrites: 7,
      intervalMs: 120_000,
      cleanupOlderThanDays: 14,
    });
    // Default (no lancedb config or only uri): autoOptimize left undefined → store default enabled.
    const defCfg = parseConfig({ storeBackend: "lancedb", lancedb: { uri: "s3://b/p" } });
    expect(resolveLanceAutoOptimize(defCfg.lancedb)).toBeUndefined();
  });

  it("manual optimize supports pure index-fold (epoch cutoff) without pruning versions", async () => {
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 3, autoOptimize: { enabled: false } });
    await store.init();
    const ts = new Date().toISOString();
    await store.upsertL1(l1("a", ts, { content: "alpha" }), new Float32Array([1, 0, 0]));
    await store.upsertL0({ ...l0("m1", ts, 1, { messageText: "hello" }) }, new Float32Array([1, 0, 0]));

    const real = await store.optimize({ indexFoldOnly: true, targets: ["L1", "L0"] });
    expect(real.failedTables).toEqual([]);
    expect(real.optimizedTables).toEqual(expect.arrayContaining(["l1_records", "l0_conversations"]));
    expect(await store.countL1()).toBe(1);
    expect(await store.countL0()).toBe(1);

    const internals = store as unknown as { l1: lance.Table; l0: lance.Table; profiles: lance.Table };
    const l1Spy = vi.spyOn(internals.l1, "optimize").mockResolvedValue({} as never);
    const l0Spy = vi.spyOn(internals.l0, "optimize").mockResolvedValue({} as never);
    const profSpy = vi.spyOn(internals.profiles, "optimize").mockResolvedValue({} as never);
    try {
      await store.optimize({ indexFoldOnly: true, cleanupOlderThanDays: 0, targets: ["L1"] });
      expect(l1Spy).toHaveBeenCalledTimes(1);
      expect(l1Spy.mock.calls[0][0]).toEqual({ cleanupOlderThan: new Date(0) });
      expect(l0Spy).not.toHaveBeenCalled();
      expect(profSpy).not.toHaveBeenCalled();

      l1Spy.mockClear();
      const before = Date.now();
      await store.optimize({ cleanupOlderThanDays: 0 });
      expect(l1Spy).toHaveBeenCalledTimes(1);
      expect(l0Spy).toHaveBeenCalledTimes(1);
      expect(profSpy).toHaveBeenCalledTimes(1);
      const cutoff = (l1Spy.mock.calls[0][0] as { cleanupOlderThan: Date }).cleanupOlderThan.getTime();
      expect(cutoff).toBeGreaterThanOrEqual(before);
      expect(cutoff).toBeLessThanOrEqual(Date.now());
    } finally {
      store.close();
    }
  });

  it("auto maintenance can be disabled with autoOptimize.enabled = false", async () => {
    const store = new LanceMemoryStore({
      uri: freshDir(), dimensions: 3,
      autoOptimize: { enabled: false, afterWrites: 1, intervalMs: 20 },
    });
    await store.init();
    const spy = vi.spyOn(store, "optimize");
    try {
      await store.upsertL1(l1("a", new Date().toISOString()), new Float32Array([1, 0, 0]));
      await sleep(100);
      expect(spy).not.toHaveBeenCalled();
    } finally {
      store.close();
    }
  });

  it("write-threshold triggers background index fold after N writes and never prunes", async () => {
    const store = new LanceMemoryStore({
      uri: freshDir(), dimensions: 3,
      autoOptimize: { afterWrites: 3, minIntervalMs: 0, intervalMs: 0, retryDelayMs: 200 },
    });
    await store.init();
    const spy = vi.spyOn(store, "optimize").mockResolvedValue({
      optimizedTables: ["l1_records", "l0_conversations"], failedTables: [],
    });
    try {
      const ts = new Date().toISOString();
      await store.upsertL1(l1("a", ts), new Float32Array([1, 0, 0]));
      await store.upsertL1(l1("b", ts), new Float32Array([1, 0, 0]));
      await sleep(60);
      expect(spy).not.toHaveBeenCalled();

      await store.upsertL1(l1("c", ts), new Float32Array([1, 0, 0]));
      await waitFor(() => spy.mock.calls.length === 1);
      expect(spy.mock.calls[0][0]).toEqual({ indexFoldOnly: true, targets: ["L1", "L0"] });

      await waitFor(() => !(store as unknown as { autoMaintenance?: { inFlight: boolean } }).autoMaintenance?.inFlight);
      store.close();
      const countAtClose = spy.mock.calls.length;
      await sleep(100);
      expect(spy.mock.calls.length).toBe(countAtClose);
    } finally {
      store.close();
    }
  });

  it("re-arms unfulfilled work after a failed fold and retries via backoff timer", async () => {
    const store = new LanceMemoryStore({
      uri: freshDir(), dimensions: 3,
      autoOptimize: { afterWrites: 2, minIntervalMs: 0, intervalMs: 0, retryDelayMs: 60 },
    });
    await store.init();
    let calls = 0;
    const spy = vi.spyOn(store, "optimize").mockImplementation(async () => {
      calls += 1;
      if (calls === 1) return { optimizedTables: [], failedTables: ["l1_records"] };
      return { optimizedTables: ["l1_records", "l0_conversations"], failedTables: [] };
    });
    try {
      const ts = new Date().toISOString();
      await store.upsertL1(l1("a", ts), new Float32Array([1, 0, 0]));
      await store.upsertL1(l1("b", ts), new Float32Array([1, 0, 0]));

      await waitFor(() => calls >= 2);
      await sleep(120);
      expect(calls).toBe(2);

      await store.upsertL1(l1("c", ts), new Float32Array([1, 0, 0]));
      await store.upsertL1(l1("d", ts), new Float32Array([1, 0, 0]));
      await waitFor(() => calls >= 3);
      expect(calls).toBe(3);
    } finally {
      store.close();
    }
  });

  it("periodic timer pass covers low-write tenants and only prunes when cleanupOlderThanDays is set", async () => {
    const store = new LanceMemoryStore({
      uri: freshDir(), dimensions: 3,
      autoOptimize: { afterWrites: 1000, minIntervalMs: 0, intervalMs: 50, retryDelayMs: 50 },
    });
    await store.init();
    const spy = vi.spyOn(store, "optimize").mockResolvedValue({
      optimizedTables: ["l1_records"], failedTables: [],
    });
    try {
      await store.upsertL1(l1("a", new Date().toISOString()), new Float32Array([1, 0, 0]));
      await waitFor(() => spy.mock.calls.length >= 1);
      expect(spy.mock.calls[0][0]).toEqual({ indexFoldOnly: true, targets: ["L1", "L0"] });

      await sleep(60);
      const settledCount = spy.mock.calls.length;
      await sleep(200);
      expect(spy.mock.calls.length).toBe(settledCount);
    } finally {
      store.close();
    }

    const storePrune = new LanceMemoryStore({
      uri: freshDir(), dimensions: 3,
      autoOptimize: { afterWrites: 1000, minIntervalMs: 0, intervalMs: 50, cleanupOlderThanDays: 7 },
    });
    await storePrune.init();
    const pruneSpy = vi.spyOn(storePrune, "optimize").mockResolvedValue({
      optimizedTables: ["l1_records"], failedTables: [],
    });
    try {
      await storePrune.upsertL1(l1("a", new Date().toISOString()), new Float32Array([1, 0, 0]));
      await waitFor(() => pruneSpy.mock.calls.length >= 1);
      expect(pruneSpy.mock.calls[0][0]).toEqual({ cleanupOlderThanDays: 7, targets: ["L1", "L0"] });
    } finally {
      storePrune.close();
    }
  });

  it("coalesces concurrent/burst writes while a fold is in flight and respects cooldown", async () => {
    const store = new LanceMemoryStore({
      uri: freshDir(), dimensions: 3,
      autoOptimize: { afterWrites: 1, minIntervalMs: 300, intervalMs: 0, retryDelayMs: 100 },
    });
    await store.init();
    let release!: () => void;
    const firstGate = new Promise<void>((resolve) => { release = resolve; });
    let calls = 0;
    const spy = vi.spyOn(store, "optimize").mockImplementation(async () => {
      calls += 1;
      if (calls === 1) await firstGate;
      return { optimizedTables: ["l1_records"], failedTables: [] };
    });
    try {
      const ts = new Date().toISOString();
      await store.upsertL1(l1("a", ts), new Float32Array([1, 0, 0]));
      await waitFor(() => calls === 1);

      await store.upsertL1(l1("b", ts), new Float32Array([1, 0, 0]));
      await store.upsertL1(l1("c", ts), new Float32Array([1, 0, 0]));
      expect(calls).toBe(1);

      release();
      await sleep(80);
      expect(calls).toBe(1);

      await waitFor(() => calls === 2, 4000);
      expect(spy.mock.calls[1][0]).toEqual({ indexFoldOnly: true, targets: ["L1", "L0"] });
    } finally {
      store.close();
    }
  });

  it("LanceAutoMaintenance folds startup unindexed backlog after deferring to reindex", async () => {
    const { LanceAutoMaintenance } = await import("./maintenance.js");
    const fakeTable = {
      listIndices: async () => [{ name: "l1_fts", indexType: "FTS", columns: ["fts_text"] }],
      indexStats: async () => ({ numUnindexedRows: 5, numIndexedRows: 5, indexType: "FTS" }),
    } as unknown as lance.Table;

    let reindexing = true;
    const writeGen = 0;
    const optimizeSpy = vi.fn(async (_opts?: unknown) => ({ optimizedTables: ["l1_records"], failedTables: [] }));
    const scheduler = new LanceAutoMaintenance({
      config: { afterWrites: 5, intervalMs: 0, minIntervalMs: 0, retryDelayMs: 50 },
      getWriteGeneration: () => writeGen,
      canRun: () => true,
      isReindexing: () => reindexing,
      runOptimize: optimizeSpy,
      getHotTables: () => [["l1_records", fakeTable]],
    });
    scheduler.start();
    try {
      await sleep(40);
      expect(optimizeSpy).not.toHaveBeenCalled();

      // Now reindex finishes (clears pendingReindex, without any new writeGeneration
      // bump) → deferred startup catch-up (5 unindexed rows) still runs on wake-up.
      reindexing = false;
      await waitFor(() => optimizeSpy.mock.calls.length === 1);
      expect(optimizeSpy.mock.calls[0][0]).toEqual({ indexFoldOnly: true, targets: ["L1", "L0"] });
      await sleep(100);
      expect(optimizeSpy).toHaveBeenCalledTimes(1);
    } finally {
      scheduler.stop();
    }
  });

  it("never prunes on write-threshold deferral (in-flight, cooldown, failure retry) even with cleanupOlderThanDays set", async () => {
    const { LanceAutoMaintenance } = await import("./maintenance.js");
    const fakeTable = {
      listIndices: async () => [{ name: "l1_fts", indexType: "FTS", columns: ["fts_text"] }],
      indexStats: async () => ({ numUnindexedRows: 0, numIndexedRows: 10, indexType: "FTS" }),
    } as unknown as lance.Table;

    let writeGen = 0;
    let releaseFirst!: () => void;
    const firstGate = new Promise<void>((resolve) => { releaseFirst = resolve; });
    let calls = 0;
    const optimizeSpy = vi.fn(async (_opts?: unknown) => {
      calls += 1;
      if (calls === 1) await firstGate;
      if (calls === 2) return { optimizedTables: [], failedTables: ["l1_records"] };
      return { optimizedTables: ["l1_records", "l0_conversations"], failedTables: [] };
    });
    const scheduler = new LanceAutoMaintenance({
      config: {
        afterWrites: 2,
        minIntervalMs: 120,
        intervalMs: 0, // periodic timer disabled: NO prune call may ever happen here
        cleanupOlderThanDays: 7,
        retryDelayMs: 40,
      },
      getWriteGeneration: () => writeGen,
      canRun: () => true,
      isReindexing: () => false,
      runOptimize: optimizeSpy,
      getHotTables: () => [["l1_records", fakeTable]],
    });
    scheduler.start();
    try {
      await sleep(40);
      expect(optimizeSpy).not.toHaveBeenCalled();

      // 2 writes reach threshold → fold #1 starts and is held open.
      writeGen = 2;
      scheduler.noteWrite();
      scheduler.noteWrite();
      await waitFor(() => calls === 1);

      // Writes land while fold #1 is in flight (follow-up deferred by cooldown).
      writeGen = 4;
      scheduler.noteWrite();
      scheduler.noteWrite();
      releaseFirst();

      // Fold #2 (cooldown follow-up) fails once; fold #3 is its backoff retry.
      await waitFor(() => calls >= 3);
      await sleep(150);
      expect(calls).toBe(3);

      // 4. Also defer by cooldown from a fresh threshold crossing (not in-flight).
      writeGen = 5;
      scheduler.noteWrite();
      writeGen = 6;
      scheduler.noteWrite();
      await waitFor(() => calls >= 4);
      await sleep(50);
      const total = calls;

      for (let i = 0; i < optimizeSpy.mock.calls.length; i++) {
        expect(optimizeSpy.mock.calls[i][0]).toEqual({ indexFoldOnly: true, targets: ["L1", "L0"] });
      }
      expect(total).toBe(4);

      // stop() cancels every timer and blocks further runs.
      scheduler.stop();
      const t = scheduler as unknown as {
        retryTimer: { pending: boolean };
        intervalTimer: { pending: boolean };
      };
      expect(t.retryTimer.pending).toBe(false);
      expect(t.intervalTimer.pending).toBe(false);
      await sleep(150);
      expect(calls).toBe(4);
    } finally {
      scheduler.stop();
    }
  });

  it("runs deferred startup catch-up after a real reindexAll() clears pendingReindex without writeGen changes", async () => {
    const dir = freshDir();
    const ts = new Date().toISOString();
    const s1 = new LanceMemoryStore({ uri: dir, dimensions: 3, autoOptimize: { enabled: false } });
    await s1.init({ provider: "openai", model: "m1" });
    for (let i = 0; i < 4; i++) {
      await s1.upsertL1(l1(`r${i}`, ts), new Float32Array([1, 0, 0]));
    }
    s1.close();
    await s1.whenClosed();

    const s2 = new LanceMemoryStore({
      uri: dir,
      dimensions: 3,
      autoOptimize: { afterWrites: 4, minIntervalMs: 0, intervalMs: 0, retryDelayMs: 50 },
    });
    const spy = vi.spyOn(s2, "optimize");
    try {
      const initRes = await s2.init({ provider: "openai", model: "m2" });
      expect(initRes.needsReindex).toBe(true);
      expect(s2.hasPendingReindex()).toBe(true);

      // Startup catch-up is deferred while pendingReindex blocks canRun().
      await sleep(120);
      expect(spy).not.toHaveBeenCalled();

      const genBefore = (s2 as unknown as { writeGeneration: number }).writeGeneration;
      const res = await s2.reindexAll(async () => new Float32Array([0, 1, 0]));
      expect(res.l1Count).toBe(4);
      expect(s2.hasPendingReindex()).toBe(false);
      // No manual write-generation bump: reindexAll itself must wake catch-up.
      expect((s2 as unknown as { writeGeneration: number }).writeGeneration).toBe(genBefore);

      await waitFor(() => spy.mock.calls.length === 1);
      expect(spy.mock.calls[0][0]).toEqual({ indexFoldOnly: true, targets: ["L1", "L0"] });
      await sleep(150);
      expect(spy).toHaveBeenCalledTimes(1);
    } finally {
      s2.close();
      await s2.whenClosed();
    }
  });

  it("retries a failed startup catch-up without new writes and stops retrying after stop()", async () => {
    const { LanceAutoMaintenance } = await import("./maintenance.js");
    const fakeTable = {
      listIndices: async () => [{ name: "l1_fts", indexType: "FTS", columns: ["fts_text"] }],
      indexStats: async () => ({ numUnindexedRows: 5, numIndexedRows: 5, indexType: "FTS" }),
    } as unknown as lance.Table;

    const writeGen = 0; // never changes: startup catch-up is not driven by writeGeneration
    let attempts = 0;
    const optimizeSpy = vi.fn(async (_opts?: unknown) => {
      attempts += 1;
      if (attempts <= 2) return { optimizedTables: [], failedTables: ["l1_records"] };
      return { optimizedTables: ["l1_records", "l0_conversations"], failedTables: [] };
    });
    const scheduler = new LanceAutoMaintenance({
      config: { afterWrites: 5, intervalMs: 0, minIntervalMs: 0, retryDelayMs: 40 },
      getWriteGeneration: () => writeGen,
      canRun: () => true,
      isReindexing: () => false,
      runOptimize: optimizeSpy,
      getHotTables: () => [["l1_records", fakeTable]],
    });
    scheduler.start();
    try {
      await waitFor(() => attempts >= 3);
      expect(optimizeSpy.mock.calls[0][0]).toEqual({ indexFoldOnly: true, targets: ["L1", "L0"] });
      // Settles after success — no endless retry loop once startup catch-up succeeds.
      await sleep(120);
      expect(attempts).toBe(3);
      scheduler.stop();
    } finally {
      scheduler.stop();
    }

    // Persistent failure + stop() → no further retries after stop().
    let failCalls = 0;
    const failSpy = vi.fn(async () => {
      failCalls += 1;
      return { optimizedTables: [], failedTables: ["l1_records"] };
    });
    const s2 = new LanceAutoMaintenance({
      config: { afterWrites: 5, intervalMs: 50, minIntervalMs: 0, retryDelayMs: 30 },
      getWriteGeneration: () => writeGen,
      canRun: () => true,
      isReindexing: () => false,
      runOptimize: failSpy,
      getHotTables: () => [["l1_records", fakeTable]],
    });
    s2.start();
    await waitFor(() => failCalls >= 2);
    s2.stop();
    const atStop = failCalls;
    await sleep(200);
    expect(failCalls).toBe(atStop);
    const t = s2 as unknown as { retryTimer: { pending: boolean }; intervalTimer: { pending: boolean } };
    expect(t.retryTimer.pending).toBe(false);
    expect(t.intervalTimer.pending).toBe(false);
  });

  it("serializes reindexAll with an in-flight auto optimize pass via the maintenance gate", async () => {
    const store = new LanceMemoryStore({
      uri: freshDir(),
      dimensions: 3,
      // High threshold so our setup writes never trigger a background pass by themselves.
      autoOptimize: { afterWrites: 1000, minIntervalMs: 0, intervalMs: 0, retryDelayMs: 30 },
    });
    const internals = store as unknown as {
      l1: lance.Table;
      autoMaintenance?: { runPass: (reason: string, opts: unknown) => Promise<boolean> };
    };

    try {
      await store.init();
      const ts = new Date().toISOString();
      await store.upsertL1(l1("a", ts), new Float32Array([1, 0, 0]));
      await store.upsertL1(l1("b", ts), new Float32Array([1, 0, 0]));

      let releaseOptimize!: () => void;
      const optimizeGate = new Promise<void>((resolve) => { releaseOptimize = resolve; });
      const origL1Optimize = internals.l1.optimize.bind(internals.l1);
      let l1OptimizeStarted = false;
      let optimizeActive = false;
      let overlap = false;
      vi.spyOn(internals.l1, "optimize").mockImplementation(async (opts) => {
        l1OptimizeStarted = true;
        optimizeActive = true;
        try {
          await optimizeGate;
          return await origL1Optimize(opts);
        } finally {
          optimizeActive = false;
        }
      });

      // Start a real auto maintenance pass (blocks inside L1's table.optimize).
      const autoPassPromise = internals.autoMaintenance!.runPass("write-threshold", {
        indexFoldOnly: true,
        targets: ["L1", "L0"],
      });
      await waitFor(() => l1OptimizeStarted);

      let embedCalls = 0;
      const reindexPromise = store.reindexAll(async () => {
        if (optimizeActive) overlap = true;
        embedCalls += 1;
        return new Float32Array([0, 1, 0]);
      });
      await sleep(100);
      // Reindex queued on the maintenance gate: no embedFn ran during auto optimize.
      expect(embedCalls).toBe(0);

      releaseOptimize();
      const [autoOk, reindexRes] = await Promise.all([autoPassPromise, reindexPromise]);
      expect(autoOk).toBe(true);
      expect(reindexRes.l1Count).toBe(2);
      expect(embedCalls).toBe(2);
      expect(overlap).toBe(false);
    } finally {
      store.close();
      await store.whenClosed();
    }
  });

  it("close() during an in-flight optimize drains before conn.close() and leaves no timers or rejections", async () => {
    const unhandled: unknown[] = [];
    const onUnhandled = (err: unknown) => { unhandled.push(err); };
    process.on("unhandledRejection", onUnhandled);

    const store = new LanceMemoryStore({
      uri: freshDir(),
      dimensions: 3,
      // Keep timers armed (long interval) without firing during the test.
      autoOptimize: { afterWrites: 1000, minIntervalMs: 0, intervalMs: 60_000, retryDelayMs: 30 },
    });
    const internals = store as unknown as {
      l1: lance.Table;
      l0: lance.Table;
      conn: lance.Connection;
      autoMaintenance?: {
        retryTimer: { pending: boolean };
        intervalTimer: { pending: boolean };
        stopped: boolean;
      };
    };

    try {
      await store.init();
      const ts = new Date().toISOString();
      await store.upsertL1(l1("a", ts), new Float32Array([1, 0, 0]));

      const events: string[] = [];
      let releaseCloseGate!: () => void;
      const closeGate = new Promise<void>((resolve) => { releaseCloseGate = resolve; });
      const origL1Optimize = internals.l1.optimize.bind(internals.l1);
      vi.spyOn(internals.l1, "optimize").mockImplementation(async (opts) => {
        events.push("l1-start");
        try {
          await closeGate;
          return await origL1Optimize(opts);
        } finally {
          events.push("l1-end");
        }
      });
      const origL0Optimize = internals.l0.optimize.bind(internals.l0);
      vi.spyOn(internals.l0, "optimize").mockImplementation(async (opts) => {
        events.push("l0-opt");
        return origL0Optimize(opts);
      });
      const conn = internals.conn;
      const origConnClose = conn.close.bind(conn);
      vi.spyOn(conn, "close").mockImplementation(() => {
        events.push("conn-close");
        return origConnClose();
      });

      const maintRef = internals.autoMaintenance!;
      expect(maintRef.intervalTimer.pending).toBe(true);

      const optPromise = store.optimize({ indexFoldOnly: true, targets: ["L1", "L0"] });
      await waitFor(() => events.includes("l1-start"));

      store.close(); // sync signature: returns immediately while optimize is still running
      expect(events).not.toContain("conn-close");
      expect(maintRef.stopped).toBe(true);
      expect(maintRef.retryTimer.pending).toBe(false);
      expect(maintRef.intervalTimer.pending).toBe(false);

      releaseCloseGate();
      await optPromise;
      await store.whenClosed();

      expect(events).toEqual(["l1-start", "l1-end", "conn-close"]);
      expect(unhandled).toEqual([]);
    } finally {
      store.close();
      await store.whenClosed();
      process.off("unhandledRejection", onUnhandled);
    }
  });
});

describe("LanceMemoryStore lifecycle and metadata safety regressions", () => {
  const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
  async function waitFor(cond: () => boolean, timeoutMs = 4000): Promise<void> {
    const deadline = Date.now() + timeoutMs;
    while (!cond()) {
      if (Date.now() > deadline) throw new Error("waitFor timed out");
      await sleep(20);
    }
  }

  it("persists a durable pendingReindex before a vector-column migration fails", async () => {
    const dir = freshDir();
    const ts = "2026-01-01T00:00:00.000Z";
    const s1 = new LanceMemoryStore({ uri: dir, dimensions: 3 });
    await s1.init({ provider: "openai", model: "m1" });
    expect(await s1.upsertL1(l1("a", ts), new Float32Array([1, 0, 0]))).toBe(true);
    s1.close();
    await s1.whenClosed();

    // L1 lost its vector column while L0 still has 3-dimensional vectors. The
    // pre-write marker must keep the saved dimensions, not read L1's width as 0.
    const seedConn = await lance.connect(dir);
    try {
      const table = await seedConn.openTable("l1_records");
      await table.dropColumns(["vector"]);
    } finally {
      seedConn.close();
    }

    const s2 = new LanceMemoryStore({ uri: dir, dimensions: 4 });
    const migration = vi.spyOn(
      s2 as unknown as { _migrateVectorColumns: (...args: unknown[]) => Promise<void> },
      "_migrateVectorColumns",
    ).mockRejectedValueOnce(new Error("simulated vector migration failure"));
    try {
      const failed = await s2.init({ provider: "openai", model: "m1" });
      expect(failed.needsReindex).toBe(false);
      expect(failed.reason).toContain("simulated vector migration failure");
      expect(s2.isDegraded()).toBe(true);
      const marker = JSON.parse(fs.readFileSync(path.join(dir, "embedding_meta.json"), "utf8")) as {
        pendingReindex?: boolean;
        dimensions?: number;
      };
      expect(marker.pendingReindex).toBe(true);
      expect(marker.dimensions).toBe(3);
    } finally {
      migration.mockRestore();
      s2.close();
      await s2.whenClosed();
    }

    // The migration never touched the old vectors. Reopening with the original
    // embedding space must still replay the pending marker instead of trusting
    // the schema and silently dropping the request to re-embed.
    const s3 = new LanceMemoryStore({ uri: dir, dimensions: 3 });
    try {
      const reopened = await s3.init({ provider: "openai", model: "m1" });
      expect(reopened.needsReindex).toBe(true);
      expect(reopened.reason).toContain("vector dimensions");
      expect(s3.hasPendingReindex()).toBe(true);
      const reindexed = await s3.reindexAll(async () => new Float32Array([1, 0, 0]));
      expect(reindexed.l1Count).toBe(1);
      expect(s3.hasPendingReindex()).toBe(false);
    } finally {
      s3.close();
      await s3.whenClosed();
    }
  });

  it("refuses an unreadable metadata row instead of treating the dataset as legacy", async () => {
    const dir = freshDir();
    const ts = "2026-01-01T00:00:00.000Z";
    const s1 = new LanceMemoryStore({ uri: dir, dimensions: 3 });
    await s1.init({ provider: "openai", model: "m1" });
    expect(await s1.upsertL1(l1("a", ts), new Float32Array([1, 0, 0]))).toBe(true);
    s1.close();
    await s1.whenClosed();

    const writer = await lance.connect(dir);
    try {
      const meta = await writer.openTable("_memory_meta");
      await meta
        .mergeInsert("key")
        .whenMatchedUpdateAll()
        .whenNotMatchedInsertAll()
        .execute([{ key: "embedding", payload: "{not-json" }]);
    } finally {
      writer.close();
    }

    const s2 = new LanceMemoryStore({ uri: dir, dimensions: 4 });
    try {
      const result = await s2.init({ provider: "openai", model: "m1" });
      expect(result.reason).toContain("embedding metadata row is invalid");
      expect(s2.isDegraded()).toBe(true);
    } finally {
      s2.close();
      await s2.whenClosed();
    }

    // The old vector column must still be intact: metadata failure is not a
    // legacy dataset and must never trigger dropColumns(["vector"]).
    const reader = await lance.connect(dir);
    try {
      const table = await reader.openTable("l1_records");
      const vector = (await table.schema()).fields.find((f) => f.name === "vector");
      const listSize = (vector?.type as unknown as { listSize?: number } | undefined)?.listSize;
      expect(listSize).toBe(3);
      expect(await table.countRows()).toBe(1);
      const meta = await reader.openTable("_memory_meta");
      const rows = await meta.query().where("key = 'embedding'").toArray();
      expect(rows[0]?.payload).toBe("{not-json");
    } finally {
      reader.close();
    }
  });

  it("refuses remote data without embedding metadata instead of treating it as legacy", async () => {
    const dir = freshDir();
    const ts = "2026-01-01T00:00:00.000Z";
    const seed = new LanceMemoryStore({ uri: dir, dimensions: 3 });
    await seed.init({ provider: "openai", model: "m1" });
    expect(await seed.upsertL1(l1("a", ts), new Float32Array([1, 0, 0]))).toBe(true);
    seed.close();
    await seed.whenClosed();

    const writer = await lance.connect(dir);
    try {
      const meta = await writer.openTable("_memory_meta");
      await meta.delete("key = 'embedding'");
    } finally {
      writer.close();
    }
    // The local JSON mirror from the seed still exists; a remote store must not
    // trust it, and must not interpret a missing metadata row as a legacy space.
    expect(fs.existsSync(path.join(dir, "embedding_meta.json"))).toBe(true);

    const originalConnect = lance.connect;
    const connectSpy = vi.spyOn(lance, "connect").mockImplementationOnce(
      (async () => originalConnect(dir)) as typeof lance.connect,
    );
    const remote = new LanceMemoryStore({
      uri: "s3://test-bucket/legacy-without-meta",
      dimensions: 4,
      readConsistencyIntervalMs: 0,
    });
    try {
      const result = await remote.init({ provider: "openai", model: "m1" });
      expect(remote.isDegraded()).toBe(true);
      expect(result.needsReindex).toBe(false);
      expect(result.reason).toContain("refusing to infer a legacy embedding space");
    } finally {
      connectSpy.mockRestore();
      remote.close();
      await remote.whenClosed();
    }

    const reader = await lance.connect(dir);
    try {
      const table = await reader.openTable("l1_records");
      const vector = (await table.schema()).fields.find((f) => f.name === "vector");
      const listSize = (vector?.type as unknown as { listSize?: number } | undefined)?.listSize;
      expect(listSize).toBe(3);
      expect(await table.countRows()).toBe(1);
    } finally {
      reader.close();
    }
  });

  it("clears the durable migration marker on a repair that needs no reindex", async () => {
    const dir = freshDir();
    const s1 = new LanceMemoryStore({ uri: dir, dimensions: 3 });
    await s1.init({ provider: "openai", model: "m1" });
    s1.close();
    await s1.whenClosed();

    // Simulate a partially repaired schema: metadata already describes 3 dims,
    // while one table lost its vector column and the dataset is still empty.
    const conn = await lance.connect(dir);
    try {
      const table = await conn.openTable("l1_records");
      await table.dropColumns(["vector"]);
    } finally {
      conn.close();
    }
    const s2 = new LanceMemoryStore({ uri: dir, dimensions: 3 });
    try {
      const result = await s2.init();
      expect(result.needsReindex).toBe(false);
      expect(JSON.parse(fs.readFileSync(path.join(dir, "embedding_meta.json"), "utf8"))).toEqual({
        provider: "openai",
        model: "m1",
        dimensions: 3,
      });
    } finally {
      s2.close();
      await s2.whenClosed();
    }
  });

  it("closes a connection that resolves after close() and allows a fresh init", async () => {
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 0 });
    const internals = store as unknown as {
      _loadDeps: () => Promise<{ lance: typeof lance; arrow: unknown }>;
    };
    const originalLoad = internals._loadDeps;
    const deps = await originalLoad.call(store);
    const realConnect = deps.lance.connect.bind(deps.lance) as (...args: unknown[]) => Promise<lance.Connection>;
    let releaseConnect!: () => void;
    const connectGate = new Promise<void>((resolve) => { releaseConnect = resolve; });
    let markConnected!: () => void;
    const connected = new Promise<void>((resolve) => { markConnected = resolve; });
    let holdNext = true;
    let firstConnection: lance.Connection | undefined;
    let firstCloseSpy: ReturnType<typeof vi.spyOn> | undefined;
    const wrappedConnect = async (...args: unknown[]) => {
      const conn = await realConnect(...args);
      if (holdNext) {
        holdNext = false;
        firstConnection = conn;
        firstCloseSpy = vi.spyOn(conn, "close");
        markConnected();
        await connectGate;
      }
      return conn;
    };
    const proxy = new Proxy(deps.lance, {
      get(target, prop) {
        if (prop === "connect") return wrappedConnect;
        return Reflect.get(target, prop, target);
      },
    }) as unknown as typeof lance;
    internals._loadDeps = async () => ({ lance: proxy, arrow: deps.arrow });

    const initPromise = store.init();
    await connected;
    expect(firstConnection).toBeDefined();
    store.close();
    releaseConnect();
    const result = await initPromise;
    await store.whenClosed();

    expect(result).toEqual({ needsReindex: false, reason: "lancedb init aborted by close" });
    expect(firstCloseSpy).toHaveBeenCalledTimes(1);
    expect((store as unknown as { conn?: lance.Connection }).conn).toBeUndefined();
    expect(store.isDegraded()).toBe(false);

    // The instance is reusable once the drain has completed.
    const retry = await store.init();
    expect(retry.needsReindex).toBe(false);
    expect(await store.countL0()).toBe(0);
    store.close();
    await store.whenClosed();
  });

  it("does not let a queued init reopen the store after close(); init(); close()", async () => {
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 0 });
    try {
      store.close();
      const initPromise = store.init();
      store.close();

      expect(await initPromise).toEqual({
        needsReindex: false,
        reason: "lancedb init aborted by close",
      });
      await store.whenClosed();
      expect((store as unknown as { conn?: lance.Connection }).conn).toBeUndefined();
      expect(await store.countL0()).toBe(0);

      const reopened = await store.init();
      expect(reopened.needsReindex).toBe(false);
      expect(await store.countL0()).toBe(0);
    } finally {
      store.close();
      await store.whenClosed();
    }
  });

  it("waits for an in-flight startup scan and stops it before follow-up stats work", async () => {
    const { LanceAutoMaintenance } = await import("./maintenance.js");
    let releaseScan!: () => void;
    const scanGate = new Promise<void>((resolve) => { releaseScan = resolve; });
    let scanEntered = false;
    let statsCalls = 0;
    const fakeTable = {
      listIndices: async () => {
        scanEntered = true;
        await scanGate;
        return [{ name: "l1_fts", indexType: "FTS", columns: ["fts_text"] }];
      },
      indexStats: async () => {
        statsCalls += 1;
        return { numUnindexedRows: 10, numIndexedRows: 0, indexType: "FTS" };
      },
    } as unknown as lance.Table;
    const optimizeSpy = vi.fn(async () => ({ optimizedTables: [], failedTables: [] }));
    const scheduler = new LanceAutoMaintenance({
      config: { afterWrites: 5, intervalMs: 0, minIntervalMs: 0, retryDelayMs: 20 },
      getWriteGeneration: () => 0,
      canRun: () => true,
      isReindexing: () => false,
      runOptimize: optimizeSpy,
      getHotTables: () => [["l1_records", fakeTable]],
    });
    try {
      scheduler.start();
      await waitFor(() => scanEntered);
      scheduler.stop();
      let idleResolved = false;
      const idle = scheduler.waitForIdle().then(() => { idleResolved = true; });
      await sleep(30);
      expect(idleResolved).toBe(false);
      releaseScan();
      await idle;
      expect(statsCalls).toBe(0);
      expect(optimizeSpy).not.toHaveBeenCalled();
    } finally {
      releaseScan();
      scheduler.stop();
    }
  });
});

describe("LanceDB S3 branch review hardening", () => {
  const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
  async function waitFor(cond: () => boolean, timeoutMs = 4000): Promise<void> {
    const deadline = Date.now() + timeoutMs;
    while (!cond()) {
      if (Date.now() > deadline) throw new Error("waitFor timed out");
      await sleep(20);
    }
  }

  it("sanitizes URIs with leading spaces or @ in passwords, treats file:// as local, and normalizes YAML/env aliases", () => {
    expect(isRemoteLanceUri("file:///tmp/lance")).toBe(false);
    expect(sanitizeLanceUri("  s3://ak:sk@bucket/prefix")).toBe("s3://***@bucket/prefix");
    expect(sanitizeLanceUri("s3://user:p@ss@bucket/prefix")).toBe("s3://***@bucket/prefix");

    const resolved = resolveLanceConnectionConfig(
      {
        storageOptions: {
          aws_endpoint: "http://yaml-minio:9000",
          aws_region: "eu-west-1",
          allowHttp: "false",
        },
      },
      {
        uri: "s3://bucket/prefix",
        endpoint: "http://env-minio:9000",
        region: "us-east-1",
        accessKeyId: "",
        secretAccessKey: "",
        sessionToken: "",
        allowHttp: "true",
        virtualHostedStyle: "",
      },
    );
    expect(resolved.safeEndpoint).toBe("http://yaml-minio:9000");
    expect(resolved.safeRegion).toBe("eu-west-1");
    expect(resolved.storageOptions).toEqual({
      endpoint: "http://yaml-minio:9000",
      region: "eu-west-1",
      allow_http: "false",
    });
  });

  it("runs periodic cleanupOlderThanDays even after write-threshold folds updated lastCompletedGen", async () => {
    const { LanceAutoMaintenance } = await import("./maintenance.js");
    const fakeTable = {
      listIndices: async () => [{ name: "l1_fts", indexType: "FTS", columns: ["fts_text"] }],
      indexStats: async () => ({ numUnindexedRows: 0, numIndexedRows: 10, indexType: "FTS" }),
    } as unknown as lance.Table;

    const calls: Array<{ indexFoldOnly?: boolean; cleanupOlderThanDays?: number }> = [];
    let writeGen = 0;
    const scheduler = new LanceAutoMaintenance({
      config: {
        afterWrites: 2,
        minIntervalMs: 0,
        intervalMs: 40,
        cleanupOlderThanDays: 7,
        retryDelayMs: 20,
      },
      getWriteGeneration: () => writeGen,
      canRun: () => true,
      isReindexing: () => false,
      runOptimize: async (opts) => {
        calls.push({ indexFoldOnly: opts.indexFoldOnly, cleanupOlderThanDays: opts.cleanupOlderThanDays });
        return { optimizedTables: ["l1_records", "l0_conversations"], failedTables: [] };
      },
      getHotTables: () => [["l1_records", fakeTable]],
    });
    scheduler.start();
    try {
      await sleep(25);
      writeGen = 1; scheduler.noteWrite();
      writeGen = 2; scheduler.noteWrite();
      await waitFor(() => calls.some((c) => c.cleanupOlderThanDays === 7));
      expect(calls[0]).toEqual({ indexFoldOnly: true, cleanupOlderThanDays: undefined });
      expect(calls.filter((c) => c.cleanupOlderThanDays === 7)).toHaveLength(1);
      // Once pruned and idle, subsequent interval ticks do not keep pruning.
      await sleep(120);
      expect(calls.filter((c) => c.cleanupOlderThanDays === 7)).toHaveLength(1);
    } finally {
      scheduler.stop();
      await scheduler.waitForIdle();
    }
  });

  it("applies exponential backoff when write-threshold folds repeatedly fail", async () => {
    const { LanceAutoMaintenance } = await import("./maintenance.js");
    const fakeTable = {
      listIndices: async () => [],
      indexStats: async () => undefined,
    } as unknown as lance.Table;

    const timestamps: number[] = [];
    let writeGen = 0;
    const scheduler = new LanceAutoMaintenance({
      config: { afterWrites: 1, minIntervalMs: 0, intervalMs: 0, retryDelayMs: 30 },
      getWriteGeneration: () => writeGen,
      canRun: () => true,
      isReindexing: () => false,
      runOptimize: async () => {
        timestamps.push(Date.now());
        return { optimizedTables: [], failedTables: ["l1_records"] };
      },
      getHotTables: () => [["l1_records", fakeTable]],
    });
    scheduler.start();
    try {
      await sleep(20);
      writeGen = 1; scheduler.noteWrite();
      await waitFor(() => timestamps.length >= 4);
      const d1 = timestamps[1] - timestamps[0];
      const d2 = timestamps[2] - timestamps[1];
      const d3 = timestamps[3] - timestamps[2];
      // Step 1 (~30ms) < Step 2 (~60ms) < Step 3 (~120ms)
      expect(d3).toBeGreaterThan(d1 * 2.2);
      expect(d3).toBeGreaterThan(d2 * 1.3);
    } finally {
      scheduler.stop();
      await scheduler.waitForIdle();
    }
  });

  it("does not trigger an extra write-threshold fold when fewer than afterWrites landed mid-pass", async () => {
    const { LanceAutoMaintenance } = await import("./maintenance.js");
    const fakeTable = {
      listIndices: async () => [],
      indexStats: async () => undefined,
    } as unknown as lance.Table;

    let releaseFirst!: () => void;
    const firstGate = new Promise<void>((resolve) => { releaseFirst = resolve; });
    let writeGen = 0;
    let calls = 0;
    const scheduler = new LanceAutoMaintenance({
      config: { afterWrites: 50, minIntervalMs: 0, intervalMs: 0, retryDelayMs: 25 },
      getWriteGeneration: () => writeGen,
      canRun: () => true,
      isReindexing: () => false,
      runOptimize: async () => {
        calls += 1;
        if (calls === 1) await firstGate;
        return { optimizedTables: ["l1_records"], failedTables: [] };
      },
      getHotTables: () => [["l1_records", fakeTable]],
    });
    scheduler.start();
    try {
      await sleep(20);
      writeGen = 50; scheduler.noteWrite();
      await waitFor(() => calls === 1);
      // Only 1 write lands during the pass (< afterWrites=50).
      writeGen = 51; scheduler.noteWrite();
      releaseFirst();
      await sleep(100);
      expect(calls).toBe(1);
    } finally {
      releaseFirst();
      scheduler.stop();
      await scheduler.waitForIdle();
    }
  });

  it("propagates checkoutLatest failures during strict metadata refresh instead of returning stale state", async () => {
    const dir = freshDir();
    const store = new LanceMemoryStore({ uri: dir, dimensions: 3, autoOptimize: { enabled: false } });
    await store.init({ provider: "openai", model: "m1" });
    try {
      const metaTable = (store as unknown as { metaTable: lance.Table }).metaTable;
      vi.spyOn(metaTable, "checkoutLatest").mockRejectedValueOnce(new Error("S3 503 SlowDown"));
      const metaStore = (store as unknown as { embeddingMeta: { read: () => Promise<unknown> } }).embeddingMeta;
      await expect(metaStore.read()).rejects.toThrow("S3 503 SlowDown");
    } finally {
      store.close();
      await store.whenClosed();
    }
  });

  it("throws when local _memory_meta table write fails instead of silently diverging with embedding_meta.json", async () => {
    const dir = freshDir();
    const store = new LanceMemoryStore({ uri: dir, dimensions: 3, autoOptimize: { enabled: false } });
    await store.init({ provider: "openai", model: "m1" });
    try {
      const metaTable = (store as unknown as { metaTable: lance.Table }).metaTable;
      vi.spyOn(metaTable, "mergeInsert").mockReturnValueOnce({
        whenMatchedUpdateAll() { return this; },
        whenNotMatchedInsertAll() { return this; },
        async execute() { throw new Error("disk full on _memory_meta"); },
      } as never);
      const metaStore = (store as unknown as {
        embeddingMeta: { write: (m: unknown) => Promise<void>; hasPending: () => boolean };
      }).embeddingMeta;
      await expect(
        metaStore.write({ provider: "openai", model: "m1", dimensions: 3, pendingReindex: true, pendingReason: "test" }),
      ).rejects.toThrow("disk full on _memory_meta");
      expect(metaStore.hasPending()).toBe(false);
    } finally {
      store.close();
      await store.whenClosed();
    }
  });

  it("re-reads remote embedding metadata before refusing a dataset during concurrent cold start", async () => {
    const dir = freshDir();
    const seed = new LanceMemoryStore({ uri: dir, dimensions: 3, autoOptimize: { enabled: false } });
    await seed.init({ provider: "openai", model: "m1" });
    const cleanupConn = await lance.connect(dir);
    try {
      const meta = await cleanupConn.openTable("_memory_meta");
      await meta.delete("key = 'embedding'");
    } finally {
      cleanupConn.close();
    }
    seed.close();
    await seed.whenClosed();

    const originalConnect = lance.connect;
    const connectSpy = vi.spyOn(lance, "connect").mockImplementationOnce(
      (async (_uri: unknown, opts?: unknown) =>
        originalConnect(dir, { readConsistencyInterval: (opts as { readConsistencyInterval?: number } | undefined)?.readConsistencyInterval })) as typeof lance.connect,
    );
    const remote = new LanceMemoryStore({
      uri: "s3://test-bucket/concurrent-cold-start",
      dimensions: 3,
      readConsistencyIntervalMs: 0,
      autoOptimize: { enabled: false },
    });
    const metaStore = (remote as unknown as { embeddingMeta: { read: () => Promise<unknown> } }).embeddingMeta;
    const origRead = metaStore.read.bind(metaStore);
    let firstRead = true;
    metaStore.read = async () => {
      const res = await origRead();
      if (firstRead) {
        firstRead = false;
        // Peer finishes cold-start init (writing _memory_meta) and inserts a row
        // before our countRows() executes.
        const peer = new LanceMemoryStore({ uri: dir, dimensions: 3, autoOptimize: { enabled: false } });
        await peer.init({ provider: "openai", model: "m1" });
        await peer.upsertL1(l1("peer-row", new Date().toISOString()), new Float32Array([1, 0, 0]));
        peer.close();
        await peer.whenClosed();
      }
      return res;
    };
    try {
      const res = await remote.init({ provider: "openai", model: "m1" });
      expect(remote.isDegraded()).toBe(false);
      expect(res.needsReindex).toBe(false);
    } finally {
      connectSpy.mockRestore();
      remote.close();
      await remote.whenClosed();
    }
  });

  it("allows a fresh init() after close(); init(); close() while the first close drain is still pending", async () => {
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 0, autoOptimize: { enabled: false } });
    await store.init();
    let releaseDrain!: () => void;
    const drainGate = new Promise<void>((resolve) => { releaseDrain = resolve; });
    (store as unknown as { maintenanceQueue: Promise<void> }).maintenanceQueue = drainGate;

    try {
      store.close();
      const abortedInit = store.init();
      store.close();
      const freshInit = store.init();
      releaseDrain();

      expect(freshInit).not.toBe(abortedInit);
      const [r1, r2] = await Promise.all([abortedInit, freshInit]);
      expect(r1).toEqual({ needsReindex: false, reason: "lancedb init aborted by close" });
      expect(r2).toEqual({ needsReindex: false, reason: undefined });
      expect(store.isDegraded()).toBe(false);
      expect(await store.countL0()).toBe(0);
    } finally {
      releaseDrain();
      store.close();
      await store.whenClosed();
    }
  });

  it("fails fast in _openOrCreateTable on deterministic S3 403 AccessDenied errors", async () => {
    let openCalls = 0;
    let createCalls = 0;
    const fakeConn = {
      async openTable() {
        openCalls += 1;
        throw new Error("S3 error: HTTP 403 Forbidden (AccessDenied)");
      },
      async createEmptyTable() {
        createCalls += 1;
        throw new Error("S3 error: HTTP 403 Forbidden (AccessDenied)");
      },
      close() {},
    };
    const connectSpy = vi.spyOn(lance, "connect").mockResolvedValueOnce(fakeConn as never);
    const store = new LanceMemoryStore({
      uri: "s3://test-bucket/access-denied",
      dimensions: 0,
      autoOptimize: { enabled: false },
    });
    try {
      const res = await store.init();
      expect(store.isDegraded()).toBe(true);
      expect(res.reason).toContain("403");
      expect(openCalls).toBe(1);
      expect(createCalls).toBe(0);
    } finally {
      connectSpy.mockRestore();
      store.close();
      await store.whenClosed();
    }
  });

  it("StorePool does not schedule background reindex when closeAll() arrives during init()", async () => {
    const dataDir = freshDir();
    const logger = { debug: () => {}, info: () => {}, warn: () => {}, error: () => {} };
    const cfg = parseConfig({
      storeBackend: "lancedb",
      embedding: {
        enabled: true,
        provider: "openai",
        baseUrl: "https://example.invalid/v1",
        apiKey: "test-key",
        model: "m2",
        dimensions: 3,
      },
    });
    const pool = new StorePool({ mode: "lancedb", memoryCfg: cfg, dataDir, logger });
    pool.setGraceCloseDelay(0);
    const internals = pool as unknown as {
      createLanceStore: (instanceId: string) => Promise<unknown>;
    };
    let releaseInit!: () => void;
    const initGate = new Promise<void>((resolve) => { releaseInit = resolve; });
    let initEntered = false;
    let reindexCalls = 0;
    const fakeStore = {
      init: async () => {
        initEntered = true;
        await initGate;
        return { needsReindex: true, reason: "model changed" };
      },
      reindexAll: async () => {
        reindexCalls += 1;
        return { l1Count: 0, l0Count: 0 };
      },
      close: () => {},
      whenClosed: async () => {},
      isDegraded: () => false,
    };
    const fakeEmbedding = {
      getProviderInfo: () => ({ provider: "openai", model: "m2" }),
      getDimensions: () => 3,
      embed: async () => new Float32Array([0, 1, 0]),
    };
    internals.createLanceStore = async () => ({ store: fakeStore, embedding: fakeEmbedding });

    const getPromise = pool.getStore("inst-closing-reindex", null).catch((err) => err);
    await waitFor(() => initEntered);
    const closePromise = pool.closeAll();
    releaseInit();

    const err = await getPromise;
    await closePromise;
    expect(err).toBeInstanceOf(Error);
    expect(reindexCalls).toBe(0);
  });
});

interface FakeEntry { value: string; expiresAt: number }

/** Shared in-memory state simulating ONE Redis server (key space + pub/sub bus). */
class FakeRedisServer {
  entries = new Map<string, FakeEntry>();
  clients: FakeRedisClient[] = [];
  failCommands = false;

  getEntry(key: string): FakeEntry | undefined {
    const e = this.entries.get(key);
    if (e && e.expiresAt <= Date.now()) {
      this.entries.delete(key);
      return undefined;
    }
    return e;
  }

  runScript(name: string, callArgs: unknown[]): number {
    if (this.failCommands) throw new Error("ECONNREFUSED mock redis outage");
    const numKeys = Number(callArgs[0]);
    const keys = callArgs.slice(1, 1 + numKeys).map(String);
    const value = String(callArgs[numKeys + 2]);
    const duration = Number(callArgs[numKeys + 3]);

    if (name === "acquireLock") {
      for (const k of keys) if (this.getEntry(k)) return 0;
      for (const k of keys) this.entries.set(k, { value, expiresAt: Date.now() + duration });
      return keys.length;
    }
    if (name === "extendLock") {
      for (const k of keys) {
        const e = this.getEntry(k);
        if (!e || e.value !== value) return 0;
      }
      for (const k of keys) this.entries.set(k, { value, expiresAt: Date.now() + duration });
      return keys.length;
    }
    if (name === "releaseLock") {
      let count = 0;
      for (const k of keys) {
        const e = this.getEntry(k);
        if (e && e.value === value) {
          this.entries.delete(k);
          count += 1;
        }
      }
      return count;
    }
    throw new Error(`unexpected script ${name}`);
  }
}

class FakeRedisClient {
  subscribeCalls = 0;
  quitCalled = false;
  closed = false;
  private channels = new Set<string>();
  private listeners = new Map<string, Array<(...args: unknown[]) => void>>();

  constructor(private readonly server: FakeRedisServer) {
    server.clients.push(this);
  }

  defineCommand(name: string, _def: { lua: string }): void {
    (this as unknown as Record<string, unknown>)[name] = (...args: unknown[]) =>
      Promise.resolve(this.server.runScript(name, args));
  }

  set(..._args: Array<string | number>): Promise<unknown> {
    return Promise.resolve("OK");
  }
  eval(..._args: unknown[]): Promise<unknown> {
    return Promise.resolve(0);
  }

  duplicate(_opts?: { enableOfflineQueue?: boolean }): FakeRedisClient {
    return new FakeRedisClient(this.server);
  }

  on(event: string, cb: (...args: unknown[]) => void): this {
    const arr = this.listeners.get(event) ?? [];
    arr.push(cb);
    this.listeners.set(event, arr);
    return this;
  }

  subscribe(channel: string): Promise<unknown> {
    this.subscribeCalls += 1;
    this.channels.add(channel);
    return Promise.resolve(this.channels.size);
  }

  unsubscribe(channel?: string): Promise<unknown> {
    if (channel) this.channels.delete(channel);
    else this.channels.clear();
    return Promise.resolve(this.channels.size);
  }

  async publish(channel: string, message: string): Promise<number> {
    if (this.server.failCommands) throw new Error("mock redis publish outage");
    let receivers = 0;
    for (const c of this.server.clients) {
      if (c.channels.has(channel) && !c.closed) {
        receivers += 1;
        const cbs = c.listeners.get("message") ?? [];
        queueMicrotask(() => {
          if (!c.closed) for (const cb of cbs) cb(channel, message);
        });
      }
    }
    return receivers;
  }

  async quit(): Promise<string> {
    this.closed = true;
    this.quitCalled = true;
    return "OK";
  }

  disconnect(): void {
    this.closed = true;
  }
}

const asRedisLike = (c: FakeRedisClient) => c as unknown as RedisLikeClient;
const baseClusterOpts = { enabled: true, lockWaitMs: 150, pubsub: true, refreshDebounceMs: 20, publishThrottleMs: 10 };

async function makeTestCoordinator(
  server: FakeRedisServer,
  uri: string,
  opts: Record<string, unknown> = {},
): Promise<LanceRedisCoordinator> {
  const { LanceRedisCoordinator } = await import("./redis-coordination.js");
  const coord = new LanceRedisCoordinator({
    uri,
    options: { ...baseClusterOpts, ...opts },
    client: asRedisLike(new FakeRedisClient(server)),
  });
  await coord.init();
  return coord;
}

function injectClusterForTest(
  store: LanceMemoryStore,
  coord: LanceRedisCoordinator | undefined,
  opts: Record<string, unknown>,
): void {
  (store as unknown as { clusterOptions?: unknown; clusterCoord?: unknown }).clusterOptions = opts;
  (store as unknown as { clusterOptions?: unknown; clusterCoord?: unknown }).clusterCoord = coord;
}

describe("LanceRedisCoordinator & cluster store integration", () => {
  afterEach(() => {
    // clear any shared client mocks
    vi.restoreAllMocks();
  });
  const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

  it("config requires remote URI when cluster.enabled is true, and maps cluster options", async () => {
    const { resolveLanceClusterOptions } = await import("./redis-coordination.js");
    expect(() => parseConfig({
      storeBackend: "lancedb",
      lancedb: { uri: "/tmp/local-lance", cluster: { enabled: true } },
    })).toThrow(/remote shared URI/);
    // Omitted uri defaults to local disk → also rejected.
    expect(() => parseConfig({
      storeBackend: "lancedb",
      lancedb: { cluster: { enabled: true } },
    })).toThrow(/remote shared URI/);

    const cfg = parseConfig({
      storeBackend: "lancedb",
      lancedb: { uri: "s3://bucket/prefix", cluster: { enabled: true, lockWrites: true, failureMode: "fail" } },
    });
    expect(cfg.lancedb?.cluster?.enabled).toBe(true);
    expect(resolveLanceClusterOptions(cfg.lancedb?.cluster)).toMatchObject({
      enabled: true, lockWrites: true, failureMode: "fail",
    });

    expect(() => new LanceMemoryStore({
      uri: freshDir(), dimensions: 3, cluster: { enabled: true },
    })).toThrow(/remote shared URI/);
  });

  it("real Redlock mutual exclusion over shared Redis: contention vs redis-error classification", async () => {
    const server = new FakeRedisServer();
    const uri = "s3://lance-cluster-test/blocks";
    const c1 = await makeTestCoordinator(server, uri, { pubsub: false });
    const c2 = await makeTestCoordinator(server, uri, { pubsub: false });
    try {
      let innerResult: unknown;
      const r1 = await c1.runExclusive("profiles", { ttlMs: 5000, waitMs: 0 }, async () => {
        innerResult = await c2.runExclusive("profiles", { ttlMs: 5000, waitMs: 0 }, async () => "should-not-run");
        return "outer-done";
      });
      expect(r1).toEqual({ ran: true, value: "outer-done" });
      expect(innerResult).toEqual({ ran: false, reason: "contention" });

      // After release, another process can acquire cleanly.
      const r2 = await c2.runExclusive("profiles", { ttlMs: 5000, waitMs: 0 }, async () => "c2-after");
      expect(r2).toEqual({ ran: true, value: "c2-after" });

      // Business error propagates unchanged.
      await expect(c1.runExclusive("profiles", { ttlMs: 5000 }, async () => {
        throw new Error("biz-conflict");
      })).rejects.toThrow("biz-conflict");

      // Redis outage is classified separately from contention.
      server.failCommands = true;
      const rErr = await c1.runExclusive("profiles", { ttlMs: 5000, waitMs: 0 }, async () => "never");
      expect(rErr).toEqual({ ran: false, reason: "redis-error" });
    } finally {
      await c1.close();
      await c2.close();
    }
  });

  it("optimize uses non-blocking global maintenance lock and is fail-closed on Redis outage", async () => {
    const server = new FakeRedisServer();
    const uri = "s3://bucket-maint/dataset";
    const coord = await makeTestCoordinator(server, uri, { pubsub: false });
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 3, autoOptimize: { enabled: false } });
    await store.init();
    injectClusterForTest(store, coord, { enabled: true, failureMode: "bypass" });

    const internals = store as unknown as { l1: lance.Table };
    const nativeSpy = vi.spyOn(internals.l1, "optimize").mockResolvedValue({} as never);

    try {
      // Another node holds maint lock → this node's optimize must SKIP without touching tables.
      await coord.runExclusive("maint", { ttlMs: 5000, waitMs: 0 }, async () => {
        const skipped = await store.optimize();
        expect(skipped.skipped).toBe(true);
        expect(skipped.optimizedTables).toEqual([]);
      });
      expect(nativeSpy).not.toHaveBeenCalled();

      // Once lock free, optimize runs normally.
      const normal = await store.optimize({ indexFoldOnly: true, targets: ["L1"] });
      expect(normal.skipped).toBeUndefined();
      expect(normal.optimizedTables).toContain("l1_records");
      expect(nativeSpy).toHaveBeenCalledTimes(1);

      // Redis outage → maintenance is fail-closed (never bare-runs optimize).
      nativeSpy.mockClear();
      server.failCommands = true;
      const failClosed = await store.optimize({ indexFoldOnly: true, targets: ["L1"] });
      expect(failClosed.skipped).toBe(true);
      expect(nativeSpy).not.toHaveBeenCalled();
    } finally {
      store.close();
      await coord.close();
    }
  });

  it("syncProfiles cross-node lock: never bypasses contention, bypasses Redis outage per failureMode", async () => {
    const server = new FakeRedisServer();
    const uri = "s3://bucket-prof/dataset";
    const coord = await makeTestCoordinator(server, uri, { pubsub: false, lockWaitMs: 80 });

    // Lock-level behavior via coordinator + _withClusterLock wrapper on a local store:
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 0 });
    await store.init();
    try {
      // 1) Contention: another holder keeps profiles lock → syncProfiles throws and never writes.
      injectClusterForTest(store, coord, { enabled: true, lockProfiles: true, failureMode: "bypass" });
      await coord.runExclusive("profiles", { ttlMs: 5000, waitMs: 0 }, async () => {
        await expect(store.syncProfiles([{
          id: "p1", type: "l2", filename: "a.md", content: "x", contentMd5: "h", version: 1, createdAtMs: 1, updatedAtMs: 1,
        }])).rejects.toThrow(/busy after wait timeout/);
      });
      expect((await store.queryProfiles({})).length).toBe(0);

      // 2) Redis outage with failureMode: "bypass" → falls back to local lock + DB write and succeeds.
      server.failCommands = true;
      await store.syncProfiles([{
        id: "p1", type: "l2", filename: "a.md", content: "fallback-ok", contentMd5: "h", version: 1, createdAtMs: 1, updatedAtMs: 1,
      }]);
      const rows = await store.queryProfiles({});
      expect(rows).toHaveLength(1);
      expect(rows[0].content).toBe("fallback-ok");

      // 3) Redis outage with failureMode: "fail" → rejects.
      injectClusterForTest(store, coord, { enabled: true, lockProfiles: true, failureMode: "fail" });
      await expect(store.syncProfiles([{
        id: "p2", type: "l2", filename: "b.md", content: "y", contentMd5: "h", version: 1, createdAtMs: 1, updatedAtMs: 1,
      }])).rejects.toThrow(/failureMode=fail/);
    } finally {
      store.close();
      await coord.close();
    }
  });

  it("Pub/Sub change notices use a dedicated subscription connection and ignore self-origin", async () => {
    const server = new FakeRedisServer();
    const uri = "s3://bucket-pubsub/dataset";
    const cmdClientA = new FakeRedisClient(server);
    const { LanceRedisCoordinator } = await import("./redis-coordination.js");
    const ca = new LanceRedisCoordinator({ uri, options: baseClusterOpts, client: asRedisLike(cmdClientA) });
    await ca.init();
    const cb = await makeTestCoordinator(server, uri, { pubsub: true });
    const cbOther = await makeTestCoordinator(server, "s3://bucket-pubsub/other-dataset", { pubsub: true });

    const receivedB: number[] = [];
    let receivedOther = 0;
    cb.onChangeNotice((gen) => receivedB.push(gen));
    cbOther.onChangeNotice(() => { receivedOther += 1; });

    try {
      // ca receives its OWN writes? Should be ignored by self-origin check.
      let selfReceived = 0;
      ca.onChangeNotice(() => { selfReceived += 1; });

      expect(cmdClientA.subscribeCalls).toBe(0); // command client never runs SUBSCRIBE
      ca.publishChange(42);
      await sleep(60);
      expect(receivedB).toEqual([42]);
      expect(selfReceived).toBe(0);
      expect(receivedOther).toBe(0);
    } finally {
      await ca.close();
      await cb.close();
      await cbOther.close();
    }
  });

  it("owned Redis connections and subscriptions are closed on close()", async () => {
    const server = new FakeRedisServer();
    const c1 = new FakeRedisClient(server);
    const { LanceRedisCoordinator } = await import("./redis-coordination.js");
    const coord = new LanceRedisCoordinator({ uri: "s3://b/d", options: baseClusterOpts, client: asRedisLike(c1) });
    await coord.init();
    const subClient = server.clients.find((c) => c !== c1)!;
    expect(subClient).toBeTruthy();

    await coord.close();
    expect(subClient.closed).toBe(true);
    expect(c1.closed).toBe(false); // injected client not owned → not quit
    // Close is idempotent.
    await coord.close();
  });
});

const REDIS_TEST_URL = process.env.REDIS_TEST_URL;

describe.skipIf(!REDIS_TEST_URL)("LanceRedisCoordinator real Redis integration", () => {
  const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

  it("real Redlock Lua locks, Pub/Sub delivery on duplicate connection, and redis-error classification", async () => {
    const { LanceRedisCoordinator } = await import("./redis-coordination.js");
    const redisUrl = REDIS_TEST_URL!;
    const prefix = `it:${Date.now()}`;
    const opts = {
      enabled: true, redisUrl, keyPrefix: prefix, pubsub: true,
      refreshDebounceMs: 20, publishThrottleMs: 10, lockWaitMs: 200,
    };
    const c1 = new LanceRedisCoordinator({ uri: "s3://real-redis-test/dataset", options: opts });
    const c2 = new LanceRedisCoordinator({ uri: "s3://real-redis-test/dataset", options: opts });
    await Promise.all([c1.init(), c2.init()]);
    try {
      let nested: unknown;
      const r1 = await c1.runExclusive("profiles", { ttlMs: 5000, waitMs: 0 }, async () => {
        nested = await c2.runExclusive("profiles", { ttlMs: 5000, waitMs: 0 }, async () => "should-not-run");
        return "real-redis-ok";
      });
      expect(r1).toEqual({ ran: true, value: "real-redis-ok" });
      expect(nested).toEqual({ ran: false, reason: "contention" });

      const r2 = await c2.runExclusive("profiles", { ttlMs: 5000, waitMs: 0 }, async () => "after-release");
      expect(r2).toEqual({ ran: true, value: "after-release" });

      const got2: number[] = [];
      let selfGot = 0;
      c2.onChangeNotice((g) => got2.push(g));
      c1.onChangeNotice(() => { selfGot += 1; });
      c1.publishChange(77);
      const deadline = Date.now() + 3000;
      while (got2.length === 0 && Date.now() < deadline) await sleep(20);
      expect(got2).toEqual([77]);
      expect(selfGot).toBe(0);
    } finally {
      await c1.close();
      await c2.close();
    }

    // Unreachable Redis: fail-closed with redis-error classification.
    const cDown = new LanceRedisCoordinator({
      uri: "s3://real-redis-test/dataset",
      options: { enabled: true, redisUrl: "redis://127.0.0.1:1/0", keyPrefix: prefix, pubsub: false, lockWaitMs: 0 },
    });
    try { await cDown.init(); } catch { /* connection is lazy for command-only client */ }
    try {
      const rDown = await cDown.runExclusive("maint", { waitMs: 0 }, async () => "never");
      expect(rDown.ran).toBe(false);
      if (!rDown.ran) expect(rDown.reason).toBe("redis-error");
    } finally {
      await cDown.close();
    }
  });

  it.skipIf(!process.env.LANCEDB_S3_TEST_URI)(
    "real S3 + real Redis: two store instances prevent duplicate profile first-insert and single-flight maintenance",
    async () => {
      const baseUri = process.env.LANCEDB_S3_TEST_URI!;
      const runUri = joinLanceUri(baseUri, `it-real-redis-${Date.now()}`);
      const resolved = resolveLanceConnectionConfig({ uri: runUri });
      const prefix = `it:s3:${Date.now()}`;
      const mk = () => new LanceMemoryStore({
        uri: runUri,
        dimensions: 4,
        storageOptions: resolved.storageOptions,
        readConsistencyIntervalMs: resolved.readConsistencyIntervalMs,
        cluster: {
          enabled: true, redisUrl: REDIS_TEST_URL!, keyPrefix: prefix,
          lockProfiles: true, lockWaitMs: 5000, pubsub: true,
          refreshDebounceMs: 20, publishThrottleMs: 10,
        },
      });
      const s1 = mk();
      const s2 = mk();
      try {
        await Promise.all([
          s1.init({ provider: "openai", model: "test-real-redis" }),
          s2.init({ provider: "openai", model: "test-real-redis" }),
        ]);
        const rec = (content: string) => ({
          id: "real-redis-first", type: "l2" as const, filename: "p.md",
          content, contentMd5: content, teamId: "t1", agentId: "a1", userId: "u1",
          version: 1, createdAtMs: 1, updatedAtMs: 1,
        });
        const outcomes = await Promise.allSettled([
          s1.syncProfiles([{ ...rec("s1-a"), baselineVersion: 0 }]),
          s2.syncProfiles([{ ...rec("s2-a"), baselineVersion: 0 }]),
          s1.syncProfiles([{ ...rec("s1-b"), baselineVersion: 0 }]),
          s2.syncProfiles([{ ...rec("s2-b"), baselineVersion: 0 }]),
        ]);
        expect(outcomes.some((o) => o.status === "fulfilled")).toBe(true);
        const profiles = await s1.queryProfiles({ pathPrefix: "p.md" });
        expect(profiles.filter((p) => p.id === "real-redis-first")).toHaveLength(1);

        // Separate coordinator acts as another cluster node holding the global maintenance lock.
        const { LanceRedisCoordinator } = await import("./redis-coordination.js");
        const holder = new LanceRedisCoordinator({
          uri: runUri,
          options: { enabled: true, redisUrl: REDIS_TEST_URL!, keyPrefix: prefix, pubsub: false },
        });
        await holder.init();
        try {
          await holder.runExclusive("maint", { ttlMs: 5000, waitMs: 0 }, async () => {
            const skipped = await s2.optimize();
            expect(skipped.skipped).toBe(true);
            expect(skipped.optimizedTables).toEqual([]);
          });
          const res = await s1.optimize({ indexFoldOnly: true, targets: ["L1", "L0"] });
          expect(res.failedTables).toEqual([]);
          expect(res.skipped).toBeUndefined();
          expect(res.optimizedTables).toEqual(expect.arrayContaining(["l1_records", "l0_conversations"]));
        } finally {
          await holder.close();
        }
      } finally {
        s1.close();
        s2.close();
      }
    },
  );
});

describe("LanceDB cluster review hardening", () => {
  const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
  async function waitFor(cond: () => boolean, timeoutMs = 4000): Promise<void> {
    const deadline = Date.now() + timeoutMs;
    while (!cond()) {
      if (Date.now() > deadline) throw new Error("waitFor timed out");
      await sleep(20);
    }
  }

  it("leaves config.lancedb undefined for non-lancedb configs and accepts LANCEDB_URI env with cluster.enabled while rejecting file://", () => {
    const plain = parseConfig({});
    expect(plain.lancedb).toBeUndefined();

    expect(() => parseConfig({
      storeBackend: "lancedb",
      lancedb: { uri: "file:///tmp/local-lance", cluster: { enabled: true } },
    })).toThrow(/remote shared URI/);

    const prevUri = process.env.LANCEDB_URI;
    process.env.LANCEDB_URI = "s3://env-bucket/shared-prefix";
    try {
      const envCfg = parseConfig({
        storeBackend: "lancedb",
        lancedb: { cluster: { enabled: true } },
      });
      expect(envCfg.lancedb?.cluster?.enabled).toBe(true);
    } finally {
      if (prevUri === undefined) delete process.env.LANCEDB_URI;
      else process.env.LANCEDB_URI = prevUri;
    }
  });

  it("normalizes URI trailing slashes, whitespace, and credentials before computing datasetHash", async () => {
    const { LanceRedisCoordinator } = await import("./redis-coordination.js");
    const c1 = new LanceRedisCoordinator({ uri: "s3://bucket/prefix", options: { enabled: true } });
    const c2 = new LanceRedisCoordinator({ uri: "  s3://ak:sk@bucket/prefix/  ", options: { enabled: true } });
    expect(c1.datasetHash).toBe(c2.datasetHash);
  });

  it("passes configured Redis db to Redlock Lua scripts instead of always selecting db 0", async () => {
    const server = new FakeRedisServer();
    const seenDbs: number[] = [];
    const origRunScript = server.runScript.bind(server);
    server.runScript = (name, callArgs) => {
      const numKeys = Number(callArgs[0]);
      seenDbs.push(Number(callArgs[numKeys + 1]));
      return origRunScript(name, callArgs);
    };
    const coord = await makeTestCoordinator(server, "s3://db-test/ds", { pubsub: false, redisDb: 3 });
    const coordUrl = await makeTestCoordinator(server, "s3://db-test/ds2", {
      pubsub: false,
      redisUrl: "redis://127.0.0.1:6379/5",
    });
    try {
      await coord.runExclusive("profiles", { ttlMs: 5000, waitMs: 0 }, async () => "ok");
      await coordUrl.runExclusive("profiles", { ttlMs: 5000, waitMs: 0 }, async () => "ok");
      expect(seenDbs).toContain(3);
      expect(seenDbs).toContain(5);
      expect(seenDbs).not.toContain(0);
    } finally {
      await coord.close();
      await coordUrl.close();
    }
  });

  it("returns success instead of throwing when lock release fails after routine already committed", async () => {
    const server = new FakeRedisServer();
    const coord = await makeTestCoordinator(server, "s3://release-fail/ds", { pubsub: false });
    try {
      const res = await coord.runExclusive("profiles", { ttlMs: 5000, waitMs: 0 }, async () => {
        // Simulate Redis going down after the routine succeeds, right before Redlock release().
        server.failCommands = true;
        return "committed-value";
      });
      expect(res).toEqual({ ran: true, value: "committed-value" });
    } finally {
      server.failCommands = false;
      await coord.close();
    }
  });

  it("uses full waitMs budget for Redlock retryCount instead of halving it", async () => {
    const { LanceRedisCoordinator } = await import("./redis-coordination.js");
    const server = new FakeRedisServer();
    let seenSettings: Record<string, unknown> | undefined;
    const fakeRedlock = {
      async using<T>(
        _resources: string[],
        _duration: number,
        settingsOrRoutine: Record<string, unknown> | ((s: AbortSignal) => Promise<T>),
        optionalRoutine?: (s: AbortSignal) => Promise<T>,
      ): Promise<T> {
        if (typeof settingsOrRoutine !== "function") seenSettings = settingsOrRoutine;
        const fn = optionalRoutine ?? (settingsOrRoutine as (s: AbortSignal) => Promise<T>);
        return fn(new AbortController().signal);
      },
    };
    const coord = new LanceRedisCoordinator({
      uri: "s3://retry-budget/ds",
      options: { enabled: true, pubsub: false, lockWaitMs: 500 },
      client: asRedisLike(new FakeRedisClient(server)),
      redlock: fakeRedlock as never,
    });
    await coord.init();
    try {
      await coord.runExclusive("profiles", { waitMs: 500 }, async () => "ok");
      expect(Number(seenSettings?.retryCount)).toBeGreaterThanOrEqual(5);
    } finally {
      await coord.close();
    }
  });

  it("publishes the latest writeGen on trailing throttle edge and recovers Pub/Sub when Redis reconnects", async () => {
    const server = new FakeRedisServer();
    const { LanceRedisCoordinator } = await import("./redis-coordination.js");
    const uri = "s3://pubsub-recover/ds";

    // Receiver fails initial subscribe once, then recovers when command client emits 'ready'.
    const recvClient = new FakeRedisClient(server);
    let failFirstDuplicateSub = true;
    const origDup = recvClient.duplicate.bind(recvClient);
    recvClient.duplicate = (opts) => {
      const sub = origDup(opts);
      if (failFirstDuplicateSub) {
        failFirstDuplicateSub = false;
        sub.subscribe = async () => { throw new Error("initial redis down"); };
      }
      return sub;
    };
    const recv = new LanceRedisCoordinator({
      uri,
      options: { enabled: true, pubsub: true, publishThrottleMs: 40 },
      client: asRedisLike(recvClient),
    });
    const received: number[] = [];
    recv.onChangeNotice((g) => received.push(g));
    await recv.init();

    // Simulate ioredis reconnecting and emitting 'ready'.
    const readyListeners = (recvClient as unknown as { listeners: Map<string, Array<() => void>> }).listeners.get("ready") ?? [];
    for (const cb of readyListeners) cb();
    await sleep(30);

    const sender = await makeTestCoordinator(server, uri, { pubsub: true, publishThrottleMs: 40 });
    try {
      // Burst writes: gen=1 publishes immediately; 2, 3, 99 are throttled → trailing edge MUST publish 99.
      sender.publishChange(1);
      sender.publishChange(2);
      sender.publishChange(3);
      sender.publishChange(99);
      await waitFor(() => received.includes(99));
      expect(received).toEqual([1, 99]);
    } finally {
      await sender.close();
      await recv.close();
    }
  });

  it("stops remaining table optimizations when Redlock AbortSignal aborts mid-optimize", async () => {
    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 0, autoOptimize: { enabled: false } });
    await store.init();
    const internals = store as unknown as { l1: lance.Table; l0: lance.Table };
    const controller = new AbortController();
    const fakeCoord = {
      async runExclusive<T>(_scope: string, _opts: unknown, fn: (sig: AbortSignal) => Promise<T>) {
        return { ran: true as const, value: await fn(controller.signal) };
      },
      publishChange() {},
      async close() {},
    };
    injectClusterForTest(store, fakeCoord as unknown as LanceRedisCoordinator, { enabled: true });

    const l1Spy = vi.spyOn(internals.l1, "optimize").mockImplementation(async () => {
      controller.abort();
      return {} as never;
    });
    const l0Spy = vi.spyOn(internals.l0, "optimize").mockResolvedValue({} as never);
    try {
      const res = await store.optimize({ indexFoldOnly: true, targets: ["L1", "L0"] });
      expect(l1Spy).toHaveBeenCalledTimes(1);
      expect(l0Spy).not.toHaveBeenCalled();
      expect(res.optimizedTables).toEqual(["l1_records"]);
    } finally {
      store.close();
      await store.whenClosed();
    }
  });

  it("syncProfiles and deleteProfiles publish change notices and deleteProfiles respects the profiles cluster lock", async () => {
    const server = new FakeRedisServer();
    const uri = "s3://profile-pubsub/ds";
    const coord = await makeTestCoordinator(server, uri, { pubsub: true, lockWaitMs: 80, publishThrottleMs: 10 });
    const peer = await makeTestCoordinator(server, uri, { pubsub: true });
    const notices: number[] = [];
    peer.onChangeNotice((g) => notices.push(g));

    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 0, autoOptimize: { enabled: false } });
    await store.init();
    injectClusterForTest(store, coord, { enabled: true, lockProfiles: true, failureMode: "fail" });
    try {
      await store.syncProfiles([{
        id: "p-pub", type: "l2", filename: "pub.md", content: "v1", contentMd5: "h1",
        version: 1, createdAtMs: 1, updatedAtMs: 1,
      }]);
      await waitFor(() => notices.length >= 1);
      const afterSync = notices.length;

      // While another node holds 'profiles' lock, deleteProfiles must not delete the row.
      await peer.runExclusive("profiles", { ttlMs: 5000, waitMs: 0 }, async () => {
        await store.deleteProfiles(["p-pub"]);
      });
      expect((await store.queryProfiles({})).map((p) => p.id)).toEqual(["p-pub"]);

      // Once released, deleteProfiles succeeds and publishes a change notice.
      await store.deleteProfiles(["p-pub"]);
      expect(await store.queryProfiles({})).toEqual([]);
      await waitFor(() => notices.length > afterSync);
    } finally {
      store.close();
      await store.whenClosed();
      await coord.close();
      await peer.close();
    }
  });

  it("auto-maintenance retries after Redis-outage skip instead of advancing baseline like contention skip", async () => {
    const { LanceAutoMaintenance } = await import("./maintenance.js");
    const fakeTable = {
      listIndices: async () => [{ name: "l1_fts", indexType: "FTS", columns: ["fts_text"] }],
      indexStats: async () => ({ numUnindexedRows: 5, numIndexedRows: 5, indexType: "FTS" }),
    } as unknown as lance.Table;

    let attempts = 0;
    const scheduler = new LanceAutoMaintenance({
      config: { afterWrites: 5, intervalMs: 0, minIntervalMs: 0, retryDelayMs: 30 },
      getWriteGeneration: () => 0,
      canRun: () => true,
      isReindexing: () => false,
      runOptimize: async () => {
        attempts += 1;
        if (attempts === 1) {
          return { optimizedTables: [], failedTables: [], skipped: true, skippedReason: "redis-error" };
        }
        return { optimizedTables: ["l1_records"], failedTables: [] };
      },
      getHotTables: () => [["l1_records", fakeTable]],
    });
    scheduler.start();
    try {
      await waitFor(() => attempts >= 2);
      expect(attempts).toBe(2);
    } finally {
      scheduler.stop();
      await scheduler.waitForIdle();
    }
  });

  it("whenClosed() awaits coordinator.close() and reindexAll respects global maint cluster lock", async () => {
    const server = new FakeRedisServer();
    const uri = "s3://reindex-close/ds";
    const coord = await makeTestCoordinator(server, uri, { pubsub: false });
    const peer = await makeTestCoordinator(server, uri, { pubsub: false });

    const dir = freshDir();
    const s1 = new LanceMemoryStore({ uri: dir, dimensions: 3, autoOptimize: { enabled: false } });
    await s1.init({ provider: "openai", model: "m1" });
    await s1.upsertL1(l1("r1", new Date().toISOString()), new Float32Array([1, 0, 0]));
    s1.close();
    await s1.whenClosed();

    const s2 = new LanceMemoryStore({ uri: dir, dimensions: 3, autoOptimize: { enabled: false } });
    const initRes = await s2.init({ provider: "openai", model: "m2" });
    expect(initRes.needsReindex).toBe(true);
    injectClusterForTest(s2, coord, { enabled: true });

    let releaseCoordClose!: () => void;
    const closeGate = new Promise<void>((resolve) => { releaseCoordClose = resolve; });
    const origCoordClose = coord.close.bind(coord);
    let coordClosedFinished = false;
    coord.close = async () => {
      await closeGate;
      await origCoordClose();
      coordClosedFinished = true;
    };

    try {
      let embedCalls = 0;
      await peer.runExclusive("maint", { ttlMs: 5000, waitMs: 0 }, async () => {
        const res = await s2.reindexAll(async () => {
          embedCalls += 1;
          return new Float32Array([0, 1, 0]);
        });
        expect(res).toEqual({ l1Count: 0, l0Count: 0 });
      });
      expect(embedCalls).toBe(0);
      expect(s2.hasPendingReindex()).toBe(true);

      // whenClosed() must wait until coord.close() resolves.
      s2.close();
      let whenClosedDone = false;
      const wc = s2.whenClosed().then(() => { whenClosedDone = true; });
      await sleep(30);
      expect(whenClosedDone).toBe(false);
      expect(coordClosedFinished).toBe(false);
      releaseCoordClose();
      await wc;
      expect(coordClosedFinished).toBe(true);
    } finally {
      releaseCoordClose();
      s2.close();
      await s2.whenClosed();
      await peer.close();
    }
  });

  it("StorePool shares one Redis command + subscriber connection across multiple cluster tenant instances", async () => {
    const server = new FakeRedisServer();
    const sharedCmd = new FakeRedisClient(server);
    const dataDir = freshDir();
    const logger = { debug: () => {}, info: () => {}, warn: () => {}, error: () => {} };
    const cfg = parseConfig({
      storeBackend: "lancedb",
      embedding: { enabled: false },
      lancedb: {
        uri: "s3://shared-pool-bucket/root",
        autoOptimize: false,
        cluster: { enabled: true, pubsub: true },
      },
    });
    const pool = new StorePool({ mode: "lancedb", memoryCfg: cfg, dataDir, logger });
    pool.setGraceCloseDelay(0);

    // Stub lance.connect to local dirs and inject the shared Redis client factory on StorePool.
    const dirs = new Map<string, string>();
    const origConnect = lance.connect;
    const connectSpy = vi.spyOn(lance, "connect").mockImplementation(((uri: unknown) => {
      const key = String(uri);
      let d = dirs.get(key);
      if (!d) {
        d = freshDir();
        dirs.set(key, d);
      }
      return origConnect(d);
    }) as typeof lance.connect);

    (pool as unknown as { lanceClusterClient?: unknown }).lanceClusterClient = asRedisLike(sharedCmd);
    try {
      const [a, b] = await Promise.all([
        pool.getStore("tenant-a", null),
        pool.getStore("tenant-b", null),
      ]);
      expect(a.store.isDegraded()).toBe(false);
      expect(b.store.isDegraded()).toBe(false);
      // 1 shared command client + 1 shared subscriber client (NOT 2 subscribers for 2 tenants).
      expect(server.clients).toHaveLength(2);
    } finally {
      connectSpy.mockRestore();
      await pool.closeAll();
    }
  });

  it("lockWrites serializes insertL0Batch/deleteL1 and close() racing coord.init() cleans up late coordinator", async () => {
    const server = new FakeRedisServer();
    const uri = "s3://lockwrites-close/ds";
    const coord = await makeTestCoordinator(server, uri, { pubsub: false, lockWaitMs: 60 });
    const peer = await makeTestCoordinator(server, uri, { pubsub: false });

    const store = new LanceMemoryStore({ uri: freshDir(), dimensions: 0, autoOptimize: { enabled: false } });
    await store.init();
    injectClusterForTest(store, coord, { enabled: true, lockWrites: true, failureMode: "fail" });
    const ts = new Date().toISOString();
    try {
      await peer.runExclusive("write", { ttlMs: 5000, waitMs: 0 }, async () => {
        await expect(store.insertL0Batch([l0("l0-locked", ts, 1)])).rejects.toThrow(/busy after wait timeout/);
      });
      expect(await store.countL0()).toBe(0);
      expect(await store.insertL0Batch([l0("l0-locked", ts, 1)])).toBe(1);
    } finally {
      store.close();
      await store.whenClosed();
      await peer.close();
    }

    // close() while cluster coordinator init() is in flight must close the late coordinator
    // and never leave clusterCoord attached to a closed store.
    const { LanceRedisCoordinator } = await import("./redis-coordination.js");
    const lateDir = freshDir();
    const origConnect = lance.connect;
    const connectSpy = vi.spyOn(lance, "connect").mockImplementationOnce((() => origConnect(lateDir)) as typeof lance.connect);
    let releaseCoordInit!: () => void;
    const initGate = new Promise<void>((resolve) => { releaseCoordInit = resolve; });
    let initEntered = false;
    let closeCalls = 0;
    const initSpy = vi.spyOn(LanceRedisCoordinator.prototype, "init").mockImplementationOnce(async () => {
      initEntered = true;
      await initGate;
    });
    const closeSpy = vi.spyOn(LanceRedisCoordinator.prototype, "close").mockImplementation(async () => {
      closeCalls += 1;
    });
    const racingStore = new LanceMemoryStore({
      uri: "s3://race-coord-init/ds",
      dimensions: 0,
      autoOptimize: { enabled: false },
      cluster: { enabled: true, pubsub: false },
      clusterClient: asRedisLike(new FakeRedisClient(server)),
    });
    try {
      const p = racingStore.init();
      await waitFor(() => initEntered);
      racingStore.close();
      releaseCoordInit();
      const res = await p;
      await racingStore.whenClosed();
      expect(res.reason).toContain("aborted by close");
      expect(closeCalls).toBeGreaterThanOrEqual(1);
      expect((racingStore as unknown as { clusterCoord?: unknown }).clusterCoord).toBeUndefined();
    } finally {
      releaseCoordInit();
      connectSpy.mockRestore();
      initSpy.mockRestore();
      closeSpy.mockRestore();
      racingStore.close();
      await racingStore.whenClosed();
    }
  });
});
