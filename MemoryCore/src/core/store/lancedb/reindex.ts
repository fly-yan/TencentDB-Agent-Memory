import type { Table } from "@lancedb/lancedb";
import type { Row } from "./rows.js";
import { str } from "./rows.js";
import { lit } from "./sql.js";

export interface LanceReindexTarget {
  table: Table | undefined;
  idField: string;
  textField: string;
  layer: "L1" | "L0";
}

export interface LanceReindexResult {
  l1Count: number;
  l0Count: number;
  interrupted: boolean;
}

/**
 * Re-embed rows in place. Updates are conditioned on the snapshot text so a
 * concurrent write is never overwritten with a stale vector. `interrupted` is
 * set when a row changed before its update, or when the store became
 * unavailable mid-pass.
 */
export async function reindexTables(
  targets: LanceReindexTarget[],
  embedFn: (text: string) => Promise<Float32Array>,
  onProgress: ((done: number, total: number, layer: "L1" | "L0") => void) | undefined,
  canContinue: () => boolean,
  retry: <T>(label: string, fn: () => Promise<T>) => Promise<T> = (_label, fn) => fn(),
  refreshTable?: (table: Table) => Promise<void>,
): Promise<LanceReindexResult> {
  let l1Count = 0;
  let l0Count = 0;
  let interrupted = false;

  for (const { table, idField, textField, layer } of targets) {
    if (!table) {
      interrupted = true;
      continue;
    }
    if (!canContinue()) {
      interrupted = true;
      break;
    }

    await refreshTable?.(table);
    if (!canContinue()) {
      interrupted = true;
      break;
    }

    const all = await table.query().select([idField, textField]).toArray();
    let done = 0;
    let aborted = false;
    for (let i = 0; i < all.length; i++) {
      if (!canContinue()) {
        interrupted = true;
        aborted = true;
        break;
      }
      const row = all[i] as Row;
      const id = str(row[idField]);
      const text = str(row[textField]);
      const vector = Array.from(await embedFn(text));
      if (!canContinue()) {
        interrupted = true;
        aborted = true;
        break;
      }
      // Update ONLY the vector column conditioned on unchanged text so
      // concurrent upsert/delete writes are never overwritten with a stale snapshot.
      const res = await retry(`reindex(${layer}:${id})`, () =>
        table.update({
          where: `${idField} = ${lit(id)} AND ${textField} = ${lit(text)}`,
          values: { vector },
        }),
      );
      if (res.rowsUpdated > 0) {
        done++;
      } else if ((await table.countRows(`${idField} = ${lit(id)}`)) > 0) {
        // Concurrent write modified this row's text before we wrote its vector;
        // keep pendingReindex set so a follow-up pass can refresh it.
        interrupted = true;
      }
      onProgress?.(i + 1, all.length, layer);
    }
    if (layer === "L1") l1Count += done;
    else l0Count += done;
    if (aborted) break;
  }

  return { l1Count, l0Count, interrupted };
}
