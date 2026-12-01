import { DatabaseSync, type SQLInputValue } from "node:sqlite";
import type { SqlCursorLike, SqlStorageLike, TxRunner } from "../../src/types";

export interface MockDoSqlite {
  sql: SqlStorageLike;
  tx: TxRunner;
  db: DatabaseSync;
  close(): void;
}

export function createMockSqlStorage(): MockDoSqlite {
  const db = new DatabaseSync(":memory:");
  let txDepth = 0;

  const sql: SqlStorageLike = {
    exec<T = Record<string, unknown>>(
      query: string,
      ...bindings: unknown[]
    ): SqlCursorLike<T> {
      const trimmed = query.trim();
      const upper = trimmed.toUpperCase();
      const params = bindings as SQLInputValue[];

      // Multi-statement DDL (initSchema) when no bindings
      if (params.length === 0 && /^(CREATE|PRAGMA|DROP|ALTER)\b/.test(upper) && trimmed.includes(";")) {
        db.exec(trimmed);
        return {
          toArray: () => [],
          one: () => {
            throw new Error("No rows returned");
          },
          rowsWritten: 0,
        };
      }

      const stmt = db.prepare(trimmed);
      const isReader =
        /^(SELECT|WITH|PRAGMA)\b/.test(upper) || /\bRETURNING\b/.test(upper);
      if (isReader) {
        const rows = stmt.all(...params) as T[];
        return {
          toArray: () => rows,
          one: () => {
            if (rows.length !== 1) {
              throw new Error(`Expected 1 row, got ${rows.length}`);
            }
            return rows[0]!;
          },
          rowsWritten: 0,
        };
      }

      const info = stmt.run(...params);
      const written = Number(info.changes ?? 0);
      return {
        toArray: () => [],
        one: () => {
          throw new Error("No rows returned for write statement");
        },
        rowsWritten: written,
      };
    },
  };

  const tx: TxRunner = <T>(fn: () => T): T => {
    const isOuter = txDepth === 0;
    txDepth++;
    if (isOuter) db.exec("BEGIN IMMEDIATE");
    try {
      const res = fn();
      if (isOuter) db.exec("COMMIT");
      return res;
    } catch (err) {
      if (isOuter) db.exec("ROLLBACK");
      throw err;
    } finally {
      txDepth--;
    }
  };

  return {
    sql,
    tx,
    db,
    close: () => db.close(),
  };
}
