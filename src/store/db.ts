// IndexedDB for the runtime, and a small helper applications can use for their own data.
//
// The runtime's records live in one database whose name the application chooses (RuntimeOptions.database, default
// 'qi-runtime'): `artifacts`, one record per downloaded model file (model-store.ts); `runs`, measured loads and
// replies, indexed by environment, and `deviceTests`, the latest device test per environment (src/recommend/).
// Nothing else in the runtime touches IndexedDB, and the runtime never reads or writes an application's stores.
//
// An application keeps its own data in stores of its own (defineDatabase below), in a database of its own or in the
// runtime's: databases are opened by store, not by version number, so each side adds its missing stores (with a
// version bump) without knowing the other's. Store schemas never change once created; a changed schema is a new store.

export interface StoreSchema {
  name: string;
  keyPath: string | string[];
  indexes?: { name: string; keyPath: string | string[] }[];
}

/** The runtime's database name unless the application chooses another (RuntimeOptions.database). */
export const DEFAULT_DATABASE = 'qi-runtime';
/** The OPFS folder for model files unless the application chooses another (RuntimeOptions.modelsFolder). */
export const DEFAULT_MODELS_FOLDER = 'qi-runtime-models';

const RUNTIME_STORES: StoreSchema[] = [
  { name: 'artifacts', keyPath: 'key' },
  { name: 'runs', keyPath: 'id', indexes: [{ name: 'byEnv', keyPath: 'env' }] },
  { name: 'deviceTests', keyPath: 'env' },
];

export type StoreName = 'artifacts' | 'runs' | 'deviceTests';

/**
 * Opens `name` with every store of `stores`, creating the missing ones (a version bump). Other connections to it
 * are closed by an upgrade and reopen on next use (see defineDatabase).
 */
export async function openDatabase(name: string, stores: readonly StoreSchema[], onVersionChange?: () => void): Promise<IDBDatabase> {
  // Another page or the worker may add stores between our open and our upgrade: try again with the new version.
  for (let attempt = 0; attempt < 5; attempt++) {
    const db = await open(name, undefined, stores);
    const missing = stores.filter((s) => !db.objectStoreNames.contains(s.name));
    if (missing.length === 0) {
      db.onversionchange = () => {
        db.close();
        onVersionChange?.();
      };
      return db;
    }
    const version = db.version + 1;
    db.close();
    try {
      const upgraded = await open(name, version, stores);
      upgraded.onversionchange = () => {
        upgraded.close();
        onVersionChange?.();
      };
      return upgraded;
    } catch (err) {
      if (!(err instanceof DOMException && err.name === 'VersionError')) throw err;
    }
  }
  throw new Error(`Could not open the ${name} database: its version kept changing.`);
}

function open(name: string, version: number | undefined, stores: readonly StoreSchema[]): Promise<IDBDatabase> {
  return new Promise<IDBDatabase>((resolve, reject) => {
    const request = version === undefined ? indexedDB.open(name) : indexedDB.open(name, version);
    request.onupgradeneeded = () => {
      const db = request.result;
      for (const s of stores) {
        if (db.objectStoreNames.contains(s.name)) continue;
        const store = db.createObjectStore(s.name, { keyPath: s.keyPath });
        for (const index of s.indexes ?? []) store.createIndex(index.name, index.keyPath);
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
    // An older connection is still open; it closes on `versionchange` and the upgrade then continues.
    request.onblocked = () => console.warn(`Waiting for another tab to release the ${name} database.`);
  });
}

export function done<T>(request: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

export function committed(tx: IDBTransaction): Promise<void> {
  return new Promise((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
    tx.onabort = () => reject(tx.error ?? new Error('Transaction aborted'));
  });
}

/** Reads and writes for a database's stores, opened (and reopened after another connection's upgrade) on use. */
export interface Database<S extends string> {
  open(): Promise<IDBDatabase>;
  get<T>(store: S, key: IDBValidKey): Promise<T | undefined>;
  getAll<T>(store: S): Promise<T[]>;
  /** All records whose `index` key lies in `range`, in index order. */
  getAllByIndex<T>(store: S, index: string, range: IDBKeyRange): Promise<T[]>;
  /** Writes a record and resolves once the transaction has committed (durably). */
  put<T>(store: S, value: T): Promise<void>;
  putMany<T>(store: S, values: T[]): Promise<void>;
  delete(store: S, key: IDBValidKey): Promise<void>;
  deleteMany(store: S, keys: IDBValidKey[]): Promise<void>;
}

/** A database with these stores; `name` is read at first use (so it can be configured until then). */
export function defineDatabase<S extends string>(name: () => string, stores: readonly (StoreSchema & { name: S })[]): Database<S> {
  let opened: Promise<IDBDatabase> | null = null;
  const openDb = (): Promise<IDBDatabase> => {
    opened ??= openDatabase(name(), stores, () => (opened = null)).catch((err: unknown) => {
      opened = null;
      throw err;
    });
    return opened;
  };
  return {
    open: openDb,
    async get<T>(store: S, key: IDBValidKey) {
      const db = await openDb();
      return done(db.transaction(store).objectStore(store).get(key)) as Promise<T | undefined>;
    },
    async getAll<T>(store: S) {
      const db = await openDb();
      return done(db.transaction(store).objectStore(store).getAll()) as Promise<T[]>;
    },
    async getAllByIndex<T>(store: S, index: string, range: IDBKeyRange) {
      const db = await openDb();
      return done(db.transaction(store).objectStore(store).index(index).getAll(range)) as Promise<T[]>;
    },
    async put<T>(store: S, value: T) {
      const db = await openDb();
      const tx = db.transaction(store, 'readwrite', { durability: 'strict' });
      tx.objectStore(store).put(value);
      await committed(tx);
    },
    async putMany<T>(store: S, values: T[]) {
      if (values.length === 0) return;
      const db = await openDb();
      const tx = db.transaction(store, 'readwrite');
      const os = tx.objectStore(store);
      for (const v of values) os.put(v);
      await committed(tx);
    },
    async delete(store: S, key: IDBValidKey) {
      const db = await openDb();
      const tx = db.transaction(store, 'readwrite');
      tx.objectStore(store).delete(key);
      await committed(tx);
    },
    async deleteMany(store: S, keys: IDBValidKey[]) {
      if (keys.length === 0) return;
      const db = await openDb();
      const tx = db.transaction(store, 'readwrite');
      const os = tx.objectStore(store);
      for (const k of keys) os.delete(k);
      await committed(tx);
    },
  };
}

let databaseName = DEFAULT_DATABASE;
let databaseUsed = false;

/** Sets the runtime's database name (the client and the worker do, from RuntimeOptions.database) before first use. */
export function configureDatabase(name: string): void {
  if (databaseUsed && name !== databaseName) throw new Error(`The runtime's database is already open as ${databaseName}.`);
  databaseName = name;
}

/** The runtime's own database (its stores only). */
export const runtimeDb: Database<StoreName> = defineDatabase(() => {
  databaseUsed = true;
  return databaseName;
}, RUNTIME_STORES as (StoreSchema & { name: StoreName })[]);

export const openDb = runtimeDb.open;
export const dbGet = runtimeDb.get;
export const dbGetAll = runtimeDb.getAll;
export const dbGetAllByIndex = runtimeDb.getAllByIndex;
export const dbPut = runtimeDb.put;
export const dbPutMany = runtimeDb.putMany;
export const dbDelete = runtimeDb.delete;
export const dbDeleteMany = runtimeDb.deleteMany;
