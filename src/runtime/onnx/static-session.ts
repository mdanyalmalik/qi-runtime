// A session on a backend that compiles for fixed sizes (WebNN): it looks like one InferenceSession to the engine,
// and creates the real one for the sizes of the first run's inputs, again when they change. The most recent `keep`
// are kept (one for large graphs, whose weights would otherwise be held twice).
//
// The graph it runs may declare other float types than the one the engine knows (WebNN graphs compute in float32,
// see webnn.ts): the engine sees the `declared` signature, and inputs and outputs are converted between float16 and
// float32 at the boundary.

import type { InferenceSession, Tensor } from 'onnxruntime-web/webgpu';
import type { GraphValue } from './external-weights';

const ELEMENT_TYPES: Record<number, Tensor.Type> = {
  1: 'float32',
  2: 'uint8',
  3: 'int8',
  6: 'int32',
  7: 'int64',
  9: 'bool',
  10: 'float16',
  11: 'float64',
  12: 'uint32',
  13: 'uint64',
};

function metadata(value: GraphValue): InferenceSession.ValueMetadata {
  return { name: value.name, isTensor: true, type: ELEMENT_TYPES[value.type] ?? 'float32', shape: value.dims } as InferenceSession.ValueMetadata;
}

/** The symbolic dimension names the graph's inputs use, minus those already fixed. */
export function symbolicDims(inputs: GraphValue[], fixed: Record<string, number> = {}): Set<string> {
  const names = new Set<string>();
  for (const input of inputs) for (const dim of input.dims) if (typeof dim === 'string' && !(dim in fixed)) names.add(dim);
  return names;
}

/** The symbolic dimensions' sizes in these feeds. Throws if two inputs disagree on one. */
export function dimsOfFeeds(inputs: GraphValue[], feeds: Record<string, { dims: readonly number[] }>, names: Set<string>): Record<string, number> {
  const dims: Record<string, number> = {};
  for (const input of inputs) {
    const feed = feeds[input.name];
    if (!feed) continue;
    input.dims.forEach((dim, i) => {
      if (typeof dim !== 'string' || !names.has(dim)) return;
      const size = feed.dims[i]!;
      if (dims[dim] !== undefined && dims[dim] !== size) throw new Error(`Inputs disagree on the size of ${dim}.`);
      dims[dim] = size;
    });
  }
  return dims;
}

type MakeTensor = (type: 'float16' | 'float32', data: Uint16Array | Float32Array, dims: readonly number[]) => Tensor;

function halfToFloat(h: number): number {
  const sign = h & 0x8000 ? -1 : 1;
  const exponent = (h >> 10) & 0x1f;
  const fraction = h & 0x3ff;
  if (exponent === 0) return sign * 2 ** -14 * (fraction / 1024);
  if (exponent === 31) return fraction ? NaN : sign * Infinity;
  return sign * 2 ** (exponent - 15) * (1 + fraction / 1024);
}

const scratch = new DataView(new ArrayBuffer(4));
function floatToHalf(value: number): number {
  scratch.setFloat32(0, value);
  const x = scratch.getUint32(0);
  const sign = (x >>> 16) & 0x8000;
  const exponent = ((x >>> 23) & 0xff) - 127 + 15;
  const mantissa = x & 0x7fffff;
  if (((x >>> 23) & 0xff) === 0xff) return sign | 0x7c00 | (mantissa ? 0x200 : 0);
  if (exponent >= 31) return sign | 0x7c00;
  if (exponent <= 0) {
    if (exponent < -10) return sign;
    const m = (mantissa | 0x800000) >> (1 - exponent);
    return sign | ((m + 0x1000) >> 13);
  }
  return (sign | (exponent << 10) | (mantissa >> 13)) + ((mantissa >> 12) & 1);
}

/** A float tensor's values as float32 (float16 data may be raw bits or a Float16Array). */
function floats(tensor: Tensor): Float32Array {
  const data = tensor.data as ArrayLike<number>;
  if (tensor.type === 'float32') return data as Float32Array;
  if (data instanceof Uint16Array) return Float32Array.from(data, halfToFloat);
  return Float32Array.from(data);
}

/** The tensor as `type` (float16 ↔ float32), or itself. */
export function convertFloat(tensor: Tensor, type: Tensor.Type, make: MakeTensor): Tensor {
  if (tensor.type === type || (type !== 'float16' && type !== 'float32') || (tensor.type !== 'float16' && tensor.type !== 'float32')) return tensor;
  const values = floats(tensor);
  return type === 'float32' ? make('float32', Float32Array.from(values), tensor.dims) : make('float16', Uint16Array.from(values, floatToHalf), tensor.dims);
}

/** The backend couldn't create a session for the graph (as opposed to a run failing). */
class CompileError extends Error {}

export class StaticShapeSession {
  readonly inputNames: string[];
  readonly outputNames: string[];
  readonly inputMetadata: InferenceSession.ValueMetadata[];
  readonly outputMetadata: InferenceSession.ValueMetadata[];
  private readonly sessions = new Map<string, Promise<InferenceSession>>();
  private readonly names: Set<string>;

  private readonly actualTypes: Map<string, Tensor.Type>;
  /** Set once the graph runs on the fallback instead (it takes the declared types as they are). */
  private fellBack: Promise<InferenceSession> | null = null;
  /** Whether the graph runs on the fallback. */
  get onFallback(): boolean {
    return this.fellBack !== null;
  }

  constructor(
    private readonly signature: { inputs: GraphValue[]; outputs: GraphValue[] },
    fixed: Record<string, number>,
    private readonly create: (dims: Record<string, number>) => Promise<InferenceSession>,
    private readonly keep = 1,
    /** The signature the engine sees, when the graph's float types differ from it; and how to make tensors. */
    private readonly declared: { signature: { inputs: GraphValue[]; outputs: GraphValue[] }; make: MakeTensor } | null = null,
    /** Names the graph in errors. */
    private readonly label = 'graph',
    /** A session elsewhere (WebGPU) for when this backend can't compile the graph: used from then on. */
    private readonly fallback: (() => Promise<InferenceSession>) | null = null,
  ) {
    const shown = declared?.signature ?? signature;
    this.inputNames = shown.inputs.map((i) => i.name);
    this.outputNames = shown.outputs.map((o) => o.name);
    this.inputMetadata = shown.inputs.map(metadata);
    this.outputMetadata = shown.outputs.map(metadata);
    this.names = symbolicDims(signature.inputs, fixed);
    this.actualTypes = new Map([...signature.inputs, ...signature.outputs].map((v) => [v.name, ELEMENT_TYPES[v.type] ?? 'float32']));
  }

  async run(feeds: InferenceSession.FeedsType, options?: InferenceSession.RunOptions): Promise<InferenceSession.ReturnType> {
    if (this.fellBack) return (await this.fellBack).run(feeds, options);
    try {
      return await this.runHere(feeds, options);
    } catch (err) {
      if (!this.fallback || !(err instanceof CompileError)) throw err;
      console.warn(`${err.message}; running the ${this.label} on WebGPU instead.`);
      await this.releaseHere();
      this.fellBack = this.fallback();
      this.fellBack.catch(() => (this.fellBack = null));
      return (await this.fellBack).run(feeds, options);
    }
  }

  private async runHere(feeds: InferenceSession.FeedsType, options?: InferenceSession.RunOptions): Promise<InferenceSession.ReturnType> {
    const declared = this.declared;
    const created: Tensor[] = [];
    if (declared) {
      const converted: Record<string, Tensor> = {};
      for (const [name, tensor] of Object.entries(feeds as Record<string, Tensor>)) {
        converted[name] = convertFloat(tensor, this.actualTypes.get(name) ?? tensor.type, declared.make);
        if (converted[name] !== tensor) created.push(converted[name]);
      }
      feeds = converted;
    }
    const dims = dimsOfFeeds(this.signature.inputs, feeds as Record<string, Tensor>, this.names);
    const key = JSON.stringify(Object.entries(dims).sort(([a], [b]) => a.localeCompare(b)));
    let session = this.sessions.get(key);
    if (session) {
      // Most recently used last.
      this.sessions.delete(key);
      this.sessions.set(key, session);
    } else {
      while (this.sessions.size >= this.keep) {
        const [oldest, old] = this.sessions.entries().next().value as [string, Promise<InferenceSession>];
        this.sessions.delete(oldest);
        await old.then((s) => s.release()).catch(() => {});
      }
      session = this.create(dims).catch((err: unknown) => {
        throw new CompileError(`The ${this.label} couldn’t be prepared for these sizes (${JSON.stringify(dims)}): ${err instanceof Error ? err.message : String(err)}`);
      });
      this.sessions.set(key, session);
      session.catch(() => this.sessions.delete(key));
    }
    const outputs = await (await session).run(feeds, options);
    for (const t of created) t.dispose();
    if (!declared) return outputs;
    const wanted = new Map(this.outputMetadata.map((m) => [m.name, (m as { type: Tensor.Type }).type]));
    const result: Record<string, Tensor> = {};
    for (const [name, tensor] of Object.entries(outputs as Record<string, Tensor>)) {
      result[name] = convertFloat(tensor, wanted.get(name) ?? tensor.type, declared.make);
      if (result[name] !== tensor) tensor.dispose();
    }
    return result as InferenceSession.ReturnType;
  }

  private async releaseHere(): Promise<void> {
    const all = [...this.sessions.values()];
    this.sessions.clear();
    await Promise.all(all.map((s) => s.then((x) => x.release()).catch(() => {})));
  }

  async release(): Promise<void> {
    await this.releaseHere();
    const fellBack = this.fellBack;
    this.fellBack = null;
    await fellBack?.then((s) => s.release()).catch(() => {});
  }
}
