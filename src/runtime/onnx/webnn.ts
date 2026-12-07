// WebNN: the browser's own machine-learning API, which ONNX Runtime Web can run graphs on instead of WebGPU. The
// browser picks the library underneath: on Windows, Chrome and Edge run WebNN through Windows ML, which uses OpenVINO
// on Intel GPUs and NPUs (and DirectML or a vendor's library elsewhere); on macOS, Core ML. That makes WebNN the only
// way a web page reaches OpenVINO: OpenVINO's own model files (IR) can't be loaded in a browser.
//
// WebNN compiles each graph for fixed input sizes, so graphs with symbolic dimensions get a session per set of sizes
// (see static-session.ts). It's off unless chosen: 'auto' is WebGPU. Where it's expected to help most (Intel GPUs on
// Windows, whose WebNN runs on OpenVINO) the app can recommend it ({@link recommendsWebnn}).

/** Where a model's graphs run. 'auto' picks per device (see {@link chooseAccelerator}). */
export type Accelerator = 'auto' | 'webgpu' | 'webnn-gpu' | 'webnn-npu';
export const ACCELERATORS: readonly Accelerator[] = ['auto', 'webgpu', 'webnn-gpu', 'webnn-npu'];

/** What was chosen, once resolved. */
export type ResolvedAccelerator = 'webgpu' | 'webnn-gpu' | 'webnn-npu';

/** The load option that chooses it (RuntimeClient.load's `options`). */
export const ACCELERATOR_OPTION = 'accelerator';

interface MLContextLike {
  destroy?(): void;
}
interface MLLike {
  createContext(options?: { deviceType?: 'cpu' | 'gpu' | 'npu'; powerPreference?: string }): Promise<MLContextLike>;
}

function ml(): MLLike | null {
  const nav = globalThis.navigator as (Navigator & { ml?: MLLike }) | undefined;
  return nav?.ml && typeof nav.ml.createContext === 'function' ? nav.ml : null;
}

/** The browser exposes WebNN (it may still refuse a context for a device type). */
export function hasWebnn(): boolean {
  return ml() !== null;
}

const contexts = new Map<'gpu' | 'npu', Promise<MLContextLike | null>>();

/** A WebNN context for the device type, created once; null if the browser has none for it. */
export function webnnContext(deviceType: 'gpu' | 'npu'): Promise<MLContextLike | null> {
  let context = contexts.get(deviceType);
  if (!context) {
    const api = ml();
    context = api
      ? api.createContext({ deviceType, powerPreference: deviceType === 'gpu' ? 'high-performance' : 'low-power' }).catch(() => null)
      : Promise.resolve(null);
    contexts.set(deviceType, context);
  }
  return context;
}

export interface AcceleratorSignals {
  /** The browser has WebNN. */
  webnn: boolean;
  /** WebGPU adapter's vendor (GPUAdapterInfo.vendor), lower case: 'intel', 'nvidia', 'apple'… */
  gpuVendor: string;
  /** Windows, where Intel GPUs' WebNN runs on OpenVINO. */
  windows: boolean;
}

/** The accelerator for a choice on this device ('auto' is WebGPU; WebNN only when chosen and available). */
export function chooseAccelerator(choice: Accelerator, signals: Pick<AcceleratorSignals, 'webnn'>): ResolvedAccelerator {
  return (choice === 'webnn-gpu' || choice === 'webnn-npu') && signals.webnn ? choice : 'webgpu';
}

/** Whether WebNN is worth suggesting here: Intel GPUs on Windows, where it runs on OpenVINO. */
export function recommendsWebnn(signals: AcceleratorSignals): boolean {
  return signals.webnn && signals.windows && signals.gpuVendor === 'intel';
}

/** Reads the choice from load options (anything else: 'auto'). */
export function acceleratorOption(options: Record<string, unknown>): Accelerator {
  const value = options[ACCELERATOR_OPTION];
  return typeof value === 'string' && (ACCELERATORS as readonly string[]).includes(value) ? (value as Accelerator) : 'auto';
}

export function isWindows(userAgent: string): boolean {
  return /Windows NT/.test(userAgent);
}
