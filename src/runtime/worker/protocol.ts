// Messages between the main thread (RuntimeClient) and the inference worker. Requests to a loaded model travel as
// 'run' with a task name from tasks.ts, so a new task needs no new message here.

import type { ModelRegistration } from '../../catalogue/registry';

import type { DeviceTestResult, DeviceTestSoFar, DeviceTestStep, MemoryCheck } from '../../device/device-test';
import type { DeviceReport } from '../../device/probe';
import type { AdapterFault } from '../onnx/onnx-adapter';
import type {
  CompatibilityReport,
  LifecycleState,
  PipelineOptions,
  LoadProgress,
  LoadResult,
  RuntimeErrorInfo,
} from '../contract';

export interface RuntimeStatus {
  state: LifecycleState;
  /** Model being loaded, loaded, or that failed; null when idle. */
  modelId: string | null;
  progress?: LoadProgress;
  error?: RuntimeErrorInfo;
  load?: LoadResult;
  /** The worker can no longer run models (GPU lost, crash); the client must restart it before loading. */
  needsRestart?: boolean;
}

export interface ModelStorage {
  /** Bytes saved on this device: complete files plus partial downloads. */
  savedBytes: number;
  /** Of those, what a resumed download keeps. */
  resumableBytes: number;
  /** Artifacts whose files (weights and tokenizer) are all saved and verified. */
  completeArtifacts: string[];
  /** An interrupted download can be resumed. */
  partial: boolean;
}

export interface StorageReport {
  /** False when this browser or window can't save models; every load downloads again. */
  available: boolean;
  /** By model id. Models with nothing saved are absent. */
  models: Record<string, ModelStorage>;
  /** Saved files no catalogue model uses (e.g. an older revision). */
  otherBytes: number;
  /** Exact size of all model files on disk, including partial downloads. */
  modelFileBytes: number;
  /** Size of the download records (IndexedDB `artifacts`), measured as data, not on-disk bytes. */
  recordBytes: number;
  /** Whole-origin estimate from the browser (all storage, not just models). Not shown: Chrome reports a fixed quota and lags after deletions. */
  usageBytes?: number;
  quotaBytes?: number;
  /** Whether the browser promised not to clear this site's storage under pressure. */
  persisted?: boolean;
}

export interface DownloadPlan {
  /** Files not yet saved (a partly saved file is listed whole). */
  files: { url: string; path: string; sizeBytes: number }[];
  /** False when this browser can't save models (nothing to download ahead of a load). */
  canSave: boolean;
}

export interface CheckResult {
  device: DeviceReport;
  compatibility: CompatibilityReport;
}

/** What the client tells every worker it starts, before anything else (see RuntimeOptions in options.ts). */
export interface WorkerConfig {
  /** IndexedDB database for the runtime's records (downloaded files, measurements). */
  database: string;
  /** OPFS folder for the model files (RuntimeOptions.modelsFolder). */
  modelsFolder: string;
  /** Models registered by the application (already checked). */
  models: ModelRegistration[];
  /** Delete saved files no built-in or registered model uses when the store starts. */
  removeUnlistedFiles: boolean;
}

export type WorkerRequest =
  /** Always the first message to a new worker. */
  | { kind: 'configure'; config: WorkerConfig }
  /** More models registered after the worker started. */
  | { kind: 'register-models'; models: ModelRegistration[] }
  | { kind: 'check'; requestId: number; modelId: string }
  /** `artifact`: development only, see RuntimeClient.load. */
  /** `streamExperts`: run a mixture-of-experts model with streamed experts and this much memory for them. */
  /** `options`: pipeline-specific load options, handed to the engine that loads the model. */
  | { kind: 'load'; requestId: number; modelId: string; artifact?: string; streamExperts?: { cacheBytes: number }; options?: PipelineOptions }
  /** A task of tasks.ts for the loaded model; its progress arrives as `task-progress` events. */
  | { kind: 'run'; requestId: number; task: string; request: unknown }
  | { kind: 'cancel'; targetRequestId: number }
  /** Liveness check: the worker answers `pong` at once (see RuntimeClient's watchdog). */
  | { kind: 'ping' }
  | { kind: 'cancel-load' }
  | { kind: 'reset' }
  | { kind: 'unload'; requestId: number }
  | { kind: 'storage'; requestId: number }
  /** What loading a model here would still download (for downloading in the background; see client.ts). */
  | { kind: 'download-plan'; requestId: number; modelId: string }
  | { kind: 'delete-model'; requestId: number; modelId: string }
  /** Quick GPU test; `memoryBytes` is how much GPU memory the memory check tries to hold. */
  | { kind: 'device-test'; requestId: number }
  | { kind: 'memory-check'; requestId: number; targetBytes: number }
  /** Development: teacher-forced logits (see DebugScore). */
  | { kind: 'debug-score'; requestId: number; promptIds: number[]; continuation: number[]; ids: number[][] }
  /** Development builds only; ignored in production. */
  | { kind: 'debug-fault'; fault: DebugFault };

/** Simulated failures for testing recovery (see OnnxWebGpuAdapter.simulateFault). */
export type DebugFault = AdapterFault | 'worker-crash';

export interface WorkerResults {
  check: CheckResult;
  load: LoadResult;
  /** The task's result (tasks.ts). */
  run: unknown;
  unload: null;
  storage: StorageReport;
  'download-plan': DownloadPlan;
  'delete-model': null;
  'device-test': DeviceTestResult;
  'memory-check': MemoryCheck;
  'debug-score': DebugScore;
}

/**
 * Development: logits when feeding `promptIds` then `continuation` one token at a
 * time. Per step: the logits at the requested ids, and the model's top token.
 */
export interface DebugScore {
  steps: { logits: number[]; top: [id: number, logit: number] }[];
}

export type WorkerEvent =
  | { kind: 'status'; status: RuntimeStatus }
  /** Sent when saved models change (and once at startup). */
  | { kind: 'storage'; report: StorageReport }
  /** Progress of a 'run' request (its task's progress type in tasks.ts). */
  | { kind: 'task-progress'; requestId: number; progress: unknown }
  | { kind: 'pong' }
  | { kind: 'device-test-progress'; requestId: number; step: DeviceTestStep; sofar: DeviceTestSoFar }
  /** The memory check holds `heldBytes` and is about to hold `nextBytes`. */
  | { kind: 'memory-check-progress'; requestId: number; heldBytes: number; nextBytes: number }
  | { kind: 'result'; requestId: number; value: WorkerResults[keyof WorkerResults] }
  | { kind: 'error'; requestId: number; error: RuntimeErrorInfo }
  /** Development (`?sim=…,kill`): the simulated device ran out of memory, so the page must die as a mobile browser's would. */
  | { kind: 'simulated-kill' };
