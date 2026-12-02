import type { Answer, Encoded, Json, Question, ScoreBias } from './decision';

export const MODEL = {
  repo: 'onnx-community/Decision-2.0-Kai-0.6B-ONNX',
  original: 'vllm-sr/Decision-2.0-Kai-0.6B',
  name: 'Decision-2.0-Kai-0.6B',
  sizeMB: 623,
  params: '0.60B',
};

export type Device = 'auto' | 'webgpu' | 'wasm';

/**
 * Loading steps, in order: download the files that are not in Cache Storage yet (into the cache),
 * read them back from the cache, create the ONNX Runtime session, run one warm-up question.
 */
export type Stage = 'download' | 'read' | 'session' | 'warmup';

export interface RunItem {
  id: string;
  answer: Answer;
  descriptions: Json[];
  ids: number[];
  tokens: string[];
  spans: Encoded['spans'];
  optionPos: number[];
  answerPos: number;
  prompt: string;
}

export type WorkerRequest =
  | { type: 'probe'; modelHost?: string; debug?: boolean }
  | { type: 'load'; device: Device }
  | { type: 'run'; reqId: number; state: Json; questions: { id: string; question: Question }[] };

export type WorkerResponse =
  | { type: 'probe'; webgpu: boolean; gpuInfo?: string; cached: boolean; isolated: boolean }
  /** bytes of the current stage ('download' or 'read') */
  | { type: 'progress'; loaded: number; total: number }
  | { type: 'stage'; stage: Stage; device: Exclude<Device, 'auto'> }
  | { type: 'notice'; message: string }
  | { type: 'ready'; device: Device; loadMs: number; threads: number }
  | { type: 'result'; reqId: number; items: RunItem[]; ms: number; batch: [number, number]; device: Device; bias: ScoreBias }
  | { type: 'error'; reqId?: number; message: string; during?: WorkerRequest['type']; device?: Device };
