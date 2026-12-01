import type { Answer, Encoded, Json, Question, ScoreBias } from './decision';

export const MODEL = {
  repo: 'onnx-community/Decision-2.0-Kai-0.6B-ONNX',
  original: 'vllm-sr/Decision-2.0-Kai-0.6B',
  name: 'Decision-2.0-Kai-0.6B',
  sizeMB: 623,
  params: '0.60B',
};

export type Device = 'auto' | 'webgpu' | 'wasm';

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
  | { type: 'progress'; loaded: number; total: number }
  | { type: 'file'; file: string; status: string }
  | { type: 'notice'; message: string }
  | { type: 'ready'; device: Device; loadMs: number; threads: number }
  | { type: 'result'; reqId: number; items: RunItem[]; ms: number; batch: [number, number]; device: Device; bias: ScoreBias }
  | { type: 'error'; reqId?: number; message: string; during?: WorkerRequest['type']; device?: Device };
