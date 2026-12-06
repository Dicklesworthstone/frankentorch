/** The page's handle on the engine worker. Nothing loads until a figure first asks for a result. */
export interface Config {
  wasm: string;
  worker: string;
  run: string;
  /** The four datasets, generated once at build time so every browser trains on the same bits. */
  points: string;
  names: string;
  /** The lab: the handwriting (train and test), the run the build recorded, and both Newton runs. */
  digits: string;
  lab: string;
  newton: string;
  /** The optimizer race the build recorded, with its surface's contours. */
  race: string;
  /** The filter lab: both pictures as grey levels, and the run the build recorded. */
  filter: string;
}
export const config: Config = JSON.parse(document.getElementById("ft-config")?.textContent ?? "{}");

let worker: Worker | undefined;
let next = 0;
/** True once the engine has answered; until then a call also pays for the download. */
export let warm = false;
const waiting = new Map<number, { resolve: (v: { result: any; ms: number }) => void; reject: (e: Error) => void }>();

function start() {
  const w = new Worker(config.worker, { type: "module" });
  w.onmessage = (e: MessageEvent<{ id: number; result?: unknown; ms?: number; error?: string }>) => {
    const pending = waiting.get(e.data.id);
    if (!pending) return;
    waiting.delete(e.data.id);
    if (e.data.error !== undefined) pending.reject(Error(e.data.error || "The engine stopped."));
    else {
      warm = true;
      pending.resolve({ result: e.data.result, ms: e.data.ms ?? 0 });
    }
  };
  // The worker itself failed (its script didn't load, say). Drop it, so the next call starts a fresh one
  // instead of posting to a worker that will never answer.
  w.onerror = (e) => {
    e.preventDefault();
    w.terminate();
    if (worker === w) worker = undefined;
    warm = false;
    for (const pending of waiting.values()) pending.reject(Error(e.message ? `The engine's worker stopped: ${e.message}` : "The engine's worker didn't start."));
    waiting.clear();
  };
  return w;
}

/** Sends one request to the engine. A rejection's message is a sentence a figure can show as it is. */
export function call<T = any>(request: { op: string; [k: string]: unknown }): Promise<{ result: T; ms: number }> {
  worker ??= start();
  const id = ++next;
  const w = worker;
  return new Promise((resolve, reject) => {
    // The request crosses as the JSON text the engine reads, written here rather than in the worker:
    // copying a big request's arrays into the worker (the digits lab sends 480,000 numbers) held a phone's
    // main thread about six times longer than writing the text, which then crosses in one piece.
    const text = JSON.stringify(request);
    waiting.set(id, { resolve, reject });
    w.postMessage({ id, wasm: config.wasm, op: request.op, text });
  });
}
