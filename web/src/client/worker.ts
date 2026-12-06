/// <reference lib="webworker" />
/** Runs the engine off the main thread: one request in, one response out, the module compiled once. */
import { pack } from "../datasets";
import { runWasi } from "../wasi";

let module: Promise<WebAssembly.Module> | undefined;

/** Every error this throws is a sentence the page can show as it is, before saying how to retry. */
async function compile(url: string) {
  const res = await fetch(url).catch(() => {
    throw Error("The engine didn't download.");
  });
  if (!res.ok) throw Error(`The engine didn't download (HTTP ${res.status}).`);
  try {
    // Streaming compilation needs the application/wasm type; without it, compile the downloaded bytes.
    return (res.headers.get("content-type") ?? "").startsWith("application/wasm")
      ? await WebAssembly.compileStreaming(res)
      : await WebAssembly.compile(await res.arrayBuffer());
  } catch (error) {
    throw Error(`The engine didn't compile: ${error instanceof Error ? error.message : String(error)}`);
  }
}

/** A request arrives as its JSON text, written by the page, with its op beside it. */
self.onmessage = async (event: MessageEvent<{ id: number; wasm: string; op: string; text: string }>) => {
  const { id, wasm, op, text } = event.data;
  try {
    module ??= compile(wasm);
    // A failed download is not kept: the next request tries again.
    const m = await module.catch((error) => {
      module = undefined;
      throw error;
    });
    const t = performance.now();
    let result = JSON.parse(await runWasi(m, text));
    const ms = performance.now() - t;
    if (result.error) throw Error(`The engine returned an error: ${result.error}`);
    if (op === "train") result = pack(result);
    postMessage({ id, result, ms });
  } catch (error) {
    postMessage({ id, error: error instanceof Error ? error.message : String(error) });
  }
};
