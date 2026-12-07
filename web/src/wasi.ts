/**
 * Just enough WASI preview1 to run the engine as a command: no files, no environment, no entropy,
 * stdin from a string, stdout to a string. Used by the page's worker, by the tests, and by the build, which
 * records every run the page opens on with the same engine.
 */

class Exit extends Error {
  constructor(readonly code: number) {
    super(`exit ${code}`);
  }
}

const OK = 0;
const BADF = 8;
const NOSYS = 52;

export async function runWasi(module: WebAssembly.Module, input: string): Promise<string> {
  const stdin = new TextEncoder().encode(input);
  let read = 0;
  const out: Uint8Array[] = [];
  const err: Uint8Array[] = [];
  let memory: WebAssembly.Memory | undefined;
  const view = () => new DataView(memory!.buffer);
  const bytes = () => new Uint8Array(memory!.buffer);
  const iovecs = (ptr: number, len: number) => {
    const v = view();
    return Array.from({ length: len }, (_, i) => [v.getUint32(ptr + i * 8, true), v.getUint32(ptr + i * 8 + 4, true)] as const);
  };
  const wasi = {
    environ_sizes_get(count: number, size: number) {
      view().setUint32(count, 0, true);
      view().setUint32(size, 0, true);
      return OK;
    },
    environ_get: () => OK,
    clock_time_get(id: number, _precision: bigint, at: number) {
      const ns = id === 0 ? BigInt(Date.now()) * 1_000_000n : BigInt(Math.round(performance.now() * 1e6));
      view().setBigUint64(at, ns, true);
      return OK;
    },
    fd_close: () => OK,
    fd_fdstat_get(fd: number, at: number) {
      if (fd > 2) return BADF;
      const v = view();
      v.setUint8(at, 2); // a character device
      v.setUint16(at + 2, 0, true);
      v.setBigUint64(at + 8, 0n, true);
      v.setBigUint64(at + 16, 0n, true);
      return OK;
    },
    fd_filestat_get: () => NOSYS,
    // No preopened directories: the first call ends the runtime's search for them.
    fd_prestat_get: () => BADF,
    fd_prestat_dir_name: () => BADF,
    path_open: () => NOSYS,
    fd_read(fd: number, iovs: number, len: number, nread: number) {
      if (fd !== 0) return BADF;
      let n = 0;
      for (const [ptr, size] of iovecs(iovs, len)) {
        const chunk = stdin.subarray(read, read + size);
        bytes().set(chunk, ptr);
        read += chunk.length;
        n += chunk.length;
        if (chunk.length < size) break;
      }
      view().setUint32(nread, n, true);
      return OK;
    },
    fd_write(fd: number, iovs: number, len: number, nwritten: number) {
      if (fd !== 1 && fd !== 2) return BADF;
      let n = 0;
      for (const [ptr, size] of iovecs(iovs, len)) {
        (fd === 1 ? out : err).push(bytes().slice(ptr, ptr + size));
        n += size;
      }
      view().setUint32(nwritten, n, true);
      return OK;
    },
    proc_exit(code: number) {
      throw new Exit(code);
    },
    sched_yield: () => OK,
    // Only std's hash-map seeds ask for this; the engine's own randomness comes from its seeded RNG.
    // Fixed bytes keep every output, a safetensors header's key order included, the same on every run.
    random_get(at: number, len: number) {
      bytes().fill(0x5a, at, at + len);
      return OK;
    },
  };
  const instance = await WebAssembly.instantiate(module, { wasi_snapshot_preview1: wasi });
  memory = instance.exports.memory as WebAssembly.Memory;
  try {
    (instance.exports._start as () => void)();
  } catch (e) {
    if (!(e instanceof Exit) || e.code !== 0) {
      // A panic writes its message to stderr before the trap, so that is the part worth showing.
      const text = new TextDecoder().decode(concat(err)).trim();
      throw new Error(`The engine stopped: ${e instanceof Error ? e.message : String(e)}${text ? `\n${text}` : ""}`);
    }
  }
  return new TextDecoder().decode(concat(out));
}

function concat(parts: Uint8Array[]) {
  const all = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) {
    all.set(p, at);
    at += p.length;
  }
  return all;
}
