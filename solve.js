import { readFileSync } from 'node:fs';

const wasmModule = new WebAssembly.Module(readFileSync(new URL('./s.wasm', import.meta.url)));

let memory = null;
let u8 = null;
let ex = null;
let curInCap = 0;
let chunks = null;

function ensureInstance(needInBytes) {
  if (ex !== null && needInBytes <= curInCap) return;
  curInCap = Math.max(3145728, needInBytes + 64);
  const needTotal = curInCap + 4194304;
  memory = new WebAssembly.Memory({ initial: ((needTotal + 65535) >>> 16) + 8 });
  u8 = new Uint8Array(memory.buffer);
  const inst = new WebAssembly.Instance(wasmModule, {
    env: {
      memory,
      flush_out(ptr, len) {
        if (len > 0) chunks.push(Buffer.from(u8.slice(ptr, ptr + len)));
      },
      grow_mem_to(minBytes) {
        const cur = memory.buffer.byteLength;
        if (minBytes <= cur) return cur;
        memory.grow(((minBytes - cur + 65535) >>> 16) + 16);
        u8 = new Uint8Array(memory.buffer);
        return memory.buffer.byteLength;
      },
    },
  });
  ex = inst.exports;
  ex.init_layout(curInCap, 49152, 65536, memory.buffer.byteLength);
  u8 = new Uint8Array(memory.buffer);
}

/** Exact drop-in for makefun-diff 1.0.0 diffPatch({ old, new }). */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const oldBuf = Buffer.from(input.old, 'utf8');
  const newBuf = Buffer.from(input.new, 'utf8');
  const totalIn = oldBuf.length + newBuf.length;
  ensureInstance(totalIn);

  chunks = [];
  const inBase = ex.get_in_base();
  u8.set(oldBuf, inBase);
  u8.set(newBuf, inBase + oldBuf.length);
  const rc = ex.diff_raw_texts(inBase, oldBuf.length, inBase + oldBuf.length, newBuf.length);
  if (rc !== 0) throw new Error('makefun-diff: internal error ' + rc);
  const rem = ex.get_out_pos();
  if (chunks.length === 0) {
    return Buffer.from(memory.buffer, ex.get_out_base(), rem).toString('utf8');
  }
  if (rem > 0) chunks.push(Buffer.from(u8.slice(ex.get_out_base(), ex.get_out_base() + rem)));
  return Buffer.concat(chunks).toString('utf8');
}
