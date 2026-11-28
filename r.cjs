'use strict';
require('node:v8').setFlagsFromString('--no-incremental-marking --no-wasm-tier-up --no-wasm-dynamic-tiering --no-wasm-lazy-compilation --wasm-num-compilation-tasks=1');
const fs = require('node:fs');

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR || '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || '/output';

const INIT_IN_CAP = 3538944;
const SOFT_FILL = 2621440;
const INIT_LINE_CAP = 42000;
const INIT_HT_CAP = 65536;

const memory = new WebAssembly.Memory({ initial: 76 });
let u8 = new Uint8Array(memory.buffer);
let ctrl;
const outFd = fs.openSync(OUTPUT_DIR + '/answers.json', 'w', 0o644);
const inFd = fs.openSync(INPUT_DIR + '/cases.json', 'r');

const ex = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(__dirname + '/d.wasm')), {
  env: {
    memory,
    flush_out(ptr, len) { if (len > 0) fs.writeSync(outFd, u8, ptr, len); },
    grow_mem_to(minBytes) {
      const cur = memory.buffer.byteLength;
      if (minBytes <= cur) return cur;
      memory.grow(((minBytes - cur + 65535) >>> 16) + 16);
      u8 = new Uint8Array(memory.buffer);
      ctrl = new Uint32Array(memory.buffer, ctrlOff, 8);
      return memory.buffer.byteLength;
    },
  },
}).exports;

let inCap = INIT_IN_CAP;
const ctrlOff = ex.init_layout(inCap, INIT_LINE_CAP, INIT_HT_CAP, memory.buffer.byteLength);
ctrl = new Uint32Array(memory.buffer, ctrlOff, 8);
let inBase = ctrl[0];
let bufStart = inBase;
let bufEnd = inBase;
let eof = false;

function refill(mode) {
  const avail = bufEnd - bufStart;
  if (mode === 2) {
    const saved = u8.slice(bufStart, bufEnd);
    const savedCaseIdx = ctrl[6];
    inCap = Math.max(inCap * 2, avail + 2097152);
    const need = inCap + 4194304;
    if (memory.buffer.byteLength < need) {
      memory.grow(((need - memory.buffer.byteLength + 65535) >>> 16) + 16);
      u8 = new Uint8Array(memory.buffer);
    }
    ex.init_layout(inCap, INIT_LINE_CAP, INIT_HT_CAP, memory.buffer.byteLength);
    ctrl = new Uint32Array(memory.buffer, ctrlOff, 8);
    ctrl[6] = savedCaseIdx;
    inBase = ctrl[0];
    u8.set(saved, inBase);
    bufStart = inBase;
    bufEnd = inBase + saved.length;
  } else if (bufStart > inBase) {
    if (avail > 0) u8.copyWithin(inBase, bufStart, bufEnd);
    bufStart = inBase;
    bufEnd = inBase + avail;
  }
  const target = inBase + (mode === 0 ? SOFT_FILL : inCap);
  while (!eof && bufEnd < target) {
    const n = fs.readSync(inFd, u8, bufEnd, target - bufEnd, null);
    if (n === 0) { eof = true; break; }
    bufEnd += n;
  }
}

refill(0);

for (;;) {
  if (!eof && (bufEnd - bufStart) < 2520000) refill(0);
  const st = ex.process_next_case(bufStart, bufEnd);
  if (st === 0) {
    bufStart = ctrl[3];
  } else if (st === 1) {
    const rem = ctrl[2];
    if (rem > 0) fs.writeSync(outFd, u8, ctrl[1], rem);
    break;
  } else if (st === 2) {
    if (eof) throw new Error('Unexpected EOF in cases.json');
    refill((bufStart === inBase && bufEnd === inBase + inCap) ? 2 : 1);
  } else if (st === 3) {
    const fbStart = ctrl[4];
    const fbEnd = ctrl[5];
    bufStart = ctrl[3];
    require('./fb.cjs')(memory.buffer, fbStart, fbEnd, outFd, ctrl[6]);
    ctrl[6] = ctrl[6] + 1;
  } else {
    throw new Error('WASM diff error: ' + st);
  }
}

fs.closeSync(inFd);
fs.closeSync(outFd);
