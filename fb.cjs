'use strict';
const fs = require('node:fs');
let fMod = null;

module.exports = function runFallbackCase(buf, objStart, objEnd, outFd, caseIdx) {
  const parsed = JSON.parse(Buffer.from(buf, objStart, objEnd - objStart).toString('utf8'));
  const oldBuf = Buffer.from(parsed.input.old, 'utf8');
  const newBuf = Buffer.from(parsed.input.new, 'utf8');
  if (!fMod) fMod = new WebAssembly.Module(fs.readFileSync(__dirname + '/s.wasm'));
  const chunks = [];
  const needBytes = oldBuf.length + newBuf.length + 4194304;
  const fmem = new WebAssembly.Memory({ initial: Math.max(80, ((needBytes + 65535) >>> 16) + 8) });
  let fu8 = new Uint8Array(fmem.buffer);
  const finst = new WebAssembly.Instance(fMod, {
    env: {
      memory: fmem,
      flush_out(ptr, len) { if (len > 0) chunks.push(Buffer.from(fu8.slice(ptr, ptr + len))); },
      grow_mem_to(minBytes) {
        const cur = fmem.buffer.byteLength;
        if (minBytes <= cur) return cur;
        fmem.grow(((minBytes - cur + 65535) >>> 16) + 16);
        fu8 = new Uint8Array(fmem.buffer);
        return fmem.buffer.byteLength;
      },
    },
  });
  const fex = finst.exports;
  const fInBase = fex.init_layout(oldBuf.length + newBuf.length + 64, 49152, 65536, fmem.buffer.byteLength);
  fu8 = new Uint8Array(fmem.buffer);
  fu8.set(oldBuf, fInBase);
  fu8.set(newBuf, fInBase + oldBuf.length);
  const rc = fex.diff_raw_texts(fInBase, oldBuf.length, fInBase + oldBuf.length, newBuf.length);
  if (rc !== 0) throw new Error('fallback diff failed: ' + rc);
  const rem = fex.get_out_pos();
  if (rem > 0) chunks.push(Buffer.from(fu8.slice(fex.get_out_base(), fex.get_out_base() + rem)));
  const ansStr = Buffer.concat(chunks).toString('utf8');
  fs.writeSync(outFd, (caseIdx === 0 ? '[' : ',') + JSON.stringify(ansStr));
};
