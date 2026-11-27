// Ultra-Fast 100%-Exact makefun-diff 1.0.0 Engine (SIMD128 WASM v7)
// Compiled twice:
//   -DJSON_ONLY -> d.wasm (compact ~12 KB zero-copy streaming JSON engine for main.ts / r.cjs)
//   -DRAW_ONLY  -> s.wasm (standalone raw-text engine for solve.js & rare fallback)
//
// Core Architecture:
//   1. 64B-bitmask-draining SIMD128 raw-JSON scanner with any_true skip & 32-bit CRLF (\r\n) fast-path
//   2. Zero-collision 3-point 64-bit O(1) hash + 128 KiB uint16_t L2 HT + 8-byte packed IdMeta + 64-bit bytes_eq
//   3. 64B SIMD128 Block-Sync B-follows-A scanner with 2-byte prefix filter & hoisted bounds
//   4. 32-bit packed (a_pos|b_pos) Run-Collapsed Weighted Pareto-LIS + Unmatchable-Cancelled Exact Kadane-Phi
//   5. Clamped-Range Exact Local Myers + O(1) 1xN/Nx1/2x2 Fast-Paths + Zero-Branch Batched Hunk Emitter

#include <stdint.h>
#include <stddef.h>
#include <wasm_simd128.h>

extern void flush_out(uint32_t ptr, uint32_t len);
extern int32_t grow_mem_to(uint32_t min_bytes);
extern unsigned char __heap_base;

#define ST_OK             0
#define ST_DONE           1
#define ST_NEED_MORE      2
#define ST_FALLBACK_JSON  3
#define ST_ERR            -1

#define OUT_CAP   262144u   // 256 KiB warm L2 output buffer (+ 64B SIMD store slack)
#define OUT_FLUSH 196608u   // Flush at 192 KiB (64 KiB headroom per hunk)

#ifdef JSON_ONLY
#define IS_JSON 1
#define JSON_HT_CAP  65536u
#define JSON_HT_MASK 65535u
#define JSON_HT_LIM  49152u
// Compact 8-byte IdMeta & 16-bit line IDs (supports up to 49,152 lines & 4 MiB inBuf; falls back cleanly to s.wasm if exceeded)
typedef uint16_t Lid;
typedef uint16_t HtSlot;
typedef struct {
  uint32_t off_len; // bits 10..31: rel_off (<4MiB), bits 0..9: len (<1023)
  uint16_t a_pos;   // 0..65534: unique in A; 65535: duplicate in A
  uint16_t b_pos;   // 0: unseen in B; 1..65534: unique in B at val-1; 65535: duplicate in B
} IdMeta;
#define POS_DUP 0xFFFFu
#define META_A_UNIQUE(m)   ((m)->a_pos != POS_DUP)
#define META_B_UNIQUE(m)   ((uint16_t)((m)->b_pos - 1u) < (POS_DUP - 1u))
#define META_B_UNSEEN(m)   ((m)->b_pos == 0u)
#define META_A_MARK_DUP(m) ((m)->a_pos = POS_DUP)
#define META_B_RECORD(m, idx1) do { uint16_t _bp = (m)->b_pos; (m)->b_pos = (_bp == 0u) ? (uint16_t)(idx1) : POS_DUP; } while (0)
static inline uint32_t meta_ab32(const IdMeta* m) {
  uint32_t v;
  __builtin_memcpy(&v, &m->a_pos, 4);
  return v;
}
#else
#define IS_JSON 0
typedef uint32_t Lid;
typedef uint32_t HtSlot;
typedef struct {
  uint32_t off;
  uint32_t len;
  int32_t  a_pos;   // >=0: unique in A; -1: duplicate
  int32_t  b_pos;   // 0: unseen; >0: unique at val-1; -1: duplicate
} IdMeta;
#define ID_BITS 20u
#define ID_MASK ((1u << ID_BITS) - 1u)
#define META_A_UNIQUE(m)   ((m)->a_pos >= 0)
#define META_B_UNIQUE(m)   ((m)->b_pos > 0)
#define META_B_UNSEEN(m)   ((m)->b_pos == 0)
#define META_A_MARK_DUP(m) ((m)->a_pos = -1)
#define META_B_RECORD(m, idx1) do { int32_t _bp = (m)->b_pos; (m)->b_pos = (_bp == 0) ? (int32_t)(idx1) : -1; } while (0)
#endif

typedef struct { int32_t o, p, dels, ins; } Change;
typedef struct { int32_t first_x, first_y, last_x, last_y, w; } URun;
typedef struct { int32_t end_y, total_w, run_idx; } Pareto;

// Shared 32-byte control block at g_heap[0..31] (eliminates getter export wrappers):
//   ctrl[0] = in_base, ctrl[1] = out_base, ctrl[2] = out_pos, ctrl[3] = next_pos,
//   ctrl[4] = fb_start, ctrl[5] = fb_end, ctrl[6] = case_idx
static uint32_t* g_ctrl;
static uint8_t*  g_heap;
static uint32_t  g_heap_addr;
static uint32_t  g_mem_bytes;

static uint8_t*  g_out_buf;
static uint32_t  g_out_pos;

static uint8_t*  g_in_buf;
static uint32_t  g_in_cap;

static uint32_t  g_line_cap;
static uint32_t* g_a_off;
static uint32_t* g_b_off;
static Lid*      g_a_id;
static Lid*      g_b_id;
static IdMeta*   g_meta;

static uint32_t  g_ht_cap;
static HtSlot*   g_ht;

static uint32_t  g_scratch_off;
static uint32_t  g_case_idx;
static uint32_t  g_distinct;

static const char DIGITS2[200] =
  "0001020304050607080910111213141516171819"
  "2021222324252627282930313233343536373839"
  "4041424344454647484950515253545556575859"
  "6061626364656667686970717273747576777879"
  "8081828384858687888990919293949596979899";

static inline uint32_t align16(uint32_t x) { return (x + 15u) & ~15u; }

static __attribute__((noinline, cold, minsize)) int ensure_heap(uint32_t heap_end_off) {
  uint32_t need = g_heap_addr + heap_end_off;
  if (need <= g_mem_bytes) return 1;
  int32_t got = grow_mem_to(need);
  if (got < 0) return 0;
  g_mem_bytes = (uint32_t)got;
  return 1;
}

// Zero-collision 3-point 64-bit O(1) hash:
// Samples 1/4, 1/2, and near-end (avoiding shared indentation prefixes and \r\n suffixes).
static inline uint32_t hash_o1(const uint8_t* p, uint32_t len) {
  if (__builtin_expect(len >= 16u, 1)) {
    uint64_t a, b, c;
    __builtin_memcpy(&a, p + (len >> 2), 8);
    __builtin_memcpy(&b, p + (len >> 1), 8);
    __builtin_memcpy(&c, p + len - 10u, 8);
    uint64_t h = (a * 0x9E3779B185EBCA87ULL) ^ (b * 0xC2B2AE3D27D4EB4FULL) ^ (c * 0x165667B19E3779F9ULL) ^ len;
    return (uint32_t)(h ^ (h >> 32));
  }
  if (len >= 8u) {
    uint64_t a, b;
    __builtin_memcpy(&a, p, 8);
    __builtin_memcpy(&b, p + len - 8u, 8);
    uint64_t h = (a * 0x9E3779B185EBCA87ULL) ^ (b * 0xC2B2AE3D27D4EB4FULL) ^ len;
    return (uint32_t)(h ^ (h >> 32));
  }
  uint64_t a;
  __builtin_memcpy(&a, p, 8);
  a <<= ((8u - len) << 3);
  uint64_t h = (a ^ len) * 0x9E3779B185EBCA87ULL;
  return (uint32_t)(h ^ (h >> 32));
}

// Ultra-fast 64-bit scalar + SIMD128 equality check (little-endian WASM).
static inline int bytes_eq(const uint8_t* a, const uint8_t* b, uint32_t len) {
  if (__builtin_expect(len <= 8u, 1)) {
    uint64_t va, vb;
    __builtin_memcpy(&va, a, 8);
    __builtin_memcpy(&vb, b, 8);
    return ((va ^ vb) << ((8u - len) << 3)) == 0ULL;
  }
  if (__builtin_expect(len <= 16u, 1)) {
    uint64_t va0, vb0, va1, vb1;
    __builtin_memcpy(&va0, a, 8); __builtin_memcpy(&vb0, b, 8);
    __builtin_memcpy(&va1, a + len - 8u, 8); __builtin_memcpy(&vb1, b + len - 8u, 8);
    return ((va0 ^ vb0) | (va1 ^ vb1)) == 0ULL;
  }
  if (wasm_v128_any_true(wasm_v128_xor(wasm_v128_load(a), wasm_v128_load(b)))) return 0;
  if (wasm_v128_any_true(wasm_v128_xor(wasm_v128_load(a + len - 16u), wasm_v128_load(b + len - 16u)))) return 0;
  uint32_t i = 16u, end = len - 16u;
  while (i < end) {
    if (wasm_v128_any_true(wasm_v128_xor(wasm_v128_load(a + i), wasm_v128_load(b + i)))) return 0;
    i += 16u;
  }
  return 1;
}

static inline uint32_t simd_match_len(const uint8_t* a, const uint8_t* b, uint32_t limit) {
  uint32_t i = 0;
  while (i + 64u <= limit) {
    v128_t d0 = wasm_v128_xor(wasm_v128_load(a + i),      wasm_v128_load(b + i));
    v128_t d1 = wasm_v128_xor(wasm_v128_load(a + i + 16), wasm_v128_load(b + i + 16));
    v128_t d2 = wasm_v128_xor(wasm_v128_load(a + i + 32), wasm_v128_load(b + i + 32));
    v128_t d3 = wasm_v128_xor(wasm_v128_load(a + i + 48), wasm_v128_load(b + i + 48));
    v128_t any = wasm_v128_or(wasm_v128_or(d0, d1), wasm_v128_or(d2, d3));
    if (wasm_v128_any_true(any)) {
      v128_t z = wasm_i8x16_splat(0);
      uint32_t m = (~(uint32_t)wasm_i8x16_bitmask(wasm_i8x16_eq(d0, z))) & 0xffffu;
      if (m) return i + (uint32_t)__builtin_ctz(m);
      m = (~(uint32_t)wasm_i8x16_bitmask(wasm_i8x16_eq(d1, z))) & 0xffffu;
      if (m) return i + 16u + (uint32_t)__builtin_ctz(m);
      m = (~(uint32_t)wasm_i8x16_bitmask(wasm_i8x16_eq(d2, z))) & 0xffffu;
      if (m) return i + 32u + (uint32_t)__builtin_ctz(m);
      m = (~(uint32_t)wasm_i8x16_bitmask(wasm_i8x16_eq(d3, z))) & 0xffffu;
      return i + 48u + (uint32_t)__builtin_ctz(m);
    }
    i += 64u;
  }
  while (i + 16u <= limit) {
    v128_t d = wasm_v128_xor(wasm_v128_load(a + i), wasm_v128_load(b + i));
    if (wasm_v128_any_true(d)) {
      uint32_t m = (~(uint32_t)wasm_i8x16_bitmask(wasm_i8x16_eq(d, wasm_i8x16_splat(0)))) & 0xffffu;
      return i + (uint32_t)__builtin_ctz(m);
    }
    i += 16u;
  }
  while (i < limit && a[i] == b[i]) i++;
  return i;
}

__attribute__((export_name("init_layout"), minsize))
uint32_t init_layout(uint32_t in_cap, uint32_t line_cap, uint32_t ht_cap, uint32_t mem_bytes) {
  g_heap_addr = align16((uint32_t)(uintptr_t)&__heap_base);
  g_heap = (uint8_t*)(uintptr_t)g_heap_addr;
  g_mem_bytes = mem_bytes;

  uint32_t off = 0;
  g_ctrl = (uint32_t*)(g_heap + off); off = align16(off + 32u);

  g_out_buf = g_heap + off; off = align16(off + OUT_CAP + 64u);
  g_out_pos = 0;

  g_in_buf = g_heap + off;
  g_in_cap = align16(in_cap);
  off = align16(off + g_in_cap + 64u);

#ifdef JSON_ONLY
  ht_cap = JSON_HT_CAP;
  if (line_cap > JSON_HT_LIM) line_cap = JSON_HT_LIM;
#endif

  g_line_cap = line_cap;
  g_a_off = (uint32_t*)(g_heap + off); off = align16(off + (line_cap + 1u) * 4u);
  g_b_off = (uint32_t*)(g_heap + off); off = align16(off + (line_cap + 1u) * 4u);
  g_a_id  = (Lid*)(g_heap + off);      off = align16(off + line_cap * (uint32_t)sizeof(Lid));
  g_b_id  = (Lid*)(g_heap + off);      off = align16(off + line_cap * (uint32_t)sizeof(Lid));
  g_meta  = (IdMeta*)(g_heap + off);   off = align16(off + (line_cap + 1u) * (uint32_t)sizeof(IdMeta));

  g_ht_cap = ht_cap;
  g_ht     = (HtSlot*)(g_heap + off);  off = align16(off + ht_cap * (uint32_t)sizeof(HtSlot));

  g_scratch_off = off;
  g_case_idx = 0;
  g_distinct = 0;
  if (!ensure_heap(off + 196608u)) return 0;

  g_ctrl[0] = (uint32_t)(uintptr_t)g_in_buf;
  g_ctrl[1] = (uint32_t)(uintptr_t)g_out_buf;
  g_ctrl[2] = 0;
  g_ctrl[3] = 0;
  g_ctrl[4] = 0;
  g_ctrl[5] = 0;
  g_ctrl[6] = 0;
#ifdef JSON_ONLY
  return g_heap_addr;
#else
  return (uint32_t)(uintptr_t)g_in_buf;
#endif
}

#ifndef JSON_ONLY
__attribute__((export_name("get_in_base")))  uint32_t get_in_base(void)  { return (uint32_t)(uintptr_t)g_in_buf; }
__attribute__((export_name("get_out_base"))) uint32_t get_out_base(void) { return (uint32_t)(uintptr_t)g_out_buf; }
__attribute__((export_name("get_out_pos")))  uint32_t get_out_pos(void)  { return g_out_pos; }

static __attribute__((noinline, cold, minsize)) int ensure_line_cap(uint32_t need) {
  if (need <= g_line_cap) return 1;
  uint32_t new_cap = g_line_cap;
  while (new_cap < need) new_cap <<= 1;
  uint32_t new_ht_cap = g_ht_cap;
  while (new_ht_cap < new_cap * 2u) new_ht_cap <<= 1;

  uint32_t old_cap = g_line_cap;
  uint32_t off = g_scratch_off;
  uint32_t total = (new_cap + 1u) * (8u + (uint32_t)sizeof(IdMeta)) + new_cap * 2u * (uint32_t)sizeof(Lid) + new_ht_cap * 4u + 524288u;
  if (!ensure_heap(off + total)) return 0;

  uint32_t* na_off = (uint32_t*)(g_heap + off); off = align16(off + (new_cap + 1u) * 4u);
  uint32_t* nb_off = (uint32_t*)(g_heap + off); off = align16(off + (new_cap + 1u) * 4u);
  Lid*      na_id  = (Lid*)(g_heap + off);      off = align16(off + new_cap * (uint32_t)sizeof(Lid));
  Lid*      nb_id  = (Lid*)(g_heap + off);      off = align16(off + new_cap * (uint32_t)sizeof(Lid));
  IdMeta*   nmeta  = (IdMeta*)(g_heap + off);   off = align16(off + (new_cap + 1u) * (uint32_t)sizeof(IdMeta));
  uint32_t* nht    = (uint32_t*)(g_heap + off); off = align16(off + new_ht_cap * 4u);

  __builtin_memcpy(na_off, g_a_off, (old_cap + 1u) * 4u);
  __builtin_memcpy(nb_off, g_b_off, (old_cap + 1u) * 4u);
  __builtin_memcpy(na_id,  g_a_id,  old_cap * sizeof(Lid));
  __builtin_memcpy(nb_id,  g_b_id,  old_cap * sizeof(Lid));
  __builtin_memcpy(nmeta,  g_meta,  (old_cap + 1u) * sizeof(IdMeta));

  g_a_off = na_off; g_b_off = nb_off; g_a_id = na_id; g_b_id = nb_id;
  g_meta = nmeta; g_ht = nht; g_ht_cap = new_ht_cap; g_line_cap = new_cap;
  g_scratch_off = off;

  __builtin_memset(nht, 0, new_ht_cap * 4u);
  uint32_t mask = new_ht_cap - 1u;
  for (uint32_t id = 1u; id <= g_distinct; id++) {
    uint32_t h = hash_o1(g_in_buf + nmeta[id].off, nmeta[id].len);
    uint32_t tag = h >> ID_BITS;
    uint32_t slot = h & mask;
    while (nht[slot] != 0u) slot = (slot + 1u) & mask;
    nht[slot] = (tag << ID_BITS) | id;
  }
  return 1;
}

static __attribute__((noinline, cold, minsize)) int rehash_ht(uint32_t distinct) {
  uint32_t new_cap = g_ht_cap << 1;
  uint32_t off = g_scratch_off;
  if (!ensure_heap(off + new_cap * 4u + 262144u)) return 0;
  uint32_t* nht = (uint32_t*)(g_heap + off);
  __builtin_memset(nht, 0, new_cap * 4u);
  uint32_t mask = new_cap - 1u;
  IdMeta* meta = g_meta;
  for (uint32_t id = 1u; id <= distinct; id++) {
    uint32_t h = hash_o1(g_in_buf + meta[id].off, meta[id].len);
    uint32_t tag = h >> ID_BITS;
    uint32_t slot = h & mask;
    while (nht[slot] != 0u) slot = (slot + 1u) & mask;
    nht[slot] = (tag << ID_BITS) | id;
  }
  g_ht = nht; g_ht_cap = new_cap; g_scratch_off = align16(off + new_cap * 4u);
  return 1;
}
#endif

// ---------- Fast Zero-Runtime-Call SIMD128 Output Emitter ----------

static inline void out_flush_now(void) {
  if (g_out_pos > 0) {
    flush_out((uint32_t)(uintptr_t)g_out_buf, g_out_pos);
    g_out_pos = 0;
  }
}

static __attribute__((noinline)) uint8_t* put_u32(uint8_t* dst, uint32_t v) {
  if (v < 10u) { *dst++ = (uint8_t)('0' + v); return dst; }
  if (v < 100u) {
    uint32_t idx = v * 2u;
    dst[0] = (uint8_t)DIGITS2[idx];
    dst[1] = (uint8_t)DIGITS2[idx + 1u];
    return dst + 2;
  }
  if (v < 10000u) {
    uint32_t hi = v / 100u;
    uint32_t lo = (v - hi * 100u) * 2u;
    if (hi >= 10u) {
      uint32_t hidx = hi * 2u;
      dst[0] = (uint8_t)DIGITS2[hidx];
      dst[1] = (uint8_t)DIGITS2[hidx + 1u];
      dst += 2;
    } else {
      *dst++ = (uint8_t)('0' + hi);
    }
    dst[0] = (uint8_t)DIGITS2[lo];
    dst[1] = (uint8_t)DIGITS2[lo + 1u];
    return dst + 2;
  }
  uint8_t tmp[12];
  uint32_t n = 0;
  while (v >= 100u) {
    uint32_t q = v / 100u;
    uint32_t r = (v - q * 100u) * 2u;
    tmp[n++] = (uint8_t)DIGITS2[r + 1u];
    tmp[n++] = (uint8_t)DIGITS2[r];
    v = q;
  }
  if (v >= 10u) {
    uint32_t r = v * 2u;
    tmp[n++] = (uint8_t)DIGITS2[r + 1u];
    tmp[n++] = (uint8_t)DIGITS2[r];
  } else {
    tmp[n++] = (uint8_t)('0' + v);
  }
  for (uint32_t i = 0; i < n; i++) dst[i] = tmp[n - 1u - i];
  return dst + n;
}

static inline uint8_t* put_line_unchecked(uint8_t* dst, const uint8_t* src, uint8_t op, uint32_t len) {
  *dst++ = op;
  if (__builtin_expect(len <= 64u, 1)) {
    wasm_v128_store(dst, wasm_v128_load(src));
    if (len > 16u) {
      wasm_v128_store(dst + 16, wasm_v128_load(src + 16));
      if (len > 32u) {
        wasm_v128_store(dst + 32, wasm_v128_load(src + 32));
        if (len > 48u) {
          wasm_v128_store(dst + 48, wasm_v128_load(src + 48));
        }
      }
    }
  } else {
    uint32_t k = 0;
    while (k < len) {
      wasm_v128_store(dst + k, wasm_v128_load(src + k));
      k += 16u;
    }
  }
  return dst + len;
}

static inline uint8_t* put_line_range(uint8_t* dst, const uint32_t* offs, const uint8_t* in_buf, int32_t from, int32_t to, uint8_t op) {
  uint32_t loff = offs[from];
  for (int32_t k = from; k < to; k++) {
    uint32_t next = offs[k + 1];
    dst = put_line_unchecked(dst, in_buf + loff, op, next - loff);
    loff = next;
  }
  return dst;
}

static __attribute__((noinline, cold, minsize)) void emit_line_checked(uint8_t op, uint32_t rel_off, uint32_t len, int is_bare) {
  if (g_out_pos + len + 24u > OUT_CAP) out_flush_now();
  if (len + 24u <= OUT_CAP) {
    uint8_t* dst = put_line_unchecked(g_out_buf + g_out_pos, g_in_buf + rel_off, op, len);
    g_out_pos = (uint32_t)(dst - g_out_buf);
  } else {
    g_out_buf[0] = op;
    flush_out((uint32_t)(uintptr_t)g_out_buf, 1u);
    g_out_pos = 0;
    uint32_t done = 0;
    while (done < len) {
      uint32_t chunk = len - done;
      if (chunk > OUT_CAP) chunk = OUT_CAP;
      __builtin_memcpy(g_out_buf, g_in_buf + rel_off + done, chunk);
      flush_out((uint32_t)(uintptr_t)g_out_buf, chunk);
      done += chunk;
    }
  }
  if (is_bare) {
    if (g_out_pos + 8u > OUT_CAP) out_flush_now();
    uint8_t* p = g_out_buf + g_out_pos;
    if (IS_JSON) { p[0]='\\'; p[1]='n'; p[2]='%'; p[3]='\\'; p[4]='n'; g_out_pos += 5u; }
    else         { p[0]='\n'; p[1]='%'; p[2]='\n'; g_out_pos += 3u; }
  }
}

static __attribute__((noinline, cold, minsize)) void emit_hunk_slow(
    const Change* changes, int32_t i, int32_t h_end,
    int32_t old_start, int32_t old_end, int32_t new_start, int32_t new_end,
    uint32_t n, uint32_t m, int old_bare, int new_bare) {
  if (g_out_pos + 96u > OUT_CAP) out_flush_now();
  uint8_t* dst = g_out_buf + g_out_pos;
  *dst++ = '@'; *dst++ = ' ';
  dst = put_u32(dst, (uint32_t)(old_start + 1)); *dst++ = ' ';
  dst = put_u32(dst, (uint32_t)(old_end - old_start)); *dst++ = ' ';
  dst = put_u32(dst, (uint32_t)(new_start + 1)); *dst++ = ' ';
  dst = put_u32(dst, (uint32_t)(new_end - new_start));
  if (IS_JSON) { *dst++ = '\\'; *dst++ = 'n'; } else *dst++ = '\n';
  g_out_pos = (uint32_t)(dst - g_out_buf);

  const uint32_t* a_off = g_a_off;
  const uint32_t* b_off = g_b_off;
  int32_t at = old_start;
  for (int32_t ci = i; ci < h_end; ci++) {
    const Change* c = &changes[ci];
    for (; at < c->o; at++) {
      uint32_t loff = a_off[at];
      emit_line_checked('=', loff, a_off[at + 1] - loff, old_bare && (uint32_t)at == n - 1u);
    }
    for (int32_t k = 0; k < c->dels; k++) {
      uint32_t idx = (uint32_t)(c->o + k);
      uint32_t loff = a_off[idx];
      emit_line_checked('-', loff, a_off[idx + 1u] - loff, old_bare && idx == n - 1u);
    }
    for (int32_t k = 0; k < c->ins; k++) {
      uint32_t idx = (uint32_t)(c->p + k);
      uint32_t loff = b_off[idx];
      emit_line_checked('+', loff, b_off[idx + 1u] - loff, new_bare && idx == m - 1u);
    }
    at = c->o + c->dels;
  }
  for (; at < old_end; at++) {
    uint32_t loff = a_off[at];
    emit_line_checked('=', loff, a_off[at + 1] - loff, old_bare && (uint32_t)at == n - 1u);
  }
}

static __attribute__((noinline)) void emit_hunks(
    const Change* changes, int32_t num_changes, uint32_t n, uint32_t m, int old_bare, int new_bare) {
  uint32_t total_del = 0, total_ins = 0, num_hunks = 0;
  for (int32_t i = 0; i < num_changes; i++) {
    total_del += (uint32_t)changes[i].dels;
    total_ins += (uint32_t)changes[i].ins;
    if (i == 0 || changes[i].o - (changes[i - 1].o + changes[i - 1].dels) > 6) num_hunks++;
  }

  if (g_out_pos + 128u > OUT_CAP) out_flush_now();
  uint8_t* dst = g_out_buf + g_out_pos;
  __builtin_memcpy(dst, "makefun-diff/1 old=", 19); dst += 19;
  dst = put_u32(dst, n);
  __builtin_memcpy(dst, " new=", 5); dst += 5;
  dst = put_u32(dst, m);
  __builtin_memcpy(dst, " hunks=", 7); dst += 7;
  dst = put_u32(dst, num_hunks);
  __builtin_memcpy(dst, " deleted=", 9); dst += 9;
  dst = put_u32(dst, total_del);
  __builtin_memcpy(dst, " inserted=", 10); dst += 10;
  dst = put_u32(dst, total_ins);
  if (IS_JSON) { *dst++ = '\\'; *dst++ = 'n'; } else *dst++ = '\n';

  const uint32_t* a_off = g_a_off;
  const uint32_t* b_off = g_b_off;
  const uint8_t* in_buf = g_in_buf;
  uint8_t* const out_base = g_out_buf;

  int32_t i = 0;
  while (i < num_changes) {
    int32_t h_end = i + 1;
    while (h_end < num_changes &&
           changes[h_end].o - (changes[h_end - 1].o + changes[h_end - 1].dels) <= 6) {
      h_end++;
    }
    const Change* first = &changes[i];
    const Change* last  = &changes[h_end - 1];
    int32_t old_start = first->o > 3 ? (first->o - 3) : 0;
    int32_t new_start = first->p - (first->o - old_start);
    int32_t tail_avail = (int32_t)n - (last->o + last->dels);
    int32_t after = tail_avail < 3 ? tail_avail : 3;
    int32_t old_end = last->o + last->dels + after;
    int32_t new_end = last->p + last->ins + after;

    uint32_t old_bytes = a_off[old_end] - a_off[old_start];
    uint32_t new_bytes = b_off[new_end] - b_off[new_start];
    uint32_t hunk_max = 96u + old_bytes + new_bytes + (uint32_t)((old_end - old_start) + (new_end - new_start)) * 2u;
    int has_bare = (old_bare && (uint32_t)old_end == n) || (new_bare && (uint32_t)new_end == m);

    uint32_t cur_pos = (uint32_t)(dst - out_base);
    if (__builtin_expect(cur_pos + hunk_max <= OUT_CAP && !has_bare, 1)) {
      *dst++ = '@'; *dst++ = ' ';
      dst = put_u32(dst, (uint32_t)(old_start + 1)); *dst++ = ' ';
      dst = put_u32(dst, (uint32_t)(old_end - old_start)); *dst++ = ' ';
      dst = put_u32(dst, (uint32_t)(new_start + 1)); *dst++ = ' ';
      dst = put_u32(dst, (uint32_t)(new_end - new_start));
      if (IS_JSON) { *dst++ = '\\'; *dst++ = 'n'; } else *dst++ = '\n';

      int32_t at = old_start;
      for (int32_t ci = i; ci < h_end; ci++) {
        const Change* c = &changes[ci];
        if (at < c->o) dst = put_line_range(dst, a_off, in_buf, at, c->o, '=');
        if (c->dels > 0) dst = put_line_range(dst, a_off, in_buf, c->o, c->o + c->dels, '-');
        if (c->ins > 0) dst = put_line_range(dst, b_off, in_buf, c->p, c->p + c->ins, '+');
        at = c->o + c->dels;
      }
      if (at < old_end) dst = put_line_range(dst, a_off, in_buf, at, old_end, '=');
    } else {
      g_out_pos = cur_pos;
      emit_hunk_slow(changes, i, h_end, old_start, old_end, new_start, new_end, n, m, old_bare, new_bare);
      dst = out_base + g_out_pos;
    }

    if ((uint32_t)(dst - out_base) >= OUT_FLUSH) {
      g_out_pos = (uint32_t)(dst - out_base);
      out_flush_now();
      dst = out_base;
    }
    i = h_end;
  }

  g_out_pos = (uint32_t)(dst - out_base);
}

// ---------- Hash Table Intern / Lookup ----------

#ifdef JSON_ONLY
static __attribute__((noinline, cold, minsize)) uint32_t ht_intern_a_cold(uint32_t line_idx, uint32_t rel_off, uint32_t len) {
  const uint8_t* buf = g_in_buf;
  const uint8_t* ptr = buf + rel_off;
  uint32_t slot = hash_o1(ptr, len) & JSON_HT_MASK;
  uint16_t* ht = g_ht;
  IdMeta* meta = g_meta;
  for (;;) {
    uint32_t id = ht[slot];
    if (id == 0u) {
      id = ++g_distinct;
      ht[slot] = (uint16_t)id;
      uint64_t packed = (uint64_t)((rel_off << 10) | len) | ((uint64_t)(uint16_t)line_idx << 32);
      __builtin_memcpy(&meta[id], &packed, 8);
      return id;
    }
    IdMeta* m = &meta[id];
    uint32_t ol = m->off_len;
    if ((ol & 1023u) == len && bytes_eq(buf + (ol >> 10), ptr, len)) {
      m->a_pos = POS_DUP;
      return id;
    }
    slot = (slot + 1u) & JSON_HT_MASK;
  }
}

static __attribute__((noinline)) uint32_t ht_lookup_b(uint32_t rel_off, uint32_t len) {
  const uint8_t* buf = g_in_buf;
  const uint8_t* ptr = buf + rel_off;
  uint32_t slot = hash_o1(ptr, len) & JSON_HT_MASK;
  const uint16_t* ht = g_ht;
  const IdMeta* meta = g_meta;
  for (;;) {
    uint32_t id = ht[slot];
    if (id == 0u) return 0u;
    const IdMeta* m = &meta[id];
    uint32_t ol = m->off_len;
    if ((ol & 1023u) == len && bytes_eq(buf + (ol >> 10), ptr, len)) return id;
    slot = (slot + 1u) & JSON_HT_MASK;
  }
}
#else
static __attribute__((noinline)) uint32_t ht_intern_a(uint32_t line_idx, uint32_t rel_off, uint32_t len, uint32_t* p_distinct) {
  const uint8_t* ptr = g_in_buf + rel_off;
  uint32_t h = hash_o1(ptr, len);
  uint32_t tag_shifted = h & ~ID_MASK;
  uint32_t mask = g_ht_cap - 1u;
  uint32_t slot = h & mask;
  uint32_t* ht = g_ht;
  IdMeta* meta = g_meta;
  for (;;) {
    uint32_t entry = ht[slot];
    if (entry == 0u) {
      uint32_t id = ++(*p_distinct);
      g_distinct = id;
      ht[slot] = tag_shifted | id;
      IdMeta* m = &meta[id];
      m->off = rel_off;
      m->len = len;
      m->a_pos = (int32_t)line_idx;
      m->b_pos = 0;
      return id;
    }
    if ((entry & ~ID_MASK) == tag_shifted) {
      uint32_t id = entry & ID_MASK;
      IdMeta* m = &meta[id];
      if (m->len == len && bytes_eq(g_in_buf + m->off, ptr, len)) {
        if (m->a_pos >= 0) m->a_pos = -1;
        return id;
      }
    }
    slot = (slot + 1u) & mask;
  }
}

static __attribute__((noinline)) uint32_t ht_lookup_b(uint32_t rel_off, uint32_t len) {
  const uint8_t* ptr = g_in_buf + rel_off;
  uint32_t h = hash_o1(ptr, len);
  uint32_t tag_shifted = h & ~ID_MASK;
  uint32_t mask = g_ht_cap - 1u;
  uint32_t slot = h & mask;
  const uint32_t* ht = g_ht;
  const IdMeta* meta = g_meta;
  for (;;) {
    uint32_t entry = ht[slot];
    if (entry == 0u) return 0u;
    if ((entry & ~ID_MASK) == tag_shifted) {
      uint32_t id = entry & ID_MASK;
      const IdMeta* m = &meta[id];
      if (m->len == len && bytes_eq(g_in_buf + m->off, ptr, len)) return id;
    }
    slot = (slot + 1u) & mask;
  }
}
#endif

// ---------- Exact Clamped-Range Local Myers + O(1) 1xN / Nx1 / 2x2 Fast-Paths ----------

static inline int32_t emit_change(Change* changes, int32_t cnt, int32_t o, int32_t p, int32_t dels, int32_t ins) {
  if (cnt > 0) {
    Change* prev = &changes[cnt - 1];
    if (prev->o + prev->dels == o && prev->p + prev->ins == p) {
      prev->dels += dels;
      prev->ins += ins;
      return cnt;
    }
  }
  changes[cnt].o = o;
  changes[cnt].p = p;
  changes[cnt].dels = dels;
  changes[cnt].ins = ins;
  return cnt + 1;
}

static __attribute__((noinline)) int32_t solve_gap_myers_core(int32_t gx0, int32_t gy0, int32_t gx1, int32_t gy1,
                                                              Change* changes, int32_t cnt, uint32_t myers_heap_off) {
  const Lid* A = g_a_id;
  const Lid* B = g_b_id;

  while (gx0 < gx1 && gy0 < gy1 && A[gx0] == B[gy0]) { gx0++; gy0++; }

  int32_t lenA = gx1 - gx0;
  int32_t lenB = gy1 - gy0;
  if (lenA == 0) {
    if (lenB > 0) cnt = emit_change(changes, cnt, gx0, gy0, 0, lenB);
    return cnt;
  }
  if (lenB == 0) {
    return emit_change(changes, cnt, gx0, gy0, lenA, 0);
  }
  if (lenA == 1) {
    Lid target = A[gx0];
    for (int32_t j = 1; j < lenB; j++) {
      if (B[gy0 + j] == target) {
        cnt = emit_change(changes, cnt, gx0, gy0, 0, j);
        if (j + 1 < lenB) cnt = emit_change(changes, cnt, gx0 + 1, gy0 + j + 1, 0, lenB - 1 - j);
        return cnt;
      }
    }
    return emit_change(changes, cnt, gx0, gy0, 1, lenB);
  }
  if (lenB == 1) {
    Lid target = B[gy0];
    for (int32_t i = 1; i < lenA; i++) {
      if (A[gx0 + i] == target) {
        cnt = emit_change(changes, cnt, gx0, gy0, i, 0);
        if (i + 1 < lenA) cnt = emit_change(changes, cnt, gx0 + i + 1, gy0 + 1, lenA - 1 - i, 0);
        return cnt;
      }
    }
    return emit_change(changes, cnt, gx0, gy0, lenA, 1);
  }
  // Exact O(1) 2x2 fast-path (a0 != b0 guaranteed after prefix strip; deletion-wins-ties verified!)
  if (lenA == 2 && lenB == 2) {
    Lid a0 = A[gx0], a1 = A[gx0 + 1];
    Lid b0 = B[gy0], b1 = B[gy0 + 1];
    if (a0 == b1) {
      cnt = emit_change(changes, cnt, gx0, gy0, 0, 1);
      return emit_change(changes, cnt, gx0 + 1, gy0 + 2, 1, 0);
    }
    if (a1 == b0) {
      cnt = emit_change(changes, cnt, gx0, gy0, 1, 0);
      return emit_change(changes, cnt, gx0 + 2, gy0 + 1, 0, 1);
    }
    if (a1 == b1) {
      return emit_change(changes, cnt, gx0, gy0, 1, 1);
    }
    return emit_change(changes, cnt, gx0, gy0, 2, 2);
  }

  const Lid* sa = A + gx0;
  const Lid* sb = B + gy0;
  int32_t max_edit = lenA + lenB;
  int32_t target_k = lenA - lenB;
  int32_t v_len = 2 * max_edit + 5;
  int32_t offset = max_edit + 2;

  uint32_t off = myers_heap_off;
  uint32_t v_off = off; off = align16(off + (uint32_t)v_len * 4u);
  uint32_t rs_off = off; off = align16(off + (uint32_t)(max_edit + 1) * 4u);
  uint32_t rk_off = off; off = align16(off + (uint32_t)(max_edit + 1) * 4u);
  uint32_t trace_off = off;

  if (__builtin_expect(g_heap_addr + trace_off + 32768u > g_mem_bytes, 0)) {
    if (!ensure_heap(trace_off + 65536u)) return -1;
  }
  uint32_t trace_cap = (g_mem_bytes - (g_heap_addr + trace_off)) >> 2;

  int32_t* V = (int32_t*)(g_heap + v_off);
  int32_t* Vmid = V + offset;
  uint32_t* row_start = (uint32_t*)(g_heap + rs_off);
  int32_t* row_kmin = (int32_t*)(g_heap + rk_off);
  uint32_t* trace = (uint32_t*)(g_heap + trace_off);

  Vmid[0] = 0;
  int32_t k_lo = 0, k_hi = 0;
  uint32_t tpos = 0;
  int32_t d_found = -1, k_found = 0;
  uint32_t u_lenA = (uint32_t)lenA;

  for (int32_t d = 1; d <= max_edit; d++) {
    Vmid[k_lo - 2] = -1;
    Vmid[k_hi + 2] = -1;
    int32_t start_k = k_lo - 1;
    if (start_k < -lenB) start_k += 2;
    int32_t end_k = k_hi + 1;
    if (end_k > lenA) end_k -= 2;

    uint32_t row_cnt = (uint32_t)((end_k - start_k) >> 1) + 1u;
    if (__builtin_expect(tpos + row_cnt > trace_cap, 0)) {
      if (!ensure_heap(trace_off + (tpos + row_cnt + 65536u) * 4u)) return -1;
      trace_cap = (g_mem_bytes - (g_heap_addr + trace_off)) >> 2;
    }
    row_start[d] = tpos;
    row_kmin[d] = start_k;

    int32_t next_lo = end_k + 2;
    int32_t next_hi = start_k - 2;
    int32_t lim_b = lenB + start_k;

    for (int32_t k = start_k; k <= end_k; k += 2, lim_b += 2) {
      int32_t rem_x = Vmid[k - 1];
      int32_t add_x = Vmid[k + 1];
      int32_t x_del = ((uint32_t)rem_x < u_lenA) ? (rem_x + 1) : -1;
      int32_t x_ins = ((uint32_t)add_x <= (uint32_t)lim_b) ? add_x : -1;
      uint32_t is_del = (uint32_t)(x_del >= x_ins);
      int32_t x = is_del ? x_del : x_ins;
      if (__builtin_expect(x < 0, 0)) {
        Vmid[k] = -1;
        trace[tpos++] = 0u;
        continue;
      }
      trace[tpos++] = ((uint32_t)x << 1) | is_del;

      int32_t x_max = lenA < lim_b ? lenA : lim_b;
      while (x < x_max && sa[x] == sb[x - k]) x++;
      Vmid[k] = x;

      if (__builtin_expect(x == lenA && k == target_k, 0)) {
        d_found = d;
        k_found = k;
        goto backtrack;
      }
      if (next_lo > end_k) next_lo = k;
      next_hi = k;
    }
    k_lo = next_lo;
    k_hi = next_hi;
  }
  return -1;

backtrack:
  {
    int32_t* rev_x = V;
    int32_t* rev_y = V + d_found;
    int32_t cur_k = k_found;
    for (int32_t d = d_found; d >= 1; d--) {
      uint32_t idx = row_start[d] + (uint32_t)((cur_k - row_kmin[d]) >> 1);
      uint32_t val = trace[idx];
      uint32_t is_del = val & 1u;
      int32_t x_after = (int32_t)(val >> 1);
      int32_t y_after = x_after - cur_k;
      if (is_del) {
        rev_x[d - 1] = ((x_after - 1) << 1) | 1;
        rev_y[d - 1] = y_after;
        cur_k -= 1;
      } else {
        rev_x[d - 1] = (x_after << 1);
        rev_y[d - 1] = y_after - 1;
        cur_k += 1;
      }
    }
    for (int32_t i = 0; i < d_found; i++) {
      uint32_t vx = (uint32_t)rev_x[i];
      int32_t is_del = (int32_t)(vx & 1u);
      cnt = emit_change(changes, cnt, gx0 + (int32_t)(vx >> 1), gy0 + rev_y[i], is_del, 1 - is_del);
    }
  }
  return cnt;
}

// 2nd-pass exact local Kadane-Phi for large gaps (>= 20x20):
// Cancels moved-block lines whose unique partner lies OUTSIDE [gx0,gx1) x [gy0,gy1),
// shattering big moved-block Myers gaps into tiny O(1) sub-gaps with 100% exact tie-breaking!
static __attribute__((noinline)) int32_t solve_big_gap_kadane(int32_t gx0, int32_t gy0, int32_t gx1, int32_t gy1,
                                                              Change* changes, int32_t cnt, uint32_t heap_off) {
  const Lid* A = g_a_id;
  const Lid* B = g_b_id;
  const IdMeta* meta = g_meta;

  while (gx0 < gx1 && gy0 < gy1 && A[gx0] == B[gy0]) { gx0++; gy0++; }
  int32_t lenA = gx1 - gx0;
  int32_t lenB = gy1 - gy0;
  if (lenA < 6 || lenB < 6) {
    return solve_gap_myers_core(gx0, gy0, gx1, gy1, changes, cnt, heap_off);
  }

  uint32_t max_runs = (uint32_t)(lenA < lenB ? lenA : lenB) + 2u;
  uint32_t off = heap_off;
  uint32_t runs_off   = off; off = align16(off + max_runs * (uint32_t)sizeof(URun));
  uint32_t pareto_off = off; off = align16(off + max_runs * (uint32_t)sizeof(Pareto));
  uint32_t parent_off = off; off = align16(off + max_runs * 4u);
  uint32_t chain_off  = off; off = align16(off + max_runs * 4u);
  uint32_t brun_off   = off; off = align16(off + (max_runs + 2u) * 4u);
  uint32_t erun_off   = off; off = align16(off + (max_runs + 2u) * 4u);
  uint32_t pmin_off   = off; off = align16(off + (max_runs + 2u) * 4u);
  uint32_t smax_off   = off; off = align16(off + (max_runs + 2u) * 4u);
  uint32_t sub_off    = off;
  if (__builtin_expect(g_heap_addr + sub_off + 32768u > g_mem_bytes, 0)) {
    if (!ensure_heap(sub_off + 65536u)) return -1;
  }

  URun*    runs     = (URun*)(g_heap + runs_off);
  Pareto*  front    = (Pareto*)(g_heap + pareto_off);
  int32_t* parent   = (int32_t*)(g_heap + parent_off);
  int32_t* chain    = (int32_t*)(g_heap + chain_off);
  int32_t* B_run    = (int32_t*)(g_heap + brun_off);
  int32_t* E_run    = (int32_t*)(g_heap + erun_off);
  int32_t* pref_min = (int32_t*)(g_heap + pmin_off);
  int32_t* suff_max = (int32_t*)(g_heap + smax_off);

  int32_t num_runs = 0;
  int32_t x = gx0;
  while (x < gx1) {
    const IdMeta* mm = &meta[A[x]];
    if (META_A_UNIQUE(mm) && META_B_UNIQUE(mm)) {
      int32_t y = (int32_t)mm->b_pos - 1;
      if (y >= gy0 && y < gy1) {
        int32_t fx = x, fy = y, lx = x, ly = y, w = 1;
        x++; y++;
        int32_t x_lim = (gx1 - x < gy1 - y) ? gx1 : (x + (gy1 - y));
        while (x < x_lim && A[x] == B[y]) {
          const IdMeta* nm = &meta[A[x]];
          if (META_A_UNIQUE(nm) && (int32_t)nm->b_pos == y + 1) {
            lx = x; ly = y; w++;
          }
          x++; y++;
        }
        runs[num_runs].first_x = fx; runs[num_runs].first_y = fy;
        runs[num_runs].last_x  = lx; runs[num_runs].last_y  = ly;
        runs[num_runs].w = w;
        num_runs++;
        continue;
      }
    }
    x++;
  }
  if (num_runs == 0) {
    return solve_gap_myers_core(gx0, gy0, gx1, gy1, changes, cnt, heap_off);
  }

  int32_t flen = 0;
  for (int32_t r = 0; r < num_runs; r++) {
    int32_t fy = runs[r].first_y, ly = runs[r].last_y, rw = runs[r].w;
    if (flen == 0) {
      front[0].end_y = ly; front[0].total_w = rw; front[0].run_idx = r;
      parent[r] = -1; flen = 1; continue;
    }
    if (__builtin_expect(fy > front[flen - 1].end_y, 1)) {
      front[flen].end_y = ly; front[flen].total_w = front[flen - 1].total_w + rw;
      front[flen].run_idx = r; parent[r] = front[flen - 1].run_idx; flen++; continue;
    }
    int32_t lo = 0, hi = flen;
    while (lo < hi) {
      int32_t mid = (lo + hi) >> 1;
      if (front[mid].end_y < fy) lo = mid + 1; else hi = mid;
    }
    int32_t pred = lo - 1;
    int32_t new_w = (pred >= 0 ? front[pred].total_w : 0) + rw;
    parent[r] = (pred >= 0 ? front[pred].run_idx : -1);
    int32_t keep = lo;
    while (keep < flen && front[keep].total_w <= new_w) keep++;
    int32_t tail_cnt = flen - keep;
    if (keep == lo) { __builtin_memmove(&front[lo + 1], &front[lo], (uint32_t)tail_cnt * sizeof(Pareto)); flen++; }
    else if (keep > lo + 1) { __builtin_memmove(&front[lo + 1], &front[keep], (uint32_t)tail_cnt * sizeof(Pareto)); flen = lo + 1 + tail_cnt; }
    front[lo].end_y = ly; front[lo].total_w = new_w; front[lo].run_idx = r;
  }

  int32_t K = 0;
  for (int32_t cur = front[flen - 1].run_idx; cur != -1; cur = parent[cur]) chain[K++] = cur;
  for (int32_t i = 0, j = K - 1; i < j; i++, j--) { int32_t t = chain[i]; chain[i] = chain[j]; chain[j] = t; }

  E_run[0] = 0; pref_min[0] = 0;
  for (int32_t i = 0; i <= K; i++) {
    int32_t lx0 = (i == 0) ? gx0 : (runs[chain[i - 1]].last_x + 1);
    int32_t ly0 = (i == 0) ? gy0 : (runs[chain[i - 1]].last_y + 1);
    int32_t lx1 = (i == K) ? gx1 : runs[chain[i]].first_x;
    int32_t ly1 = (i == K) ? gy1 : runs[chain[i]].first_y;
    while (lx0 < lx1 && ly0 < ly1 && A[lx0] == B[ly0]) { lx0++; ly0++; }
    while (lx0 < lx1 && ly0 < ly1 && A[lx1 - 1] == B[ly1 - 1]) { lx1--; ly1--; }

    int32_t eff_g = 0;
    for (int32_t ax = lx0; ax < lx1; ax++) {
      const IdMeta* m = &meta[A[ax]];
      if (META_B_UNSEEN(m)) continue;
      if (META_B_UNIQUE(m)) {
        int32_t y = (int32_t)m->b_pos - 1;
        if (y < gy0 || y >= gy1) continue;
      }
      eff_g++;
    }
    for (int32_t by = ly0; by < ly1; by++) {
      Lid id = B[by];
      if (id == 0u) continue;
      const IdMeta* m = &meta[id];
      if (META_A_UNIQUE(m)) {
        int32_t ax = (int32_t)m->a_pos;
        if (ax < gx0 || ax >= gx1) continue;
      }
      eff_g++;
    }

    B_run[i + 1] = E_run[i] + eff_g;
    if (i < K) {
      int32_t e = B_run[i + 1] - 2 * runs[chain[i]].w;
      E_run[i + 1] = e;
      int32_t pm = pref_min[i];
      pref_min[i + 1] = e < pm ? e : pm;
    }
  }
  suff_max[K + 1] = B_run[K + 1];
  for (int32_t i = K; i >= 1; i--) {
    int32_t b = B_run[i], sm = suff_max[i + 1];
    suff_max[i] = b > sm ? b : sm;
  }

  int32_t prev_x = gx0, prev_y = gy0;
  for (int32_t i = 0; i < K; i++) {
    int32_t P = pref_min[i], S = suff_max[i + 2];
    if (P <= S) continue;
    URun* rn = &runs[chain[i]];
    int32_t Bin = B_run[i + 1], w = rn->w;
    int32_t t_min = ((Bin - P) >> 1) + 1; if (t_min < 1) t_min = 1;
    int32_t t_max = (Bin - S + 1) >> 1;   if (t_max > w) t_max = w;
    if (t_min > t_max) continue;

    int32_t cx1, cy1, cx2, cy2;
    if (t_min == 1) { cx1 = rn->first_x; cy1 = rn->first_y; }
    else {
      int32_t cur_x = rn->first_x, cur_y = rn->first_y, seen = 1;
      while (seen < t_min) {
        cur_x++; cur_y++;
        const IdMeta* um = &meta[A[cur_x]];
        if (META_A_UNIQUE(um) && (int32_t)um->b_pos == cur_y + 1) seen++;
      }
      cx1 = cur_x; cy1 = cur_y;
    }
    if (t_max == w) { cx2 = rn->last_x; cy2 = rn->last_y; }
    else {
      int32_t cur_x = rn->last_x, cur_y = rn->last_y, seen = w;
      while (seen > t_max) {
        cur_x--; cur_y--;
        const IdMeta* um = &meta[A[cur_x]];
        if (META_A_UNIQUE(um) && (int32_t)um->b_pos == cur_y + 1) seen--;
      }
      cx2 = cur_x; cy2 = cur_y;
    }

    if (prev_x == cx1) {
      if (prev_y < cy1) cnt = emit_change(changes, cnt, prev_x, prev_y, 0, cy1 - prev_y);
    } else if (prev_y == cy1) {
      cnt = emit_change(changes, cnt, prev_x, prev_y, cx1 - prev_x, 0);
    } else {
      cnt = solve_gap_myers_core(prev_x, prev_y, cx1, cy1, changes, cnt, sub_off);
      if (cnt < 0) return -1;
    }
    prev_x = cx2 + 1;
    prev_y = cy2 + 1;
  }

  if (prev_x == gx1) {
    if (prev_y < gy1) cnt = emit_change(changes, cnt, prev_x, prev_y, 0, gy1 - prev_y);
    return cnt;
  }
  if (prev_y == gy1) {
    return emit_change(changes, cnt, prev_x, prev_y, gx1 - prev_x, 0);
  }
  return solve_gap_myers_core(prev_x, prev_y, gx1, gy1, changes, cnt, (prev_x == gx0 && prev_y == gy0) ? heap_off : sub_off);
}

static inline int32_t solve_gap_myers(int32_t gx0, int32_t gy0, int32_t gx1, int32_t gy1,
                                      Change* changes, int32_t cnt, uint32_t myers_heap_off) {
  if (__builtin_expect((gx1 - gx0) >= 8 && (gy1 - gy0) >= 8, 0)) {
    return solve_big_gap_kadane(gx0, gy0, gx1, gy1, changes, cnt, myers_heap_off);
  }
  return solve_gap_myers_core(gx0, gy0, gx1, gy1, changes, cnt, myers_heap_off);
}

// ---------- Core Diff + Unmatchable-Cancelled Kadane-Phi ----------

static __attribute__((noinline)) int diff_and_emit(uint32_t n, uint32_t m, int old_bare, int new_bare) {
  const Lid* A = g_a_id;
  const Lid* B = g_b_id;
  const IdMeta* meta = g_meta;

  uint32_t prefix = 0;
  uint32_t min_nm = n < m ? n : m;
  while (prefix < min_nm && A[prefix] == B[prefix]) prefix++;
  uint32_t suffix = 0;
  uint32_t rem_a = n - prefix;
  uint32_t rem_b = m - prefix;
  uint32_t min_rem = rem_a < rem_b ? rem_a : rem_b;
  while (suffix < min_rem && A[n - 1u - suffix] == B[m - 1u - suffix]) suffix++;

  uint32_t a_end = n - suffix;
  uint32_t b_end = m - suffix;

  if (prefix == a_end && prefix == b_end) {
    if (g_out_pos + 128u > OUT_CAP) out_flush_now();
    uint8_t* dst = g_out_buf + g_out_pos;
    __builtin_memcpy(dst, "makefun-diff/1 old=", 19); dst += 19;
    dst = put_u32(dst, n);
    __builtin_memcpy(dst, " new=", 5); dst += 5;
    dst = put_u32(dst, m);
    __builtin_memcpy(dst, " hunks=0 deleted=0 inserted=0", 29); dst += 29;
    if (IS_JSON) { *dst++ = '\\'; *dst++ = 'n'; } else *dst++ = '\n';
    g_out_pos = (uint32_t)(dst - g_out_buf);
    return ST_OK;
  }

  // Reuse dead g_ht (128 KiB warm L2 memory!) as arena; only grow if actual num_runs exceeds available arena.
  uint32_t arena_off = (uint32_t)((uint8_t*)g_ht - g_heap);
  uint32_t runs_off = arena_off;
  uint32_t avail_bytes = g_mem_bytes - (g_heap_addr + runs_off);
  int32_t runs_cap = (int32_t)(avail_bytes / (uint32_t)sizeof(URun));
  if (runs_cap < 4096) {
    if (!ensure_heap(runs_off + 4096u * (uint32_t)sizeof(URun))) return ST_ERR;
    runs_cap = (int32_t)((g_mem_bytes - (g_heap_addr + runs_off)) / (uint32_t)sizeof(URun));
  }
  URun* runs = (URun*)(g_heap + runs_off);

  int32_t num_runs = 0;
  uint32_t x = prefix;
  while (x < a_end) {
#ifdef JSON_ONLY
    uint32_t ab = meta_ab32(&meta[A[x]]);
    uint32_t bp1 = (ab >> 16) - 1u;
    if ((ab & 0xFFFFu) != POS_DUP && (uint16_t)bp1 < (POS_DUP - 1u)) {
      uint32_t y = bp1;
      int32_t fx = (int32_t)x, fy = (int32_t)y;
      int32_t lx = fx, ly = fy;
      int32_t w = 1;
      x++; y++;
      uint32_t x_lim = (a_end - x < b_end - y) ? a_end : (x + (b_end - y));
      uint32_t exp_ab = x | ((y + 1u) << 16);
      while (x < x_lim && A[x] == B[y]) {
        if (meta_ab32(&meta[A[x]]) == exp_ab) {
          lx = (int32_t)x;
          ly = (int32_t)y;
          w++;
        }
        x++; y++; exp_ab += 0x00010001u;
      }
#else
    const IdMeta* mm = &meta[A[x]];
    if (META_A_UNIQUE(mm) && META_B_UNIQUE(mm)) {
      uint32_t y = (uint32_t)(mm->b_pos - 1);
      int32_t fx = (int32_t)x, fy = (int32_t)y;
      int32_t lx = fx, ly = fy;
      int32_t w = 1;
      x++; y++;
      uint32_t x_lim = (a_end - x < b_end - y) ? a_end : (x + (b_end - y));
      while (x < x_lim && A[x] == B[y]) {
        const IdMeta* nm = &meta[A[x]];
        if (META_A_UNIQUE(nm) && (uint32_t)nm->b_pos == y + 1u) {
          lx = (int32_t)x;
          ly = (int32_t)y;
          w++;
        }
        x++; y++;
      }
#endif
      if (__builtin_expect(num_runs >= runs_cap, 0)) {
        if (!ensure_heap(runs_off + (uint32_t)(num_runs + 4096) * (uint32_t)sizeof(URun))) return ST_ERR;
        runs_cap = (int32_t)((g_mem_bytes - (g_heap_addr + runs_off)) / (uint32_t)sizeof(URun));
      }
      runs[num_runs].first_x = fx;
      runs[num_runs].first_y = fy;
      runs[num_runs].last_x  = lx;
      runs[num_runs].last_y  = ly;
      runs[num_runs].w       = w;
      num_runs++;
      continue;
    }
    x++;
  }

  uint32_t off = align16(runs_off + (uint32_t)(num_runs + 1) * (uint32_t)sizeof(URun));
  uint32_t pareto_off = off; off = align16(off + (uint32_t)(num_runs + 2) * (uint32_t)sizeof(Pareto));
  uint32_t parent_off = off; off = align16(off + (uint32_t)(num_runs + 2) * 4u);
  uint32_t chain_off  = off; off = align16(off + (uint32_t)(num_runs + 2) * 4u);
  uint32_t brun_off   = off; off = align16(off + (uint32_t)(num_runs + 3) * 4u);
  uint32_t erun_off   = off; off = align16(off + (uint32_t)(num_runs + 3) * 4u);
  uint32_t pmin_off   = off; off = align16(off + (uint32_t)(num_runs + 3) * 4u);
  uint32_t smax_off   = off; off = align16(off + (uint32_t)(num_runs + 3) * 4u);
  uint32_t pre_off    = off;
  if (__builtin_expect(g_heap_addr + pre_off + 65536u > g_mem_bytes, 0)) {
    if (!ensure_heap(pre_off + 131072u)) return ST_ERR;
  }

  runs = (URun*)(g_heap + runs_off);
  Pareto* front     = (Pareto*)(g_heap + pareto_off);
  int32_t* parent   = (int32_t*)(g_heap + parent_off);
  int32_t* chain    = (int32_t*)(g_heap + chain_off);
  int32_t* B_run    = (int32_t*)(g_heap + brun_off);
  int32_t* E_run    = (int32_t*)(g_heap + erun_off);
  int32_t* pref_min = (int32_t*)(g_heap + pmin_off);
  int32_t* suff_max = (int32_t*)(g_heap + smax_off);

  int32_t flen = 0;
  for (int32_t r = 0; r < num_runs; r++) {
    int32_t fy = runs[r].first_y;
    int32_t ly = runs[r].last_y;
    int32_t rw = runs[r].w;

    if (flen == 0) {
      front[0].end_y = ly; front[0].total_w = rw; front[0].run_idx = r;
      parent[r] = -1; flen = 1;
      continue;
    }
    if (__builtin_expect(fy > front[flen - 1].end_y, 1)) {
      front[flen].end_y = ly;
      front[flen].total_w = front[flen - 1].total_w + rw;
      front[flen].run_idx = r;
      parent[r] = front[flen - 1].run_idx;
      flen++;
      continue;
    }

    int32_t lo = 0, hi = flen;
    while (lo < hi) {
      int32_t mid = (lo + hi) >> 1;
      if (front[mid].end_y < fy) lo = mid + 1;
      else hi = mid;
    }
    int32_t pred = lo - 1;
    int32_t new_w = (pred >= 0 ? front[pred].total_w : 0) + rw;
    parent[r] = (pred >= 0 ? front[pred].run_idx : -1);

    int32_t keep = lo;
    while (keep < flen && front[keep].total_w <= new_w) keep++;
    int32_t tail_cnt = flen - keep;
    if (keep == lo) {
      __builtin_memmove(&front[lo + 1], &front[lo], (uint32_t)tail_cnt * sizeof(Pareto));
      flen++;
    } else if (keep > lo + 1) {
      __builtin_memmove(&front[lo + 1], &front[keep], (uint32_t)tail_cnt * sizeof(Pareto));
      flen = lo + 1 + tail_cnt;
    }
    front[lo].end_y = ly;
    front[lo].total_w = new_w;
    front[lo].run_idx = r;
  }

  int32_t K = 0;
  if (flen > 0) {
    for (int32_t cur = front[flen - 1].run_idx; cur != -1; cur = parent[cur]) chain[K++] = cur;
    for (int32_t i = 0, j = K - 1; i < j; i++, j--) {
      int32_t tmp = chain[i]; chain[i] = chain[j]; chain[j] = tmp;
    }
  }

  uint32_t changes_cap = (a_end - prefix < b_end - prefix ? (a_end - prefix) : (b_end - prefix)) + 2u;
  if (K > 0) {
    uint32_t sum_g = 0;
    E_run[0] = 0;
    pref_min[0] = 0;
    for (int32_t i = 0; i <= K; i++) {
      int32_t gx0 = (i == 0) ? (int32_t)prefix : (runs[chain[i - 1]].last_x + 1);
      int32_t gy0 = (i == 0) ? (int32_t)prefix : (runs[chain[i - 1]].last_y + 1);
      int32_t gx1 = (i == K) ? (int32_t)a_end  : runs[chain[i]].first_x;
      int32_t gy1 = (i == K) ? (int32_t)b_end  : runs[chain[i]].first_y;
      while (gx0 < gx1 && gy0 < gy1 && A[gx0] == B[gy0]) { gx0++; gy0++; }
      while (gx0 < gx1 && gy0 < gy1 && A[gx1 - 1] == B[gy1 - 1]) { gx1--; gy1--; }
      sum_g += (uint32_t)((gx1 - gx0) + (gy1 - gy0));

      int32_t eff_g = 0;
      for (int32_t ax = gx0; ax < gx1; ax++) {
        eff_g += (meta[A[ax]].b_pos != 0);
      }
      for (int32_t by = gy0; by < gy1; by++) {
        eff_g += (B[by] != 0u);
      }

      B_run[i + 1] = E_run[i] + eff_g;
      if (i < K) {
        int32_t e = B_run[i + 1] - 2 * runs[chain[i]].w;
        E_run[i + 1] = e;
        int32_t pm = pref_min[i];
        pref_min[i + 1] = e < pm ? e : pm;
      }
    }
    suff_max[K + 1] = B_run[K + 1];
    for (int32_t i = K; i >= 1; i--) {
      int32_t b = B_run[i];
      int32_t sm = suff_max[i + 1];
      suff_max[i] = b > sm ? b : sm;
    }
    if (sum_g + 2u < changes_cap) changes_cap = sum_g + 2u;
  }

  uint32_t changes_off = pre_off;
  uint32_t myers_off   = align16(changes_off + changes_cap * (uint32_t)sizeof(Change));
  if (__builtin_expect(g_heap_addr + myers_off + 65536u > g_mem_bytes, 0)) {
    if (!ensure_heap(myers_off + 131072u)) return ST_ERR;
  }
  Change* changes = (Change*)(g_heap + changes_off);
  int32_t num_changes = 0;

  if (K == 0) {
    num_changes = solve_gap_myers((int32_t)prefix, (int32_t)prefix, (int32_t)a_end, (int32_t)b_end, changes, num_changes, myers_off);
    if (num_changes < 0) return ST_ERR;
  } else {
    int32_t prev_x = (int32_t)prefix;
    int32_t prev_y = (int32_t)prefix;

    for (int32_t i = 0; i < K; i++) {
      int32_t P = pref_min[i];
      int32_t S = suff_max[i + 2];
      if (P <= S) continue;
      URun* rn = &runs[chain[i]];
      int32_t Bin = B_run[i + 1];
      int32_t w = rn->w;
      int32_t t_min = ((Bin - P) >> 1) + 1;
      if (t_min < 1) t_min = 1;
      int32_t t_max = (Bin - S + 1) >> 1;
      if (t_max > w) t_max = w;
      if (t_min > t_max) continue;

      int32_t cx1, cy1, cx2, cy2;
      if (t_min == 1) {
        cx1 = rn->first_x; cy1 = rn->first_y;
      } else {
        int32_t cur_x = rn->first_x, cur_y = rn->first_y, seen = 1;
#ifdef JSON_ONLY
        uint32_t exp_ab = (uint32_t)cur_x | ((uint32_t)(cur_y + 1) << 16);
        while (seen < t_min) {
          cur_x++; cur_y++; exp_ab += 0x00010001u;
          if (meta_ab32(&meta[A[cur_x]]) == exp_ab) seen++;
        }
#else
        while (seen < t_min) {
          cur_x++; cur_y++;
          const IdMeta* um = &meta[A[cur_x]];
          if (META_A_UNIQUE(um) && (uint32_t)um->b_pos == (uint32_t)(cur_y + 1)) seen++;
        }
#endif
        cx1 = cur_x; cy1 = cur_y;
      }
      if (t_max == w) {
        cx2 = rn->last_x; cy2 = rn->last_y;
      } else {
        int32_t cur_x = rn->last_x, cur_y = rn->last_y, seen = w;
#ifdef JSON_ONLY
        uint32_t exp_ab = (uint32_t)cur_x | ((uint32_t)(cur_y + 1) << 16);
        while (seen > t_max) {
          cur_x--; cur_y--; exp_ab -= 0x00010001u;
          if (meta_ab32(&meta[A[cur_x]]) == exp_ab) seen--;
        }
#else
        while (seen > t_max) {
          cur_x--; cur_y--;
          const IdMeta* um = &meta[A[cur_x]];
          if (META_A_UNIQUE(um) && (uint32_t)um->b_pos == (uint32_t)(cur_y + 1)) seen--;
        }
#endif
        cx2 = cur_x; cy2 = cur_y;
      }

      if (prev_x == cx1) {
        if (prev_y < cy1) num_changes = emit_change(changes, num_changes, prev_x, prev_y, 0, cy1 - prev_y);
      } else if (prev_y == cy1) {
        num_changes = emit_change(changes, num_changes, prev_x, prev_y, cx1 - prev_x, 0);
      } else {
        num_changes = solve_gap_myers(prev_x, prev_y, cx1, cy1, changes, num_changes, myers_off);
        if (num_changes < 0) return ST_ERR;
      }
      prev_x = cx2 + 1;
      prev_y = cy2 + 1;
    }

    if (prev_x == (int32_t)a_end) {
      if (prev_y < (int32_t)b_end) num_changes = emit_change(changes, num_changes, prev_x, prev_y, 0, (int32_t)b_end - prev_y);
    } else if (prev_y == (int32_t)b_end) {
      num_changes = emit_change(changes, num_changes, prev_x, prev_y, (int32_t)a_end - prev_x, 0);
    } else {
      num_changes = solve_gap_myers(prev_x, prev_y, (int32_t)a_end, (int32_t)b_end, changes, num_changes, myers_off);
      if (num_changes < 0) return ST_ERR;
    }
  }

  emit_hunks(changes, num_changes, n, m, old_bare, new_bare);
  return ST_OK;
}

#ifdef JSON_ONLY
// ---------- JSON Streaming Mode (d.wasm) ----------

static __attribute__((noinline)) int scan_a_json(uint32_t pos, uint32_t buf_end, uint32_t* out_end, uint32_t* out_n, int* out_bare) {
  if (__builtin_expect(buf_end >= (1u << 22), 0)) return ST_FALLBACK_JSON;
  uint32_t n = 0;
  uint32_t distinct = 0;
  uint32_t line_start = pos;
  const uint8_t* buf = g_in_buf;
  const v128_t v_quote = wasm_i8x16_splat('"');
  const v128_t v_bs    = wasm_i8x16_splat('\\');
  uint32_t* a_off = g_a_off;
  Lid*      a_id  = g_a_id;
  uint16_t* ht    = g_ht;
  IdMeta*   meta  = g_meta;
  uint32_t line_cap = g_line_cap;

  for (;;) {
    // 64B SIMD128 bitmask-draining loop: pos + 67 <= buf_end guarantees cur + 3 < buf_end!
    while (pos + 67u <= buf_end) {
      v128_t v0 = wasm_v128_load(buf + pos);
      v128_t v1 = wasm_v128_load(buf + pos + 16);
      v128_t v2 = wasm_v128_load(buf + pos + 32);
      v128_t v3 = wasm_v128_load(buf + pos + 48);
      v128_t e0 = wasm_v128_or(wasm_i8x16_eq(v0, v_quote), wasm_i8x16_eq(v0, v_bs));
      v128_t e1 = wasm_v128_or(wasm_i8x16_eq(v1, v_quote), wasm_i8x16_eq(v1, v_bs));
      v128_t e2 = wasm_v128_or(wasm_i8x16_eq(v2, v_quote), wasm_i8x16_eq(v2, v_bs));
      v128_t e3 = wasm_v128_or(wasm_i8x16_eq(v3, v_quote), wasm_i8x16_eq(v3, v_bs));
      if (!wasm_v128_any_true(wasm_v128_or(wasm_v128_or(e0, e1), wasm_v128_or(e2, e3)))) { pos += 64u; continue; }
      uint64_t mask = (uint64_t)(uint32_t)wasm_i8x16_bitmask(e0)
                    | ((uint64_t)(uint32_t)wasm_i8x16_bitmask(e1) << 16)
                    | ((uint64_t)(uint32_t)wasm_i8x16_bitmask(e2) << 32)
                    | ((uint64_t)(uint32_t)wasm_i8x16_bitmask(e3) << 48);

      uint32_t chunk_base = pos;
      uint32_t skip_until = 0u;
      while (mask != 0ULL) {
        uint32_t bit = (uint32_t)__builtin_ctzll(mask);
        mask &= mask - 1ULL;
        if (bit < skip_until) continue;
        uint32_t cur = chunk_base + bit;
        if (__builtin_expect(buf[cur] == '\\', 1)) {
          uint8_t esc = buf[cur + 1u];
          uint32_t lend;
          if (esc == 'n') {
            lend = cur + 2u;
            skip_until = bit + 2u;
          } else if (esc == 'r') {
            uint32_t w;
            __builtin_memcpy(&w, buf + cur, 4);
            if (__builtin_expect(w == 0x6E5C725Cu, 1)) {
              lend = cur + 4u;
              skip_until = bit + 4u;
              if (bit < 62u) mask &= ~(1ULL << (bit + 2u));
            } else {
              skip_until = bit + 2u;
              continue;
            }
          } else if (esc == 't' || esc == 'b' || esc == 'f' || esc == '"' || esc == '\\') {
            skip_until = bit + 2u;
            continue;
          } else {
            return ST_FALLBACK_JSON;
          }
          uint32_t llen = lend - line_start;
          if (__builtin_expect(n >= line_cap || llen >= 1023u, 0)) {
            return ST_FALLBACK_JSON;
          }
          a_off[n] = line_start;
          const uint8_t* ptr = buf + line_start;
          uint32_t slot = hash_o1(ptr, llen) & JSON_HT_MASK;
          for (;;) {
            uint32_t id = ht[slot];
            if (id == 0u) {
              id = ++distinct;
              ht[slot] = (uint16_t)id;
              uint64_t packed = (uint64_t)((line_start << 10) | llen) | ((uint64_t)(uint16_t)n << 32);
              __builtin_memcpy(&meta[id], &packed, 8);
              a_id[n] = (Lid)id;
              break;
            }
            IdMeta* m = &meta[id];
            uint32_t ol = m->off_len;
            if ((ol & 1023u) == llen && bytes_eq(buf + (ol >> 10), ptr, llen)) {
              m->a_pos = POS_DUP;
              a_id[n] = (Lid)id;
              break;
            }
            slot = (slot + 1u) & JSON_HT_MASK;
          }
          n++;
          line_start = lend;
        } else {
          pos = cur;
          goto finish_a;
        }
      }
      pos = chunk_base + (skip_until > 64u ? skip_until : 64u);
    }

    while (pos < buf_end) {
      uint8_t c = buf[pos];
      if (c == '\\') {
        if (pos + 1u >= buf_end) return ST_NEED_MORE;
        uint8_t esc = buf[pos + 1u];
        if (esc == 'n') {
          pos += 2u;
          uint32_t llen = pos - line_start;
          if (__builtin_expect(n >= line_cap || llen >= 1023u, 0)) {
            return ST_FALLBACK_JSON;
          }
          a_off[n] = line_start;
          g_distinct = distinct;
          a_id[n] = (Lid)ht_intern_a_cold(n, line_start, llen);
          distinct = g_distinct;
          n++;
          line_start = pos;
        } else if (esc == 'r' || esc == 't' || esc == 'b' || esc == 'f' || esc == '"' || esc == '\\') {
          pos += 2u;
        } else {
          return ST_FALLBACK_JSON;
        }
      } else if (c == '"') {
        goto finish_a;
      } else {
        pos++;
      }
    }
    return ST_NEED_MORE;
  }

finish_a:
  if (pos > line_start) {
    uint32_t llen = pos - line_start;
    if (__builtin_expect(n >= line_cap || llen >= 1023u, 0)) {
      return ST_FALLBACK_JSON;
    }
    a_off[n] = line_start;
    g_distinct = distinct;
    a_id[n] = (Lid)ht_intern_a_cold(n, line_start, llen);
    n++;
    *out_bare = 1;
  } else {
    *out_bare = 0;
  }
  a_off[n] = pos;
  *out_end = pos;
  *out_n = n;
  return ST_OK;
}

static inline uint64_t load_u64(const uint8_t* p) {
  uint64_t v;
  __builtin_memcpy(&v, p, 8);
  return v;
}

static __attribute__((noinline)) int scan_b_json_synced(uint32_t pos, uint32_t buf_end, uint32_t a_str_end, uint32_t n, int old_bare,
                                                        uint32_t* out_end, uint32_t* out_m, int* out_bare) {
  uint32_t m = 0;
  uint32_t a_cur = 0;
  const uint8_t* buf = g_in_buf;
  const v128_t v_quote = wasm_i8x16_splat('"');
  const v128_t v_bs    = wasm_i8x16_splat('\\');
  uint32_t n_full = old_bare ? (n - 1u) : n;
  uint32_t line_cap = g_line_cap;
  const uint32_t* a_off_arr = g_a_off;
  const Lid*      a_id_arr  = g_a_id;
  uint32_t*       b_off_arr = g_b_off;
  Lid*            b_id_arr  = g_b_id;
  IdMeta*         meta      = g_meta;

  for (;;) {
    if (pos >= buf_end) return ST_NEED_MORE;
    if (buf[pos] == '"') {
      b_off_arr[m] = pos;
      *out_end = pos; *out_m = m; *out_bare = 0;
      return ST_OK;
    }

    if (a_cur < n && pos + 8u <= buf_end) {
      uint64_t b8 = load_u64(buf + pos);
      uint32_t a_off = a_off_arr[a_cur];
      if (b8 != load_u64(buf + a_off)) {
        if (a_cur + 1u < n && b8 == load_u64(buf + a_off_arr[a_cur + 1u])) {
          a_cur++; a_off = a_off_arr[a_cur];
        } else if (a_cur + 2u < n && b8 == load_u64(buf + a_off_arr[a_cur + 2u])) {
          a_cur += 2u; a_off = a_off_arr[a_cur];
        }
      }
      if (b8 == load_u64(buf + a_off)) {
        uint32_t a_rem = a_str_end - a_off;
        uint32_t b_rem = buf_end - pos;
        uint32_t lim = a_rem < b_rem ? a_rem : b_rem;
        uint32_t mlen = simd_match_len(buf + a_off, buf + pos, lim);
        uint32_t a_match_end = a_off + mlen;
        uint32_t delta = pos - a_off;

        uint32_t m_rem = line_cap - m;
        uint32_t a_lim = a_cur + m_rem;
        if (a_lim > n_full) a_lim = n_full;
        uint32_t cur_a = a_off;
        while (a_cur < a_lim) {
          uint32_t nxt_a = a_off_arr[a_cur + 1u];
          if (nxt_a > a_match_end) break;
          Lid id = a_id_arr[a_cur];
          b_off_arr[m] = delta + cur_a;
          b_id_arr[m] = id;
          META_B_RECORD(&meta[id], m + 1u);
          m++;
          a_cur++;
          cur_a = nxt_a;
        }
        if (__builtin_expect(m >= line_cap && a_cur < n_full && a_off_arr[a_cur + 1u] <= a_match_end, 0)) {
          return ST_FALLBACK_JSON;
        }
        pos = delta + cur_a;

        if (old_bare && a_cur == n - 1u && a_off_arr[n] <= a_match_end) {
          uint32_t llen = a_off_arr[n] - cur_a;
          if (pos + llen >= buf_end) return ST_NEED_MORE;
          if (buf[pos + llen] == '"') {
            if (__builtin_expect(m >= line_cap, 0)) return ST_FALLBACK_JSON;
            Lid id = a_id_arr[a_cur];
            b_off_arr[m] = pos;
            b_off_arr[m + 1u] = pos + llen;
            b_id_arr[m] = id;
            META_B_RECORD(&meta[id], m + 1u);
            m++;
            *out_end = pos + llen; *out_m = m; *out_bare = 1;
            return ST_OK;
          }
        }
        if (pos >= buf_end) return ST_NEED_MORE;
        if (buf[pos] == '"') {
          b_off_arr[m] = pos;
          *out_end = pos; *out_m = m; *out_bare = 0;
          return ST_OK;
        }
      }
    }

    uint32_t line_start = pos;
    for (;;) {
      while (pos + 32u <= buf_end) {
        v128_t v0 = wasm_v128_load(buf + pos);
        v128_t v1 = wasm_v128_load(buf + pos + 16);
        uint32_t b0 = (uint32_t)wasm_i8x16_bitmask(wasm_v128_or(wasm_i8x16_eq(v0, v_quote), wasm_i8x16_eq(v0, v_bs)));
        if (b0) { pos += (uint32_t)__builtin_ctz(b0); goto b_sp; }
        uint32_t b1 = (uint32_t)wasm_i8x16_bitmask(wasm_v128_or(wasm_i8x16_eq(v1, v_quote), wasm_i8x16_eq(v1, v_bs)));
        if (b1) { pos += 16u + (uint32_t)__builtin_ctz(b1); goto b_sp; }
        pos += 32u;
      }
      while (pos < buf_end) {
        uint8_t c = buf[pos];
        if (c == '"' || c == '\\') goto b_sp;
        pos++;
      }
      return ST_NEED_MORE;

    b_sp:
      if (buf[pos] == '\\') {
        if (pos + 1u >= buf_end) return ST_NEED_MORE;
        uint8_t esc = buf[pos + 1u];
        if (esc == 'n') {
          pos += 2u;
        emit_b_line:
          if (__builtin_expect(m >= line_cap, 0)) return ST_FALLBACK_JSON;
          b_off_arr[m] = line_start;
          uint32_t id = ht_lookup_b(line_start, pos - line_start);
          b_id_arr[m] = (Lid)id;
          if (id != 0u) {
            IdMeta* mm = &meta[id];
            META_B_RECORD(mm, m + 1u);
            if (META_A_UNIQUE(mm)) {
              a_cur = (uint32_t)mm->a_pos + 1u;
            } else if (a_cur < n) {
              if (a_id_arr[a_cur] == id) a_cur++;
              else if (a_cur + 1u < n && a_id_arr[a_cur + 1u] == id) a_cur += 2u;
              else if (a_cur + 2u < n && a_id_arr[a_cur + 2u] == id) a_cur += 3u;
            }
          }
          m++;
          break;
        }
        if (esc == 'r') {
          if (pos + 3u < buf_end) {
            uint32_t w;
            __builtin_memcpy(&w, buf + pos, 4);
            if (w == 0x6E5C725Cu) {
              pos += 4u;
              goto emit_b_line;
            }
          }
          pos += 2u;
          continue;
        }
        if (esc == 't' || esc == 'b' || esc == 'f' || esc == '"' || esc == '\\') {
          pos += 2u;
          continue;
        }
        return ST_FALLBACK_JSON;
      } else {
        if (__builtin_expect(m >= line_cap, 0)) return ST_FALLBACK_JSON;
        b_off_arr[m] = line_start;
        b_off_arr[m + 1u] = pos;
        uint32_t id = ht_lookup_b(line_start, pos - line_start);
        b_id_arr[m] = (Lid)id;
        if (id != 0u) META_B_RECORD(&meta[id], m + 1u);
        m++;
        *out_end = pos; *out_m = m; *out_bare = 1;
        return ST_OK;
      }
    }
  }
}

static __attribute__((noinline, minsize)) uint32_t skip_ws(uint32_t p, uint32_t end) {
  const uint8_t* buf = g_in_buf;
  while (p < end) {
    uint8_t c = buf[p];
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') p++;
    else break;
  }
  return p;
}

static __attribute__((noinline, minsize)) uint32_t skip_json_string(uint32_t p, uint32_t end) {
  const uint8_t* buf = g_in_buf;
  if (p >= end || buf[p] != '"') return 0xFFFFFFFFu;
  p++;
  const v128_t v_quote = wasm_i8x16_splat('"');
  const v128_t v_bs    = wasm_i8x16_splat('\\');
  for (;;) {
    while (p + 16u <= end) {
      v128_t v = wasm_v128_load(buf + p);
      uint32_t bits = (uint32_t)wasm_i8x16_bitmask(wasm_v128_or(wasm_i8x16_eq(v, v_quote), wasm_i8x16_eq(v, v_bs)));
      if (bits) { p += (uint32_t)__builtin_ctz(bits); goto sp; }
      p += 16u;
    }
    while (p < end) {
      uint8_t c = buf[p];
      if (c == '"' || c == '\\') goto sp;
      p++;
    }
    return 0xFFFFFFFFu;
  sp:
    if (buf[p] == '\\') {
      if (p + 1u >= end) return 0xFFFFFFFFu;
      p += 2u;
    } else {
      return p + 1u;
    }
  }
}

static __attribute__((noinline, cold, minsize)) uint32_t skip_json_value(uint32_t p, uint32_t end) {
  const uint8_t* buf = g_in_buf;
  p = skip_ws(p, end);
  if (p >= end) return 0xFFFFFFFFu;
  uint8_t c = buf[p];
  if (c == '"') return skip_json_string(p, end);
  if (c == '{' || c == '[') {
    int32_t depth = 1;
    p++;
    while (p < end && depth > 0) {
      uint8_t ch = buf[p];
      if (ch == '"') {
        p = skip_json_string(p, end);
        if (p == 0xFFFFFFFFu) return 0xFFFFFFFFu;
      } else if (ch == '{' || ch == '[') { depth++; p++; }
      else if (ch == '}' || ch == ']') { depth--; p++; }
      else p++;
    }
    return depth == 0 ? p : 0xFFFFFFFFu;
  }
  while (p < end) {
    uint8_t ch = buf[p];
    if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') break;
    p++;
  }
  return p < end ? p : 0xFFFFFFFFu;
}

__attribute__((export_name("process_next_case"), minsize))
int32_t process_next_case(uint32_t pos_abs, uint32_t end_abs) {
  uint32_t in_addr = (uint32_t)(uintptr_t)g_in_buf;
  uint32_t pos = pos_abs - in_addr;
  uint32_t buf_end = end_abs - in_addr;
  const uint8_t* buf = g_in_buf;
  g_case_idx = g_ctrl[6];

  uint32_t p = skip_ws(pos, buf_end);
  if (p >= buf_end) return ST_NEED_MORE;

  if (g_case_idx == 0) {
    if (buf[p] != '[') return ST_ERR;
    p = skip_ws(p + 1u, buf_end);
    if (p >= buf_end) return ST_NEED_MORE;
    if (buf[p] == ']') {
      if (g_out_pos + 4u > OUT_CAP) out_flush_now();
      g_out_buf[g_out_pos++] = '[';
      g_out_buf[g_out_pos++] = ']';
      g_ctrl[2] = g_out_pos;
      g_ctrl[3] = in_addr + p + 1u;
      return ST_DONE;
    }
  } else {
    if (buf[p] == ']') {
      if (g_out_pos + 2u > OUT_CAP) out_flush_now();
      g_out_buf[g_out_pos++] = ']';
      g_ctrl[2] = g_out_pos;
      g_ctrl[3] = in_addr + p + 1u;
      return ST_DONE;
    }
    if (buf[p] != ',') return ST_ERR;
    p = skip_ws(p + 1u, buf_end);
    if (p >= buf_end) return ST_NEED_MORE;
  }

  uint32_t case_obj_start = p;
  if (buf[p] != '{') return ST_ERR;
  p++;

  uint32_t input_obj_start = 0;
  for (;;) {
    p = skip_ws(p, buf_end);
    if (p >= buf_end) return ST_NEED_MORE;
    if (buf[p] == '}') return ST_ERR;
    if (buf[p] != '"') return ST_ERR;
    uint32_t k_start = p + 1u;
    uint32_t k_after = skip_json_string(p, buf_end);
    if (k_after == 0xFFFFFFFFu) return ST_NEED_MORE;
    uint32_t k_len = (k_after - 1u) - k_start;
    p = skip_ws(k_after, buf_end);
    if (p >= buf_end) return ST_NEED_MORE;
    if (buf[p] != ':') return ST_ERR;
    p = skip_ws(p + 1u, buf_end);
    if (p >= buf_end) return ST_NEED_MORE;

    if (k_len == 5u && buf[k_start] == 'i' && buf[k_start + 1] == 'n' &&
        buf[k_start + 2] == 'p' && buf[k_start + 3] == 'u' && buf[k_start + 4] == 't') {
      input_obj_start = p;
      break;
    }
    p = skip_json_value(p, buf_end);
    if (p == 0xFFFFFFFFu) return ST_NEED_MORE;
    p = skip_ws(p, buf_end);
    if (p >= buf_end) return ST_NEED_MORE;
    if (buf[p] == ',') p++;
  }

  if (buf[input_obj_start] != '{') return ST_ERR;
  p = skip_ws(input_obj_start + 1u, buf_end);
  if (p >= buf_end) return ST_NEED_MORE;

  uint32_t old_str_start = 0, old_str_end = 0;
  uint32_t new_str_start = 0, new_str_end = 0;
  uint32_t n = 0, m = 0;
  int old_bare = 0, new_bare = 0;
  int scanned_old = 0, scanned_new = 0;

  __builtin_memset(g_ht, 0, JSON_HT_CAP * 2u);

  for (;;) {
    if (p >= buf_end) return ST_NEED_MORE;
    if (buf[p] == '}') { p++; break; }
    if (buf[p] != '"') return ST_ERR;
    uint32_t k_start = p + 1u;
    uint32_t k_after = skip_json_string(p, buf_end);
    if (k_after == 0xFFFFFFFFu) return ST_NEED_MORE;
    uint32_t k_len = (k_after - 1u) - k_start;
    p = skip_ws(k_after, buf_end);
    if (p >= buf_end) return ST_NEED_MORE;
    if (buf[p] != ':') return ST_ERR;
    p = skip_ws(p + 1u, buf_end);
    if (p >= buf_end) return ST_NEED_MORE;

    if (k_len == 3u && buf[k_start] == 'o' && buf[k_start + 1] == 'l' && buf[k_start + 2] == 'd') {
      if (buf[p] != '"') return ST_ERR;
      old_str_start = p + 1u;
      int rc = scan_a_json(old_str_start, buf_end, &old_str_end, &n, &old_bare);
      if (rc == ST_NEED_MORE) return ST_NEED_MORE;
      if (rc == ST_FALLBACK_JSON) goto do_fallback;
      if (rc != ST_OK) return rc;
      scanned_old = 1;
      p = old_str_end + 1u;
    } else if (k_len == 3u && buf[k_start] == 'n' && buf[k_start + 1] == 'e' && buf[k_start + 2] == 'w') {
      if (buf[p] != '"') return ST_ERR;
      new_str_start = p + 1u;
      if (scanned_old) {
        int rc = scan_b_json_synced(new_str_start, buf_end, old_str_end, n, old_bare, &new_str_end, &m, &new_bare);
        if (rc == ST_NEED_MORE) return ST_NEED_MORE;
        if (rc == ST_FALLBACK_JSON) goto do_fallback;
        if (rc != ST_OK) return rc;
        scanned_new = 1;
        p = new_str_end + 1u;
      } else {
        uint32_t after = skip_json_string(p, buf_end);
        if (after == 0xFFFFFFFFu) return ST_NEED_MORE;
        new_str_end = after - 1u;
        p = after;
      }
    } else {
      p = skip_json_value(p, buf_end);
      if (p == 0xFFFFFFFFu) return ST_NEED_MORE;
    }

    p = skip_ws(p, buf_end);
    if (p >= buf_end) return ST_NEED_MORE;
    if (buf[p] == ',') { p = skip_ws(p + 1u, buf_end); }
  }

  for (;;) {
    p = skip_ws(p, buf_end);
    if (p >= buf_end) return ST_NEED_MORE;
    if (buf[p] == '}') { p++; break; }
    if (buf[p] == ',') {
      p = skip_ws(p + 1u, buf_end);
      if (p >= buf_end) return ST_NEED_MORE;
      p = skip_json_string(p, buf_end);
      if (p == 0xFFFFFFFFu) return ST_NEED_MORE;
      p = skip_ws(p, buf_end);
      if (p >= buf_end || buf[p] != ':') return ST_NEED_MORE;
      p = skip_json_value(p + 1u, buf_end);
      if (p == 0xFFFFFFFFu) return ST_NEED_MORE;
    } else {
      return ST_ERR;
    }
  }

  if (!scanned_old) return ST_ERR;
  if (!scanned_new) {
    if (new_str_start == 0) return ST_ERR;
    int rc = scan_b_json_synced(new_str_start, buf_end, old_str_end, n, old_bare, &new_str_end, &m, &new_bare);
    if (rc == ST_NEED_MORE) return ST_NEED_MORE;
    if (rc == ST_FALLBACK_JSON) goto do_fallback;
    if (rc != ST_OK) return rc;
  }

  if (g_out_pos + 4u > OUT_CAP) out_flush_now();
  g_out_buf[g_out_pos++] = (g_case_idx == 0 ? '[' : ',');
  g_out_buf[g_out_pos++] = '"';

  int rc = diff_and_emit(n, m, old_bare, new_bare);
  if (rc != ST_OK) return rc;

  if (g_out_pos + 2u > OUT_CAP) out_flush_now();
  g_out_buf[g_out_pos++] = '"';
  if (g_out_pos >= OUT_FLUSH) out_flush_now();

  g_case_idx++;
  g_ctrl[2] = g_out_pos;
  g_ctrl[3] = in_addr + p;
  g_ctrl[6] = g_case_idx;
  return ST_OK;

do_fallback:
  {
    uint32_t obj_end = skip_json_value(case_obj_start, buf_end);
    if (obj_end == 0xFFFFFFFFu) return ST_NEED_MORE;
    out_flush_now();
    g_ctrl[2] = 0;
    g_ctrl[3] = in_addr + obj_end;
    g_ctrl[4] = in_addr + case_obj_start;
    g_ctrl[5] = in_addr + obj_end;
    return ST_FALLBACK_JSON;
  }
}
#else
// ---------- Raw-Text Mode (s.wasm for solve.js & rare fallback) ----------

static int scan_a_raw(uint32_t start, uint32_t end, uint32_t* out_n, int* out_bare, uint32_t* p_distinct) {
  uint32_t n = 0;
  uint32_t pos = start;
  uint32_t line_start = start;
  const uint8_t* buf = g_in_buf;
  const v128_t v_nl = wasm_i8x16_splat('\n');
  uint32_t ht_limit = (g_ht_cap * 3u) >> 2;

  while (pos < end) {
    while (pos + 16u <= end) {
      v128_t v = wasm_v128_load(buf + pos);
      uint32_t bits = (uint32_t)wasm_i8x16_bitmask(wasm_i8x16_eq(v, v_nl));
      if (bits) { pos += (uint32_t)__builtin_ctz(bits); goto raw_a_nl; }
      pos += 16u;
    }
    while (pos < end && buf[pos] != '\n') pos++;
    if (pos == end) break;
  raw_a_nl:
    pos++;
    if (__builtin_expect(n >= g_line_cap, 0)) {
      if (!ensure_line_cap(n + 1u)) return ST_ERR;
      ht_limit = (g_ht_cap * 3u) >> 2;
    }
    if (__builtin_expect(*p_distinct >= ht_limit, 0)) {
      if (!rehash_ht(*p_distinct)) return ST_ERR;
      ht_limit = (g_ht_cap * 3u) >> 2;
    }
    g_a_off[n] = line_start;
    g_a_id[n] = ht_intern_a(n, line_start, pos - line_start, p_distinct);
    n++;
    line_start = pos;
  }
  if (end > line_start) {
    if (__builtin_expect(n >= g_line_cap, 0)) {
      if (!ensure_line_cap(n + 1u)) return ST_ERR;
      ht_limit = (g_ht_cap * 3u) >> 2;
    }
    if (__builtin_expect(*p_distinct >= ht_limit, 0)) {
      if (!rehash_ht(*p_distinct)) return ST_ERR;
    }
    g_a_off[n] = line_start;
    g_a_id[n] = ht_intern_a(n, line_start, end - line_start, p_distinct);
    n++;
    *out_bare = 1;
  } else {
    *out_bare = 0;
  }
  g_a_off[n] = end;
  *out_n = n;
  return ST_OK;
}

static int scan_b_raw_synced(uint32_t start, uint32_t end, uint32_t a_str_end, uint32_t n, int old_bare,
                             uint32_t* out_m, int* out_bare) {
  uint32_t m = 0;
  uint32_t pos = start;
  uint32_t a_cur = 0;
  const uint8_t* buf = g_in_buf;
  const v128_t v_nl = wasm_i8x16_splat('\n');
  uint32_t n_full = old_bare ? (n - 1u) : n;

  while (pos < end) {
    if (a_cur < n) {
      uint32_t a_off = g_a_off[a_cur];
      if (buf[pos] != buf[a_off]) {
        if (a_cur + 1u < n && buf[pos] == buf[g_a_off[a_cur + 1u]]) { a_cur++; a_off = g_a_off[a_cur]; }
        else if (a_cur + 2u < n && buf[pos] == buf[g_a_off[a_cur + 2u]]) { a_cur += 2u; a_off = g_a_off[a_cur]; }
      }
      if (buf[pos] == buf[a_off]) {
        uint32_t a_rem = a_str_end - a_off;
        uint32_t b_rem = end - pos;
        uint32_t lim = a_rem < b_rem ? a_rem : b_rem;
        uint32_t mlen = simd_match_len(buf + a_off, buf + pos, lim);
        uint32_t a_match_end = a_off + mlen;
        uint32_t delta = pos - a_off;
        while (a_cur < n_full && g_a_off[a_cur + 1u] <= a_match_end) {
          if (__builtin_expect(m >= g_line_cap, 0)) {
            if (!ensure_line_cap(m + 1u)) return ST_ERR;
          }
          uint32_t id = g_a_id[a_cur];
          g_b_off[m] = delta + g_a_off[a_cur];
          g_b_id[m] = id;
          META_B_RECORD(&g_meta[id], m + 1u);
          m++;
          a_cur++;
        }
        pos = delta + g_a_off[a_cur];
        if (old_bare && a_cur == n - 1u && g_a_off[n] <= a_match_end) {
          uint32_t llen = g_a_off[n] - g_a_off[a_cur];
          if (pos + llen == end) {
            if (__builtin_expect(m >= g_line_cap, 0)) {
              if (!ensure_line_cap(m + 1u)) return ST_ERR;
            }
            uint32_t id = g_a_id[a_cur];
            g_b_off[m] = pos;
            g_b_off[m + 1u] = end;
            g_b_id[m] = id;
            META_B_RECORD(&g_meta[id], m + 1u);
            m++;
            *out_m = m; *out_bare = 1;
            return ST_OK;
          }
        }
        if (pos == end) break;
      }
    }

    uint32_t line_start = pos;
    while (pos + 16u <= end) {
      v128_t v = wasm_v128_load(buf + pos);
      uint32_t bits = (uint32_t)wasm_i8x16_bitmask(wasm_i8x16_eq(v, v_nl));
      if (bits) { pos += (uint32_t)__builtin_ctz(bits); goto raw_b_nl; }
      pos += 16u;
    }
    while (pos < end && buf[pos] != '\n') pos++;
    if (pos == end) {
      if (__builtin_expect(m >= g_line_cap, 0)) {
        if (!ensure_line_cap(m + 1u)) return ST_ERR;
      }
      g_b_off[m] = line_start;
      g_b_off[m + 1u] = end;
      uint32_t id = ht_lookup_b(line_start, end - line_start);
      g_b_id[m] = id;
      if (id != 0u) META_B_RECORD(&g_meta[id], m + 1u);
      m++;
      *out_m = m; *out_bare = 1;
      return ST_OK;
    }
  raw_b_nl:
    pos++;
    if (__builtin_expect(m >= g_line_cap, 0)) {
      if (!ensure_line_cap(m + 1u)) return ST_ERR;
    }
    g_b_off[m] = line_start;
    uint32_t id = ht_lookup_b(line_start, pos - line_start);
    g_b_id[m] = id;
    if (id != 0u) {
      IdMeta* mm = &g_meta[id];
      META_B_RECORD(mm, m + 1u);
      if (META_A_UNIQUE(mm)) a_cur = (uint32_t)mm->a_pos + 1u;
      else if (a_cur < n) {
        if (g_a_id[a_cur] == id) a_cur++;
        else if (a_cur + 1u < n && g_a_id[a_cur + 1u] == id) a_cur += 2u;
        else if (a_cur + 2u < n && g_a_id[a_cur + 2u] == id) a_cur += 3u;
      }
    }
    m++;
  }
  g_b_off[m] = end;
  *out_m = m; *out_bare = 0;
  return ST_OK;
}

__attribute__((export_name("diff_raw_texts")))
int32_t diff_raw_texts(uint32_t old_abs, uint32_t old_len, uint32_t new_abs, uint32_t new_len) {
  uint32_t in_addr = (uint32_t)(uintptr_t)g_in_buf;
  uint32_t old_rel = old_abs - in_addr;
  uint32_t new_rel = new_abs - in_addr;
  g_out_pos = 0;
  g_distinct = 0;
  __builtin_memset(g_ht, 0, g_ht_cap * 4u);
  uint32_t n = 0, m = 0, distinct = 0;
  int old_bare = 0, new_bare = 0;
  int rc = scan_a_raw(old_rel, old_rel + old_len, &n, &old_bare, &distinct);
  if (rc != ST_OK) return rc;
  rc = scan_b_raw_synced(new_rel, new_rel + new_len, old_rel + old_len, n, old_bare, &m, &new_bare);
  if (rc != ST_OK) return rc;
  return diff_and_emit(n, m, old_bare, new_bare);
}
#endif
