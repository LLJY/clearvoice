// DFN3-LL GRU core kernels. Each GRU core owns UNITS hidden units of all six
// GRUs and the grouped linears whose groups fall in those units.
//
// GEMV: uint8 activations (onnx DynamicQuantizeLinear, per call) x int8 weights
// (per output row scale) on aie::mmul<8, 8, 8>, dequantized to float with the
// row's bias. Gates and state in float32; grouped linears bf16 x bf16 -> f32.
// AIE2P emulates fp32 vector arithmetic at 32 lanes, so all float math is 32-wide.
//
// Every float operand lives in one per-core arena `r` (the core's result object,
// which doubles as scratch), addressed by float offsets: IRON kernel calls are
// typed by buffer shape, so one shape keeps one symbol per kernel.
#include "aie_common.h"

#ifndef UNITS
#define UNITS 128
#endif

static constexpr int K = 512;
static constexpr int KT = K / 8;          // A/B tiles per row group
static constexpr int TILE_W = 16 * K;     // weight bytes in a tile (16 rows)
static constexpr int ACT_BYTES = K * 8;   // 8x8 A tiles, row 0 used
static constexpr int TILES_PER_SIDE = 3 * UNITS / 16;

using MMUL = aie::mmul<8, 8, 8, uint8, int8, acc32>;

// After an activation's A tiles: float scale, int32 zero point.
struct QuantParams {
  float scale;
  int32_t zp;
};

// Dynamic uint8 quantization of a 512-vector laid out as `chunk` floats every
// `stride` floats from x + base, into A tiles (row 0) and QuantParams.
static inline void quantize(const float *restrict x, int32_t base, int32_t chunk,
                            int32_t stride, uint8_t *restrict act) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::set_saturation(aie::saturation_mode::saturate);
  vf lo = aie::zeros<float, L>();
  vf hi = aie::zeros<float, L>();
  for (int c = 0; c < K / chunk; c++)
    for (int i = 0; i < chunk; i += L) {
      vf v = aie::load_v<L>(x + base + c * stride + i);
      lo = aie::min(lo, v);
      hi = aie::max(hi, v);
    }
  QuantParams *qp = reinterpret_cast<QuantParams *>(act + ACT_BYTES);
  // Scalar float arithmetic on reduced values lowers to illegal 16-lane ops: stay 32-wide.
  const vf lv = splat(aie::reduce_min(lo));
  const float range = aie::sub(splat(aie::reduce_max(hi)), lv)[0];
  const float neg_l = aie::sub(aie::zeros<float, L>(), lv)[0];
  float scale = range / 255.0f;
  int32_t zp = 0;
  float inv = 0.0f;
  if (range > 0.0f) {
    zp = aie::to_fixed<int32>(neg_l / scale, 0);
    zp = zp < 0 ? 0 : (zp > 255 ? 255 : zp);
    inv = 1.0f / scale;
  } else {
    scale = 1.0f;
  }
  qp->scale = scale;
  qp->zp = zp;
  const vf vinv = splat(inv);
  const vi vzp = aie::broadcast<int32, L>(zp);
  const vi v0 = aie::zeros<int32, L>();
  const vi v255 = aie::broadcast<int32, L>(255);
  int k = 0;
  for (int c = 0; c < K / chunk; c++)
    for (int i = 0; i < chunk; i += L, k += L) {
      vf v = aie::load_v<L>(x + base + c * stride + i);
      vi q = aie::add(aie::to_fixed<int32>(fmul(v, vinv), 0), vzp);
      q = aie::min(aie::max(q, v0), v255);
      for (int l = 0; l < L; l++) {
        const int e = k + l;
        act[(e >> 3) * 64 + (e & 7)] = static_cast<uint8_t>(q[l]);
      }
    }
}

extern "C" {

// x: the core's gather object.
void quant_g(const float *restrict x, int32_t base, int32_t chunk, int32_t stride,
             uint8_t *restrict act) {
  quantize(x, base, chunk, stride, act);
}

// x: floats at the start of a stream slot (x_enc or a previous GRU state).
void quant_t(const int8_t *restrict slot, int32_t base, int32_t chunk, int32_t stride,
             uint8_t *restrict act) {
  quantize(reinterpret_cast<const float *>(slot), base, chunk, stride, act);
}

// r[dst ..] = slot floats [src ..], n floats.
void from_slot(const int8_t *restrict slot, int32_t src, float *restrict r, int32_t dst, int32_t n) {
  const float *s = reinterpret_cast<const float *>(slot);
  for (int i = 0; i < n; i += L)
    aie::store_v(r + dst + i, aie::load_v<L>(s + src + i));
}

// 16 weight rows: tile idx < TILES_PER_SIDE uses act_x, else act_h -> r[pre + idx*16 ..].
// The tile's aux after the weights: float scale[16], float bias[16], int32 rowsum[16].
void gru_tile(const uint8_t *restrict act_x, const uint8_t *restrict act_h,
              const int8_t *restrict tile, float *restrict r, int32_t pre, int32_t idx) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const uint8_t *act = idx < TILES_PER_SIDE ? act_x : act_h;
  const QuantParams *qp = reinterpret_cast<const QuantParams *>(act + ACT_BYTES);
  alignas(64) int32_t acc[L];
  for (int g = 0; g < 2; g++) {
    const int8_t *wg = tile + g * KT * 64;
    MMUL c;
    c.mul(aie::load_v<64>(act), aie::load_v<64>(wg));
    for (int kt = 1; kt < KT; kt++)
      c.mac(aie::load_v<64>(act + kt * 64), aie::load_v<64>(wg + kt * 64));
    aie::vector<int32, 16> row0 = c.to_accum().template extract<16>(0).template to_vector<int32>();
    aie::store_v(acc + 8 * g, row0.template extract<8>(0));
  }
  const float *aux = reinterpret_cast<const float *>(tile + TILE_W);
  const int32_t *rowsum = reinterpret_cast<const int32_t *>(aux + 32);
  for (int i = 0; i < 16; i++)
    acc[i] -= qp->zp * rowsum[i];
  for (int i = 16; i < L; i++)
    acc[i] = 0;
  // aux floats: scale[16] then bias[16]; lanes 16..31 of the products are unused.
  vf f = aie::to_float(aie::load_v<L>(acc), 0);
  vf scale = aie::load_v<L>(aux);                       // [scale | bias]
  vf bias = aie::shuffle_down(scale, 16);
  f = aie::add(fmul(fmul(f, splat(qp->scale)), scale), bias);
  alignas(64) float out[L];
  aie::store_v(out, f);
  for (int i = 0; i < 16; i++)
    r[pre + idx * 16 + i] = out[i];
}

// r[pre ..] = [x|h][z|r|n][UNITS] pre-activations, r[hp ..] this core's previous state.
// h_new = (1 - z) n + z h_prev -> r[out ..].
void gru_gates(float *restrict r, int32_t pre, int32_t hp, int32_t out) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const float *px = r + pre;
  const float *ph = px + 3 * UNITS;
  for (int u = 0; u < UNITS; u += L) {
    vf z = sigmoid(aie::add(aie::load_v<L>(px + u), aie::load_v<L>(ph + u)));
    vf rr = sigmoid(aie::add(aie::load_v<L>(px + UNITS + u), aie::load_v<L>(ph + UNITS + u)));
    vf n = tanh_v(aie::add(aie::load_v<L>(px + 2 * UNITS + u),
                           fmul(rr, aie::load_v<L>(ph + 2 * UNITS + u))));
    vf h = aie::load_v<L>(r + hp + u);
    aie::store_v(r + out + u, aie::add(n, fmul(z, aie::sub(h, n))));
  }
}

// Grouped linear, bf16 weights from a tile: groups x [in][out_pad].
// r[y + g*out_pad + o] = act(sum_i r[x + g*in + i] w[g][i][o]); act 0 none, 1 relu, 2 tanh.
void glin(float *restrict r, int32_t x, const int8_t *restrict tile, int32_t groups, int32_t in,
          int32_t out_pad, int32_t y, int32_t act) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const bfloat16 *w = reinterpret_cast<const bfloat16 *>(tile);
  alignas(64) bfloat16 xb[64];
  for (int g = 0; g < groups; g++) {
    for (int i = 0; i < in; i += L)
      aie::store_v(xb + i, faccum(aie::load_v<L>(r + x + g * in + i)).to_vector<bfloat16>());
    const bfloat16 *wg = w + g * in * out_pad;
    for (int o = 0; o < out_pad; o += L) {
      faccum acc = aie::zeros<accfloat, L>();
      for (int i = 0; i < in; i++)
        acc = aie::mac(acc, aie::broadcast<bfloat16, L>(xb[i]), aie::load_v<L>(wg + i * out_pad + o));
      vf v = acc.to_vector<float>();
      if (act == 1)
        v = aie::max(v, aie::zeros<float, L>());
      else if (act == 2)
        v = tanh_v(v);
      aie::store_v(r + y + g * out_pad + o, v);
    }
  }
}

// r[dst ..] = r[a ..] + r[b ..], n floats.
void vadd(float *restrict r, int32_t a, int32_t b, int32_t dst, int32_t n) {
  for (int i = 0; i < n; i += L)
    aie::store_v(r + dst + i, aie::add(aie::load_v<L>(r + a + i), aie::load_v<L>(r + b + i)));
}

// s[dst ..] = r[src ..], n floats (into the gather slice).
void to_slice(const float *restrict r, int32_t src, float *restrict s, int32_t dst, int32_t n) {
  for (int i = 0; i < n; i += L)
    aie::store_v(s + dst + i, aie::load_v<L>(r + src + i));
}

// r[out] = sum_i r[x + i] w[i] over UNITS floats, w the tile's aux floats.
void dot_aux(float *restrict r, int32_t x, const int8_t *restrict tile, int32_t out) {
  const float *w = reinterpret_cast<const float *>(tile + TILE_W);
  vf acc = aie::zeros<float, L>();
  for (int i = 0; i < UNITS; i += L)
    acc = aie::add(acc, fmul(aie::load_v<L>(r + x + i), aie::load_v<L>(w + i)));
  r[out] = aie::reduce_add(acc);
}

} // extern "C"
