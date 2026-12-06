// DFN3-LL conv-path kernels: encoder convs, df_conv1 + df_fc_emb + enc lin_in,
// the ERB decoder and df_convp. bf16 operands, fp32 accumulation (the oracle's
// conv="bf16"). Activations are bf16, channel-last [F][64].
//
// Operands are addressed by byte offset into a stream slot `s`, the core's arena
// `a` or its output object `o`: IRON kernel calls are typed by buffer shape.
// Offsets of vector operands are multiples of 64 bytes.
#include "aie_common.h"

static constexpr int C = 64;

template <typename T, typename P> static inline T *at(P *p, int32_t off) {
  return reinterpret_cast<T *>(reinterpret_cast<uintptr_t>(p) + off);
}

static inline vb ld(const bfloat16 *p) { return aie::load_v<L>(p); }
static inline vb bc(bfloat16 v) { return aie::broadcast<bfloat16, L>(v); }
static inline vf relu(vf v) { return aie::max(v, aie::zeros<float, L>()); }

static inline void copy(const uint8_t *src, uint8_t *dst, int32_t n) {
  for (int i = 0; i < n; i += 64)
    aie::store_v(dst + i, aie::load_v<64>(src + i));
}

// The ERB decoder's 1x1 depthwise skip for elements i..i+31 of a [F][64]
// activation: relu(w[c] e[i] + b[c]); w bf16[64] then b f32[64] at a+sk, e bf16 at a+ske.
static inline vf skip(const uint8_t *a, int32_t sk, int32_t ske, int i) {
  const int c = i % C;
  faccum acc(aie::load_v<L>(at<const float>(a, sk + 128) + c));
  acc = aie::mac(acc, ld(at<const bfloat16>(a, sk) + c), ld(at<const bfloat16>(a, ske) + i));
  return relu(acc.to_vector<float>());
}

// Depthwise (2,3) conv, pad 1 in F, over the previous and current frame:
// y[f][c] = sum_kf w[0][kf][c] p[f*st+kf-1][c] + w[1][kf][c] x[f*st+kf-1][c].
static inline void dw(const bfloat16 *w, const bfloat16 *p, const bfloat16 *x, int32_t nf_in,
                      int32_t st, bfloat16 *y) {
  const int nf = (nf_in - 1) / st + 1;
  for (int f = 0; f < nf; f++)
    for (int h = 0; h < C; h += L) {
      faccum acc = aie::zeros<accfloat, L>();
      for (int kf = 0; kf < 3; kf++) {
        const int fi = f * st + kf - 1;
        if (fi < 0 || fi >= nf_in)
          continue;
        acc = aie::mac(acc, ld(w + kf * C + h), ld(p + fi * C + h));
        acc = aie::mac(acc, ld(w + (3 + kf) * C + h), ld(x + fi * C + h));
      }
      aie::store_v(y + f * C + h, acc.to_vector<bfloat16>());
    }
}

// Pointwise conv: y[f][o] = relu(b[o] + sum_c x[f][c] w[c][o]) (+ skip when sk >= 0);
// weights bf16 [64][64] (input-major) at s+wo, bias f32[64] at s+wo+8192, x bf16 at a+x.
static inline void pw(const int8_t *s, int32_t wo, const uint8_t *a, int32_t x, int32_t nf,
                      int32_t sk, int32_t ske, bfloat16 *y) {
  const bfloat16 *w = at<const bfloat16>(s, wo);
  const float *b = at<const float>(s, wo + C * C * 2);
  const bfloat16 *xin = at<const bfloat16>(a, x);
  for (int f = 0; f < nf; f++) {
    faccum a0(aie::load_v<L>(b));
    faccum a1(aie::load_v<L>(b + L));
    for (int c = 0; c < C; c++) {
      const vb xb = bc(xin[f * C + c]);
      a0 = aie::mac(a0, xb, ld(w + c * C));
      a1 = aie::mac(a1, xb, ld(w + c * C + L));
    }
    vf v0 = relu(a0.to_vector<float>());
    vf v1 = relu(a1.to_vector<float>());
    if (sk >= 0) {
      v0 = aie::add(v0, skip(a, sk, ske, f * C));
      v1 = aie::add(v1, skip(a, sk, ske, f * C + L));
    }
    aie::store_v(y + f * C, to_bf(v0));
    aie::store_v(y + f * C + L, to_bf(v1));
  }
}

extern "C" {

void s2a(const int8_t *s, int32_t src, uint8_t *a, int32_t dst, int32_t n) {
  copy(at<const uint8_t>(s, src), a + dst, n);
}

void a2o(const uint8_t *a, int32_t src, int8_t *o, int32_t dst, int32_t n) {
  copy(a + src, at<uint8_t>(o, dst), n);
}

// a[dst] bf16[n] = s[src] f32[n], plus the skip when sk >= 0.
void s2b(const int8_t *s, int32_t src, uint8_t *a, int32_t dst, int32_t n, int32_t sk, int32_t ske) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const float *x = at<const float>(s, src);
  bfloat16 *y = at<bfloat16>(a, dst);
  for (int i = 0; i < n; i += L) {
    vf v = aie::load_v<L>(x + i);
    if (sk >= 0)
      v = aie::add(v, skip(a, sk, ske, i));
    aie::store_v(y + i, to_bf(v));
  }
}

// First conv, (3,3) over 3 frames, pad 1 in F: x bf16 [3][cin][nf] at a+x,
// weights bf16 [kt*3+kf][64] at s+wo, optional bias f32[64] at s+bo (then ReLU).
// Output channel c reads input channel c*cin/64 -> y bf16 [nf][64] at a+y.
void conv_in(const int8_t *s, int32_t wo, int32_t bo, uint8_t *a, int32_t x, int32_t cin,
             int32_t nf, int32_t y) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const bfloat16 *w = at<const bfloat16>(s, wo);
  const bfloat16 *xin = at<const bfloat16>(a, x);
  bfloat16 *out = at<bfloat16>(a, y);
  for (int f = 0; f < nf; f++)
    for (int h = 0; h < C; h += L) {
      const int ci = h * cin / C;
      faccum acc = aie::zeros<accfloat, L>();
      if (bo >= 0)
        acc = faccum(aie::load_v<L>(at<const float>(s, bo) + h));
      for (int kt = 0; kt < 3; kt++)
        for (int kf = 0; kf < 3; kf++) {
          const int fi = f + kf - 1;
          if (fi < 0 || fi >= nf)
            continue;
          acc = aie::mac(acc, bc(xin[(kt * cin + ci) * nf + fi]), ld(w + (kt * 3 + kf) * C + h));
        }
      vf v = acc.to_vector<float>();
      if (bo >= 0)
        v = relu(v);
      aie::store_v(out + f * C + h, to_bf(v));
    }
}

// dw with weights bf16 [2][3][64] at s+0 and frames in the arena.
void dw_a(const int8_t *s, uint8_t *a, int32_t p, int32_t x, int32_t nf_in, int32_t st, int32_t y) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  dw(at<const bfloat16>(s, 0), at<const bfloat16>(a, p), at<const bfloat16>(a, x), nf_in, st,
     at<bfloat16>(a, y));
}

// dw with the current frame in a slot, the previous frame and weights in the arena.
void dw_s(const int8_t *sx, uint8_t *a, int32_t w, int32_t p, int32_t nf_in, int32_t st, int32_t y) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  dw(at<const bfloat16>(a, w), at<const bfloat16>(a, p), at<const bfloat16>(sx, 0), nf_in, st,
     at<bfloat16>(a, y));
}

void pw_a(const int8_t *s, int32_t wo, uint8_t *a, int32_t x, int32_t nf, int32_t y, int32_t sk,
          int32_t ske) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  pw(s, wo, a, x, nf, sk, ske, at<bfloat16>(a, y));
}

void pw_o(const int8_t *s, int32_t wo, uint8_t *a, int32_t x, int32_t nf, int8_t *o, int32_t y) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  pw(s, wo, a, x, nf, -1, -1, at<bfloat16>(o, y));
}

// Depthwise ConvTranspose (1,3), stride 2, pad 1, output_padding 1: nf -> 2nf frequencies.
// y[2f] = w1 x[f], y[2f+1] = w2 x[f] + w0 x[f+1]; w bf16 [3][64] at s+0.
void convt(const int8_t *s, uint8_t *a, int32_t x, int32_t nf, int32_t y) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const bfloat16 *w = at<const bfloat16>(s, 0);
  const bfloat16 *xin = at<const bfloat16>(a, x);
  bfloat16 *out = at<bfloat16>(a, y);
  for (int f = 0; f < nf; f++)
    for (int h = 0; h < C; h += L) {
      const vb xv = ld(xin + f * C + h);
      faccum even = aie::mul(ld(w + C + h), xv);
      faccum odd = aie::mul(ld(w + 2 * C + h), xv);
      if (f + 1 < nf)
        odd = aie::mac(odd, ld(w + h), ld(xin + (f + 1) * C + h));
      aie::store_v(out + 2 * f * C + h, even.to_vector<bfloat16>());
      aie::store_v(out + (2 * f + 1) * C + h, odd.to_vector<bfloat16>());
    }
}

// Mask: m[f] = sigmoid(b + sum_{kt,kf,c} w[kt][kf][c] ctx[kt][f+kf-1][c]) over the
// previous (a+p) and current (a+x) bf16 [32][64] frames; w bf16 [2][3][64] at a+w,
// b f32 at a+b -> o+y f32 [32].
void outconv(uint8_t *a, int32_t p, int32_t x, int32_t w, int32_t b, int8_t *o, int32_t y) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const bfloat16 *wv = at<const bfloat16>(a, w);
  const bfloat16 *pv = at<const bfloat16>(a, p);
  const bfloat16 *xv = at<const bfloat16>(a, x);
  alignas(64) float sums[L];
  for (int f = 0; f < L; f++) {
    faccum acc = aie::zeros<accfloat, L>();
    for (int kf = 0; kf < 3; kf++) {
      const int fi = f + kf - 1;
      if (fi < 0 || fi >= L)
        continue;
      for (int h = 0; h < C; h += L) {
        acc = aie::mac(acc, ld(wv + kf * C + h), ld(pv + fi * C + h));
        acc = aie::mac(acc, ld(wv + (3 + kf) * C + h), ld(xv + fi * C + h));
      }
    }
    sums[f] = aie::reduce_add(acc.to_vector<float>());
  }
  const vf bias = aie::broadcast<float, L>(*at<const float>(a, b));
  aie::store_v(at<float>(o, y), sigmoid(aie::add(aie::load_v<L>(sums), bias)));
}


// Grouped linear: y[g][o] = act(sum_i x[g][i] w[g][i][o]), act 1 = ReLU; x bf16 at a+x,
// w bf16 [groups][nin][nout] at s+0, y f32.
static inline void glin_bf(const int8_t *s, const uint8_t *a, int32_t x, int32_t groups, int32_t nin,
                           int32_t nout, float *y, int32_t act) {
  const bfloat16 *w = at<const bfloat16>(s, 0);
  const bfloat16 *xin = at<const bfloat16>(a, x);
  for (int g = 0; g < groups; g++)
    for (int o = 0; o < nout; o += L) {
      faccum acc = aie::zeros<accfloat, L>();
      for (int i = 0; i < nin; i++)
        acc = aie::mac(acc, bc(xin[g * nin + i]), ld(w + (g * nin + i) * nout + o));
      vf v = acc.to_vector<float>();
      aie::store_v(y + g * nout + o, act == 1 ? relu(v) : v);
    }
}

void flin(const int8_t *s, uint8_t *a, int32_t x, int32_t groups, int32_t nin, int32_t nout,
          int32_t y, int32_t act) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  glin_bf(s, a, x, groups, nin, nout, at<float>(a, y), act);
}

void flin_o(const int8_t *s, uint8_t *a, int32_t x, int32_t groups, int32_t nin, int32_t nout,
            int8_t *o, int32_t y, int32_t act) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  glin_bf(s, a, x, groups, nin, nout, at<float>(o, y), act);
}

// a[dst] bf16[n] = s bf16[n] + a[x] f32[n].
void addb_s(const int8_t *s, uint8_t *a, int32_t x, int32_t dst, int32_t n) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const bfloat16 *e = at<const bfloat16>(s, 0);
  for (int i = 0; i < n; i += L)
    aie::store_v(at<bfloat16>(a, dst) + i,
                 to_bf(aie::add(to_f(ld(e + i)), aie::load_v<L>(at<const float>(a, x) + i))));
}

// df_convp: the (5,1) grouped time conv as running partial sums, then its 10x10 pointwise.
// Per frequency f: Y[j*16+o] = sum_c c0[f][c] Wt[c][j*16+o] is output o's tap 4-j of the
// current frame (Wt bf16 [64][96] at a+wt). The state f32 [nf][4][16] at a+st holds S1..S4,
// S_m = sum_{k>=m} Y_k of k-m hops ago: conv = Y0 + S1, S_m' = Y_m + S_{m+1}.
// p[f][o] = relu(b2[o] + sum_{i<10} conv[i] w2[i][o]), w2 bf16 [10][32] at a+w2,
// b2 f32 [32] at a+w2+1024. o: new state, then p f32 [nf][16].
void convp(const int8_t *c0s, uint8_t *a, int32_t wt, int32_t w2, int32_t sto, int32_t nf, int8_t *o) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const bfloat16 *W = at<const bfloat16>(a, wt);
  const bfloat16 *W2 = at<const bfloat16>(a, w2);
  const bfloat16 *c0 = at<const bfloat16>(c0s, 0);
  const float *st = at<const float>(a, sto);
  float *nst = at<float>(o, 0);
  float *p = nst + nf * 64;
  alignas(64) bfloat16 cv[L];
  for (int f = 0; f < nf; f++) {
    faccum y0 = aie::zeros<accfloat, L>(), y1 = y0, y2 = y0;
    for (int c = 0; c < C; c++) {
      const vb xb = bc(c0[f * C + c]);
      y0 = aie::mac(y0, xb, ld(W + c * 96));
      y1 = aie::mac(y1, xb, ld(W + c * 96 + L));
      y2 = aie::mac(y2, xb, ld(W + c * 96 + 2 * L));
    }
    const vf r0 = aie::add(aie::load_v<L>(st + f * 64), y0.to_vector<float>());      // [conv|S1']
    const vf r1 = aie::add(aie::load_v<L>(st + f * 64 + L), y1.to_vector<float>());  // [S2'|S3']
    aie::store_v(nst + f * 64, aie::concat(r0.extract<16>(1), r1.extract<16>(0)));
    aie::store_v(nst + f * 64 + L, aie::concat(r1.extract<16>(1), y2.to_vector<float>().extract<16>(0)));
    aie::store_v(cv, to_bf(r0));
    faccum acc(aie::load_v<L>(at<const float>(a, w2 + 1024)));
    for (int i = 0; i < 10; i++)
      acc = aie::mac(acc, bc(cv[i]), ld(W2 + i * L));
    aie::store_v(p + f * 16, relu(acc.to_vector<float>()).extract<16>(0));
  }
}
} // extern "C"
