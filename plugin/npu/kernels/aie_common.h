// Helpers shared by the DFN3-LL NPU kernels. AIE2P emulates fp32 vector
// arithmetic at 32 lanes (16-lane float ops fail to legalize), so float math is 32 wide.
#pragma once
#include <aie_api/aie.hpp>
#include <stdint.h>

#include "exp_f32.h"

static constexpr int L = 32;
using vf = aie::vector<float, L>;
using vb = aie::vector<bfloat16, L>;
using vi = aie::vector<int32, L>;
using faccum = aie::accum<accfloat, L>;

static inline vf splat(float v) { return aie::broadcast<float, L>(v); }
static inline vf fmul(vf a, vf b) { return aie::mul(a, b).to_vector<float>(); }
static inline vb to_bf(vf v) { return faccum(v).to_vector<bfloat16>(); }
static inline vf to_f(vb v) { return aie::mul(v, aie::broadcast<bfloat16, L>(1.0f)).to_vector<float>(); }

static inline vf sigmoid(vf x) {
  vf e = exp_f32<L>(faccum(aie::sub(aie::zeros<float, L>(), x))).to_vector<float>();
  return aie::inv(aie::add(e, splat(1.0f)));
}

// tanh(x) = 2 sigmoid(2x) - 1
static inline vf tanh_v(vf x) {
  vf s = sigmoid(aie::add(x, x));
  return aie::sub(aie::add(s, s), splat(1.0f));
}
