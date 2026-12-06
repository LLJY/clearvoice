// C ABI over XRT for the DFN3-LL NPU hop (plugin/npu/dfn_npu.py, dfn_hop).
//
// One dispatch per hop over four buffers: X (the features and their two previous
// frames), W (static weights), SA (previous state, read) and SB (this hop's state and
// outputs, written). Two runs with SA/SB swapped alternate, so state never leaves the
// device memory. dfn_npu_layout.h is generated with the xclbin (dfn_npu.py --export); its
// BUILD_ID is also the weights file's trailer, so this library only runs the artifacts it
// was built against.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <fstream>
#include <string>
#include <vector>

#include "dfn_npu_layout.h"
#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/xrt_kernel.h"

namespace {

std::vector<char> read_file(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    throw std::runtime_error("cannot read " + path);
  return std::vector<char>((std::istreambuf_iterator<char>(f)), {});
}

// A hop takes about 1 ms; one that has not completed after this is treated as a device
// failure (the plugin then goes dry and ClearVoice falls back to stock).
constexpr std::chrono::milliseconds HOP_TIMEOUT{200};

struct CvNpu {
  xrt::device device{0};
  xrt::hw_context context;
  xrt::kernel kernel;
  xrt::bo insts, x, w, s[2];
  xrt::run runs[2];
  int cur = 0;              // runs[cur] reads s[cur], writes s[cur ^ 1]
  bool state_dirty = true;  // s[] zeroed on the host, not yet synced
  bool failed = false;      // a hop timed out or failed: the device state is unknown
  float erb[3][NB_ERB] = {};
  float spec[3][2 * NB_DF] = {};

  explicit CvNpu(const std::string &dir) {
    xrt::xclbin xclbin{dir + "/dfn3_ll_npu.xclbin"};
    std::string name;
    for (auto &k : xclbin.get_kernels())
      if (k.get_name().rfind("MLIR_AIE", 0) == 0)
        name = k.get_name();
    device.register_xclbin(xclbin);
    context = xrt::hw_context(device, xclbin.get_uuid());
    kernel = xrt::kernel(context, name);

    const auto raw = read_file(dir + "/dfn3_ll_npu.insts");
    insts = xrt::bo(device, raw.size(), XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
    std::memcpy(insts.map<char *>(), raw.data(), raw.size());
    insts.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    const auto weights = read_file(dir + "/dfn3_ll_npu.weights");
    const size_t id_len = sizeof BUILD_ID - 1;
    if (weights.size() != W_BYTES + id_len ||
        std::memcmp(weights.data() + W_BYTES, BUILD_ID, id_len) != 0)
      throw std::runtime_error(dir + " holds NPU artifacts from another build; rerun ./build-npu.sh");
    x = xrt::bo(device, X_BYTES, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(3));
    w = xrt::bo(device, W_BYTES, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(4));
    std::memcpy(w.map<char *>(), weights.data(), W_BYTES);
    w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    s[0] = xrt::bo(device, S_BYTES, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(5));
    s[1] = xrt::bo(device, S_BYTES, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(6));
    for (int i = 0; i < 2; i++) {
      runs[i] = xrt::run(kernel);
      runs[i].set_arg(0, 3u);
      runs[i].set_arg(1, insts);
      runs[i].set_arg(2, static_cast<uint32_t>(raw.size() / 4));
      runs[i].set_arg(3, x);
      runs[i].set_arg(4, w);
      runs[i].set_arg(5, s[i]);
      runs[i].set_arg(6, s[i ^ 1]);
    }
    reset();
  }

  // Zero the state; it reaches the device with the next hop.
  void reset() {
    for (auto &bo : s)
      std::memset(bo.map<char *>(), 0, S_BYTES);
    std::memset(erb, 0, sizeof erb);
    std::memset(spec, 0, sizeof spec);
    cur = 0;
    state_dirty = true;
    failed = false;
  }

  void hop(const float *feat_erb, const float *feat_spec, float *lsnr, float *mask, float *coefs) {
    if (failed)
      throw std::runtime_error("NPU failed earlier; reset the backend");
    if (state_dirty) {
      for (auto &bo : s)
        bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      state_dirty = false;
    }
    std::memmove(erb[0], erb[1], 2 * sizeof erb[0]);
    std::memcpy(erb[2], feat_erb, sizeof erb[2]);
    std::memmove(spec[0], spec[1], 2 * sizeof spec[0]);
    std::memcpy(spec[2], feat_spec, sizeof spec[2]);
    char *xm = x.map<char *>();
    std::memcpy(xm + X_ERB, erb, sizeof erb);
    std::memcpy(xm + X_SPEC, spec, sizeof spec);
    x.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    runs[cur].start();
    const auto state = runs[cur].wait(HOP_TIMEOUT);
    if (state != ERT_CMD_STATE_COMPLETED) {
      failed = true;
      if (state == ERT_CMD_STATE_TIMEOUT)
        runs[cur].abort();  // synchronous: the device no longer writes these buffers
      throw std::runtime_error("NPU hop did not complete (state " + std::to_string(state) + ")");
    }
    xrt::bo &out = s[cur ^ 1];
    out.sync(XCL_BO_SYNC_BO_FROM_DEVICE, S_OUT_END - S_OUT_BEGIN, S_OUT_BEGIN);
    cur ^= 1;

    const char *sb = out.map<const char *>();
    auto slot = [&](int i) { return reinterpret_cast<const float *>(sb + S_GRU + i * TILE); };
    float dot = LSNR_BIAS;
    for (int j = 0; j < N_CORES; j++)
      dot += slot(9)[j * U];
    *lsnr = 50.0f / (1.0f + std::exp(-dot)) - 15.0f;
    std::memcpy(mask, sb + S_DEC, NB_ERB * sizeof(float));
    // coef_t: core j's df_out groups 4j..4j+3, 64-padded, over slots 7 and 8; plus the
    // df_convp output p [f][16] in four 24-frequency quarters.
    for (int k = 0; k < NB_DF * 10; k++) {
      const int group = k / 60, o = k % 60, j = group / 4, gi = group % 4;
      const float coef_t = slot(7 + gi / 2)[j * U + (gi % 2) * 64 + o];
      const int f = k / 10, q = f / 24;
      const float *p = reinterpret_cast<const float *>(sb + S_CONVP + q * COUT + CONVP_P);
      coefs[k] = coef_t + p[(f % 24) * 16 + k % 10];
    }
    bool finite = std::isfinite(*lsnr);
    for (int i = 0; i < NB_ERB; i++)
      finite &= std::isfinite(mask[i]);
    for (int k = 0; k < NB_DF * 10; k++)
      finite &= std::isfinite(coefs[k]);
    if (!finite) {
      failed = true;  // NaN/Inf now lives in the device state too
      throw std::runtime_error("NPU hop produced non-finite outputs");
    }
  }
};

void set_error(char *err, size_t len, const char *what) {
  if (err && len)
    std::snprintf(err, len, "%s", what);
}

}  // namespace

#define CV_NPU_API __attribute__((visibility("default")))

extern "C" {

CV_NPU_API void *cv_npu_open(const char *dir, char *err, size_t err_len) {
  try {
    return new CvNpu(dir);
  } catch (const std::exception &e) {
    set_error(err, err_len, e.what());
    return nullptr;
  }
}

CV_NPU_API int cv_npu_hop(void *handle, const float *feat_erb, const float *feat_spec, float *lsnr,
                          float *mask, float *coefs, char *err, size_t err_len) {
  try {
    static_cast<CvNpu *>(handle)->hop(feat_erb, feat_spec, lsnr, mask, coefs);
    return 0;
  } catch (const std::exception &e) {
    set_error(err, err_len, e.what());
    return -1;
  }
}

CV_NPU_API void cv_npu_reset(void *handle) { static_cast<CvNpu *>(handle)->reset(); }

CV_NPU_API void cv_npu_close(void *handle) { delete static_cast<CvNpu *>(handle); }

}  // extern "C"
