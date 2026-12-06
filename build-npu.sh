#!/usr/bin/env bash
# Build the DFN3-LL NPU backend (AMD XDNA2 / Ryzen AI 300, aie2p) for the ClearVoice
# LADSPA plugin's dfn3-ll-npu model, without root:
#   1. XRT 2.25.0 (the system xrt's ABI) + the amdxdna shim from xdna-driver 1.8, with
#      the shim's MAP_LOCKED dropped (its 64 MB heap exceeds the default 8 MB memlock).
#   2. mlir-aie/IRON + Peano wheels in a venv; compile the design to an xclbin.
#   3. libcv_npu.so (plugin/npu/host/cv_npu.cpp), RPATH $ORIGIN/lib, beside the private XRT.
# Installs into a versioned directory behind the symlink ~/.local/lib/clearvoice/npu (or
# $CLEARVOICE_NPU_DIR), swapped atomically; the previous version is kept for running hosts.
# Needs: the amdxdna kernel driver, xrt (headers), cmake, ninja, git, g++, uv, boost.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CACHE="${CLEARVOICE_NPU_CACHE:-$HOME/.cache/clearvoice/npu}"
INSTALL_DIR="${CLEARVOICE_NPU_DIR:-$HOME/.local/lib/clearvoice/npu}"
XDNA_REV=31c01f2019e79e13603239478dad8291a27897a5     # xdna-driver branch 1.8
XRT_TAG=2.25.0                                         # = its xrt submodule, = system xrt
RAPIDJSON_REV=297637bc0a0f00dc504dbc1a47ebdaa577f8ae19
MLIR_AIE_VERSION=1.4.5
LLVM_AIE_VERSION=22.0.0.2026102001+4f5df13d

for cmd in cmake ninja git g++ uv; do
    command -v "$cmd" &>/dev/null || { echo "Missing build command: $cmd" >&2; exit 1; }
done
# XRT's CMake runs Python scripts that need PyYAML; pin the system interpreter so an
# active venv (e.g. the IRON one) is never picked up instead.
SYSTEM_PYTHON=/usr/bin/python3
"$SYSTEM_PYTHON" -c 'import yaml' 2>/dev/null || { echo "Missing python-yaml for $SYSTEM_PYTHON" >&2; exit 1; }
[[ -f /usr/include/xrt/xrt_bo.h ]] || { echo "Missing XRT headers (install xrt)" >&2; exit 1; }
[[ -e /dev/accel/accel0 ]] || { echo "No NPU device node (/dev/accel/accel0; amdxdna driver)" >&2; exit 1; }
mkdir -p "$CACHE"

checkout() {  # dir url rev (a commit SHA or refs/tags/...)
    if [[ ! -d "$1/.git" ]]; then
        git init -q "$1"
        git -C "$1" remote add origin "$2"
    fi
    local want have
    want="$(git -C "$1" rev-parse -q --verify "$3^{commit}" 2>/dev/null || true)"
    have="$(git -C "$1" rev-parse -q --verify 'HEAD^{commit}' 2>/dev/null || true)"
    # An empty clone resolves neither: fetch unless the wanted commit is checked out.
    if [[ -z "$want" || "$want" != "$have" ]]; then
        if [[ "$3" == refs/* ]]; then
            git -C "$1" fetch -q --depth 1 origin "+$3:$3"   # keep the tag so reruns resolve it
        else
            git -C "$1" fetch -q --depth 1 origin "$3"
        fi
        git -C "$1" checkout -q --force FETCH_HEAD
    fi
}

# --- 1. XRT + amdxdna shim -------------------------------------------------------
checkout "$CACHE/rapidjson" https://github.com/Tencent/rapidjson.git "$RAPIDJSON_REV"
if [[ ! -f "$CACHE/prefix/deps/lib/cmake/RapidJSON/RapidJSONConfig.cmake" ]]; then
    cmake -G Ninja -S "$CACHE/rapidjson" -B "$CACHE/rapidjson/build" -DCMAKE_INSTALL_PREFIX="$CACHE/prefix/deps" \
        -DRAPIDJSON_BUILD_DOC=OFF -DRAPIDJSON_BUILD_EXAMPLES=OFF -DRAPIDJSON_BUILD_TESTS=OFF
    ninja -C "$CACHE/rapidjson/build" install
fi

XDNA="$CACHE/xdna-driver"
checkout "$XDNA" https://github.com/amd/xdna-driver.git "$XDNA_REV"
checkout "$XDNA/xrt" https://github.com/Xilinx/XRT.git "refs/tags/$XRT_TAG"
git -C "$XDNA/xrt" submodule update -q --init --recursive --depth 1
# The memlock fix: GEM-backed BO pages are pinned by the driver; MAP_LOCKED only
# charges them to RLIMIT_MEMLOCK.
sed -i 's/MAP_SHARED | MAP_LOCKED | flags/MAP_SHARED | flags/' "$XDNA/src/shim/buffer.cpp"
grep -q 'MAP_SHARED | flags, dev_offset' "$XDNA/src/shim/buffer.cpp" \
    || { echo "xdna-driver shim mmap changed; re-check the MAP_LOCKED patch" >&2; exit 1; }
cmake -G Ninja -S "$XDNA" -B "$XDNA/build-user" -DCMAKE_BUILD_TYPE=Release -DSKIP_KMOD=1 \
    -DXRT_ENABLE_WERROR=OFF -DXRT_PLUGIN_VERSION_STRING="$XRT_TAG" \
    -DPython3_EXECUTABLE="$SYSTEM_PYTHON" -DPYTHON_EXECUTABLE="$SYSTEM_PYTHON" \
    -DCMAKE_PREFIX_PATH="$CACHE/prefix/deps" -DCMAKE_INSTALL_PREFIX="$CACHE/prefix" >/dev/null
ninja -C "$XDNA/build-user" xrt_driver_xdna

# --- 2. IRON toolchain + design ----------------------------------------------------
VENV="$CACHE/ironenv"
[[ -x "$VENV/bin/python" ]] || uv venv -q -p 3.14 "$VENV"
uv pip install -q -p "$VENV/bin/python" "mlir_aie==$MLIR_AIE_VERSION" "llvm-aie==$LLVM_AIE_VERSION" \
    numpy==2.5.5 onnx==1.23.2 onnxruntime==1.29.0 ml_dtypes==0.7.0 \
    -f https://github.com/Xilinx/mlir-aie/releases/expanded_assets/v$MLIR_AIE_VERSION \
    -f https://github.com/Xilinx/llvm-aie/releases/expanded_assets/nightly

SP="$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
STAGE="$(mktemp -d "$CACHE/stage.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT
(
    export MLIR_AIE_INSTALL_DIR="$SP/mlir_aie" PEANO_INSTALL_DIR="$SP/llvm-aie" NPU2=1
    export PATH="$MLIR_AIE_INSTALL_DIR/bin:$PATH" PYTHONPATH="$MLIR_AIE_INSTALL_DIR/python"
    cd "$SCRIPT_DIR"
    "$VENV/bin/python" plugin/npu/dfn_npu.py --export "$STAGE"
)

# --- 3. Host shim -------------------------------------------------------------------
# XRT takes the parent of the loaded libxrt_coreutil's directory as its root and loads
# its core and driver plugin from <root>/lib, so the private XRT goes in lib/.
XRT_BUILD="$XDNA/build-user/xrt/src/runtime_src/core"
mkdir -p "$STAGE/lib"
cp -a "$XRT_BUILD"/common/libxrt_coreutil.so* "$XRT_BUILD"/pcie/linux/libxrt_core.so* \
    "$XDNA"/build-user/src/shim/libxrt_driver_xdna.so* "$STAGE/lib/"
g++ -O2 -std=c++17 -shared -fPIC -fvisibility=hidden -I"$STAGE" \
    -Wl,--exclude-libs,ALL -Wl,-rpath,'$ORIGIN/lib' -L"$STAGE/lib" \
    -o "$STAGE/libcv_npu.so" "$SCRIPT_DIR/plugin/npu/host/cv_npu.cpp" -l:libxrt_coreutil.so.2
rm -rf "$STAGE/dfn_npu_layout.h" "$STAGE"/*.prj
chmod 755 "$STAGE"

# Publish atomically: the new version gets its own directory and the symlink is swapped
# with rename(2), so a host opening the backend sees either the old or the new install.
mkdir -p "$(dirname "$INSTALL_DIR")"
VERSION_DIR="$INSTALL_DIR.$(date +%Y%m%d%H%M%S)"
mv "$STAGE" "$VERSION_DIR"
trap - EXIT
previous="$(readlink "$INSTALL_DIR" 2>/dev/null || true)"
if [[ -d "$INSTALL_DIR" && ! -L "$INSTALL_DIR" ]]; then
    previous="$(basename "$INSTALL_DIR").legacy"   # a pre-symlink install
    rm -rf "$INSTALL_DIR.legacy"
    mv "$INSTALL_DIR" "$INSTALL_DIR.legacy"
fi
ln -sfn "$(basename "$VERSION_DIR")" "$INSTALL_DIR.link"
mv -T "$INSTALL_DIR.link" "$INSTALL_DIR"
for old in "$INSTALL_DIR".*; do   # keep the new and the previous version only
    case "$(basename "$old")" in
        "$(basename "$VERSION_DIR")" | "$previous") ;;
        *) rm -rf "$old" ;;
    esac
done
echo "Installed DFN3-LL NPU backend: $INSTALL_DIR -> $(basename "$VERSION_DIR")"
