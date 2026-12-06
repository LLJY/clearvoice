//! DeepFilterNet3-LL on an AMD XDNA2 NPU (Ryzen AI): the whole network, all six GRUs,
//! convs and both decoders, runs as one NPU dispatch per hop through `libcv_npu.so`
//! (plugin/npu, installed by build-npu.sh beside a private XRT). Its numerics: int8
//! GRU matmuls, fp32 gates, bf16 convs and grouped linears.
//!
//! State policy ([`DfnNetwork`](super::dfn_stream::DfnNetwork) in `dfn_stream`): the
//! network state advances every hop and every stage always runs, so unlike the ORT
//! graphs a decoder the decision skips does not keep its state frozen. The decision is
//! made from lsnr after the dispatch; with the default thresholds (lsnr is in (-15, 35))
//! every stage is applied anyway.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};

use crate::backend::dfn_stream::{
    DfnNetwork, DfnStream, NB_DF, NB_ERB, StageDecision, apply_stages,
};
use crate::engine::{Backend, BackendFactory};

const RTLD_NOW: c_int = 2;
const ERROR_LEN: usize = 512;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

type OpenFn = unsafe extern "C" fn(*const c_char, *mut c_char, usize) -> *mut c_void;
type HopFn = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *mut f32,
    *mut f32,
    *mut f32,
    *mut c_char,
    usize,
) -> c_int;
type ResetFn = unsafe extern "C" fn(*mut c_void);
type CloseFn = unsafe extern "C" fn(*mut c_void);

/// The user build under ~/.local/lib/clearvoice/npu, else the packaged copy, with
/// symlinks resolved. The user directory may be a symlink that an install swaps to a new
/// versioned directory at any time; resolving once and using the result for both dlopen
/// and `cv_npu_open` keeps this process on one version.
fn install_dir() -> Option<PathBuf> {
    let user = std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".local/lib/clearvoice/npu"));
    user.into_iter()
        .chain([PathBuf::from("/usr/lib/clearvoice/npu")])
        .filter_map(|dir| std::fs::canonicalize(dir).ok())
        .find(|dir| dir.join("libcv_npu.so").is_file())
}

fn c_path(path: &Path) -> Result<CString, String> {
    CString::new(path.as_os_str().as_encoded_bytes())
        .map_err(|_| format!("{} contains a NUL byte", path.display()))
}

fn error_text(buffer: &[c_char]) -> String {
    // SAFETY: the shim writes a NUL-terminated message within the buffer it was given.
    unsafe { CStr::from_ptr(buffer.as_ptr()) }.to_string_lossy().into_owned()
}

/// The whole network on the NPU. Errors: a failed dispatch returns `Err` and invalidates
/// the hop. `reset` clears the device-side state and cannot fail.
struct NpuNetwork {
    handle: *mut c_void,
    hop: HopFn,
    reset: ResetFn,
    close: CloseFn,
}

impl NpuNetwork {
    fn open() -> Result<Self, String> {
        let dir = install_dir()
            .ok_or("the DFN3-LL NPU build is not installed (run ./build-npu.sh)")?;
        let library = c_path(&dir.join("libcv_npu.so"))?;
        // The library and its XRT stay loaded for the process: XRT does not support
        // unloading. Its RPATH $ORIGIN/lib loads the private XRT installed with it.
        // SAFETY: plain dlopen/dlsym; every symbol is checked before it is cast.
        let library = unsafe { dlopen(library.as_ptr(), RTLD_NOW) };
        if library.is_null() {
            // SAFETY: dlerror returns a NUL-terminated message after a failed dlopen.
            let reason = unsafe { CStr::from_ptr(dlerror()) }.to_string_lossy().into_owned();
            return Err(format!("could not load libcv_npu.so: {reason}"));
        }
        let symbol = |name: &CStr| {
            // SAFETY: library is a live dlopen handle.
            let pointer = unsafe { dlsym(library, name.as_ptr()) };
            if pointer.is_null() {
                Err(format!("libcv_npu.so lacks {}", name.to_string_lossy()))
            } else {
                Ok(pointer)
            }
        };
        // SAFETY: the symbols are the shim's extern "C" functions with these signatures.
        let (open, hop, reset, close) = unsafe {
            (
                std::mem::transmute::<*mut c_void, OpenFn>(symbol(c"cv_npu_open")?),
                std::mem::transmute::<*mut c_void, HopFn>(symbol(c"cv_npu_hop")?),
                std::mem::transmute::<*mut c_void, ResetFn>(symbol(c"cv_npu_reset")?),
                std::mem::transmute::<*mut c_void, CloseFn>(symbol(c"cv_npu_close")?),
            )
        };
        let dir_c = c_path(&dir)?;
        let mut error = [0 as c_char; ERROR_LEN];
        // SAFETY: dir_c and error outlive the call; error's length is passed.
        let handle = unsafe { open(dir_c.as_ptr(), error.as_mut_ptr(), ERROR_LEN) };
        if handle.is_null() {
            return Err(format!("NPU setup failed: {}", error_text(&error)));
        }
        Ok(Self { handle, hop, reset, close })
    }
}

impl DfnNetwork for NpuNetwork {
    fn infer(
        &mut self,
        feat_erb: &[f32],
        feat_spec: &[f32],
        thresholds: [f32; 3],
        mask: &mut [f32],
        coefs: &mut [f32],
    ) -> Result<(f32, StageDecision), String> {
        assert!(feat_erb.len() == NB_ERB && feat_spec.len() == 2 * NB_DF);
        assert!(mask.len() == NB_ERB && coefs.len() == NB_DF * 10);
        let mut lsnr = 0.0f32;
        let mut error = [0 as c_char; ERROR_LEN];
        // SAFETY: the slices have the lengths the shim reads and writes (asserted above).
        let status = unsafe {
            (self.hop)(
                self.handle,
                feat_erb.as_ptr(),
                feat_spec.as_ptr(),
                &mut lsnr,
                mask.as_mut_ptr(),
                coefs.as_mut_ptr(),
                error.as_mut_ptr(),
                ERROR_LEN,
            )
        };
        if status != 0 {
            return Err(format!("NPU hop failed: {}", error_text(&error)));
        }
        Ok((lsnr, apply_stages(lsnr, thresholds[0], thresholds[1], thresholds[2])))
    }

    fn reset(&mut self) -> Result<(), String> {
        // SAFETY: handle is live until drop.
        unsafe { (self.reset)(self.handle) };
        Ok(())
    }
}

impl Drop for NpuNetwork {
    fn drop(&mut self) {
        // SAFETY: handle came from cv_npu_open and is closed once.
        unsafe { (self.close)(self.handle) }
    }
}

/// The whole network on an AMD XDNA2 NPU, one dispatch per hop.
pub fn stream() -> Result<DfnStream, String> {
    Ok(DfnStream::new(Box::new(NpuNetwork::open()?)))
}

pub fn factory() -> BackendFactory {
    Box::new(|| Ok(Box::new(stream()?) as Box<dyn Backend>))
}
