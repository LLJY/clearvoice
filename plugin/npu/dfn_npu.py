"""DFN3-LL hop on the NPU: encoder convs, all six GRUs, ERB decoder, df_convp.

One dispatch per 10 ms hop over four buffers:
  X   the hop's features with their two previous frames (host-written)
  W   static weights, every core's slots in stream order
  SA  the previous hop's state (read), SB this hop's state and outputs (written);
      the host swaps SA and SB each hop

Each core reads one stream of fixed-size slots, assembled by the runtime sequence
from W, X, SA and SB, and drains one output into SB. Stages run in phases that
exchange activations through SB: [erb_enc, df_enc0] -> [df_enc1, convp] -> GRU x4
-> erb_dec. The GRU cores own U hidden units each of every GRU and exchange full
vectors through a memtile join + broadcast; int8 GEMVs (ORT dynamic quantization),
fp32 gates, bf16 convs and grouped linears.

Usage (inside ~/.cache/clearvoice/npu/iron_env.sh, from the repo root):
  python plugin/npu/dfn_npu.py        # 300 hops vs the oracle and ORT
"""
import sys
from pathlib import Path

import aie.iron as iron
import numpy as np
from aie.extras.dialects import arith
from aie.helpers.taplib import TensorAccessPattern
from aie.helpers.util import np_dtype_to_mlir_type
from aie.iron import Buffer, ExternalFunction, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import from_name
from aie.utils.config import cxx_header_path

HERE = Path(__file__).resolve().parent
N_CORES = 4
U = 512 // N_CORES                    # hidden units per core
K = 512
TILE_W = 16 * K                       # int8 weight bytes per tile
TILE = TILE_W + 512                   # + aux (48 floats for GRU tiles, 128 for lin_out)
GRU_TILES = 2 * 3 * U // 16           # x/h side x z/r/n gate x U/16 row blocks
ACT = K * 8 + 64                      # A tiles + QuantParams, 64-byte multiple
GRUS = ("enc", "erb1", "df1", "erb2", "df2", "df3")

# GRU arena layout (floats), 20 chunks of U. Chunks 0..9 are the result; the drain
# writes chunk c of core j to SB slot c at j*U floats, so slot c holds the full vector.
H_OFF = [i * U for i in range(6)]
D_OFF = 6 * U
COEF = 7 * U                          # 2 chunks: df_out groups 4j..4j+3, 64-padded
LSNR = 9 * U
PRE = 10 * U
EMB = PRE + 6 * U
SKIP = EMB + U
C_OFF = SKIP + U
HP_OFF = C_OFF + U
ARENA = HP_OFF + U
GATHER = 256 * N_CORES

# Conv cores: slot, output object and arena bytes.
CSLOT = 12288
COUT = 8192
CARENA = 27008

# X (bytes): feat_erb [3][32] and feat_spec [3][2][96] f32, frames t-2..t.
X_ERB, X_SPEC = 0, 1024
X_BYTES = X_SPEC + CSLOT
# S (bytes). Activations are bf16 [F][64].
S_GRU = 0                             # 20 slots of TILE: h0..h5, d, coef_t x2, lsnr partials
S_E = 20 * TILE                       # e0 [32][64], e1 [16], e2 [8], e3 [8]
S_C0 = S_E + 8192                     # c0 [96][64]
S_XENC = S_C0 + 16384                 # x_enc f32 [512]
S_DEC = S_XENC + 8192                 # m f32 [32], convt3 state [8][64], conv0_out state [32][64]
S_CONVP = S_DEC + 8192                # 4 x (state f32 [24][4][16], p f32 [24][16])
S_BYTES = S_CONVP + 4 * COUT + CSLOT  # slots read up to CSLOT past a region's start


# --- weights -------------------------------------------------------------------
def gru_tiles(gates, units):
    """GRU tiles for one core: [x|h] side, [z|r|n] gate, 16-row blocks of `units`."""
    tiles = []
    for side in ("w", "r"):
        for gate in ("z", "r", "h"):
            lin = gates[gate + side]
            rows = lin.wq.T[units].astype(np.int8)          # [U, K]: output rows
            scale = lin.wscale[units].astype(np.float32)
            bias = lin.b[units].astype(np.float32)
            rowsum = rows.astype(np.int32).sum(1, dtype=np.int32)
            for t in range(U // 16):
                sl = slice(16 * t, 16 * t + 16)
                w = rows[sl].reshape(2, 8, K // 8, 8).transpose(0, 2, 3, 1)  # g, kt, k, n
                aux = np.zeros(128, np.float32)
                aux[:16], aux[16:32] = scale[sl], bias[sl]
                aux[32:48] = rowsum[sl].view(np.float32)
                tiles.append(np.concatenate([w.reshape(-1).view(np.uint8), aux.view(np.uint8)]))
    return tiles


def lin_tile(w, aux=None):
    """bf16 grouped-linear weights [groups][in][out_pad] (<= 4096 values) as a tile."""
    import ml_dtypes

    data = np.zeros(TILE_W // 2, ml_dtypes.bfloat16)
    flat = w.astype(ml_dtypes.bfloat16).reshape(-1)
    data[:flat.size] = flat
    tail = np.zeros(128, np.float32)
    if aux is not None:
        tail[:aux.size] = aux
    return np.concatenate([data.view(np.uint8), tail.view(np.uint8)])


def gru_slots(o, j):
    """GRU core j's weight tiles in consumption order."""
    df_out = np.zeros((16, 32, 64), np.float32)
    df_out[:, :, :60] = o.df_out
    units = slice(U * j, U * (j + 1))
    g4 = slice(4 * j, 4 * j + 4)          # 32-wide groups in this core's units
    s = gru_tiles(o.enc_gru, units)
    s.append(lin_tile(o.enc_lin_out[g4], aux=o.lsnr.w[units, 0]))
    s.append(lin_tile(o.erb_lin_in[g4]))
    s.append(lin_tile(o.df_lin_in[2 * j]))
    s.append(lin_tile(o.df_lin_in[2 * j + 1]))
    s.append(lin_tile(o.df_skip[g4]))
    s += gru_tiles(o.erb_gru[0], units)
    s += gru_tiles(o.df_gru[0], units)
    s += gru_tiles(o.erb_gru[1], units)
    s.append(lin_tile(o.erb_lin_out[g4]))
    s += gru_tiles(o.df_gru[1], units)
    s += gru_tiles(o.df_gru[2], units)
    s.append(lin_tile(df_out[4 * j:4 * j + 2]))
    s.append(lin_tile(df_out[4 * j + 2:4 * j + 4]))
    return s


def _bf(a):
    import ml_dtypes

    return np.ascontiguousarray(a, np.float32).astype(ml_dtypes.bfloat16)


def cslot(*parts):
    """A conv-core slot from (byte offset, array) parts."""
    buf = np.zeros(CSLOT, np.uint8)
    for off, a in parts:
        b = np.ascontiguousarray(a).view(np.uint8).reshape(-1)
        buf[off:off + b.size] = b
    return buf


def dwpw(dw, pw):
    """[depthwise or transposed taps [k][64] @0][pointwise [in][out] @768][bias f32 @8960]."""
    w, b = pw
    return cslot((0, _bf(dw[:, 0].reshape(64, -1).T)), (768, _bf(w[:, :, 0, 0].T)),
                 (768 + 8192, b.astype(np.float32)))


def skipw(wb):
    """A decoder 1x1 depthwise skip: w bf16 [64], b f32 [64] (384 bytes)."""
    w, b = wb
    return np.concatenate([_bf(w[:, 0, 0, 0]).view(np.uint8), b.astype(np.float32).view(np.uint8)])


def conv_slots(o):
    """Weight slots of the conv cores, each in its consumption order."""
    w0, b0 = o.erb_conv0
    erb_enc = [cslot((0, _bf(w0[:, 0].reshape(64, 9).T)), (1152, b0))]
    erb_enc += [dwpw(dw, pw) for dw, pw in (o.erb_conv1, o.erb_conv2, o.erb_conv3)]
    dw0, (pw0, pb0) = o.df_conv0
    df_enc0 = [cslot((0, _bf(dw0[:, 0].reshape(64, 9).T)), (1152, _bf(pw0[:, :, 0, 0].T)),
                     (1152 + 8192, pb0))]
    dw1, (pw1, pb1) = o.df_conv1
    df_enc1 = [cslot((0, _bf(dw1[:, 0].reshape(64, 6).T))),
               cslot((0, _bf(pw1[:, :, 0, 0].T)), (8192, pb1))]
    df_enc1 += [cslot((0, _bf(o.df_fc_emb[g]))) for g in range(16)]
    df_enc1 += [cslot((0, _bf(o.enc_lin_in[a:b]))) for a, b in ((0, 6), (6, 12), (12, 16))]
    w, (w2, b2) = o.df_convp
    wt = np.zeros((64, 96), np.float32)   # lane 16j+o: output o's tap 4-j, own group's inputs
    for oc in range(10):
        g = oc // 5
        for j in range(5):
            wt[32 * g:32 * g + 32, 16 * j + oc] = w[oc, :, 4 - j, 0]
    w2t = np.zeros((10, 32), np.float32)
    w2t[:, :10] = w2[:, :, 0, 0].T
    b2p = np.zeros(32, np.float32)
    b2p[:10] = b2
    convp = [cslot((0, _bf(wt))), cslot((0, _bf(w2t)), (1024, b2p))]
    wo, bo = o.conv0_out
    skips = np.concatenate([skipw(o.conv3p), skipw(o.conv2p), skipw(o.conv1p), skipw(o.conv0p)])
    erb_dec = [cslot((0, skips), (1536, _bf(wo[0].transpose(1, 2, 0))), (2304, bo.astype(np.float32)))]
    erb_dec += [dwpw(*o.convt3), dwpw(*o.convt2), dwpw(*o.convt1)]
    return {"erb_enc": erb_enc, "df_enc0": df_enc0, "df_enc1": df_enc1, "convp": convp,
            "erb_dec": erb_dec}


# --- streams -------------------------------------------------------------------
# Each core's input stream: ("w", 0) is its next weight slot; ("x"|"sa"|"sb", offset)
# a slot read from that buffer.
W_ = ("w", 0)


def gru_stream():
    s = [("sb", S_XENC), ("sa", S_GRU)] + [W_] * (GRU_TILES + 5)
    for i, extra in ((1, 0), (2, 0), (3, 1), (4, 0), (5, 2)):
        s += [("sa", S_GRU + i * TILE)] + [W_] * (GRU_TILES + extra)
    return s


STREAMS = {
    "erb_enc": [("x", X_ERB), ("sa", S_E)] + [W_] * 4,
    "df_enc0": [("x", X_SPEC), W_],
    "df_enc1": [W_, ("sa", S_C0), ("sb", S_C0)] + [W_] * 17 + [("sb", S_E + 7168)] + [W_] * 3,
    "convp": [W_, W_] + [e for q in range(4)
                         for e in (("sa", S_CONVP + COUT * q), ("sb", S_C0 + 3072 * q))],
    "erb_dec": [W_, ("sb", S_E), ("sa", S_DEC + 128), ("sb", S_GRU + 6 * TILE)] + [W_] * 3,
    **{f"gru{j}": gru_stream() for j in range(N_CORES)},
}
CORES = list(STREAMS)
PHASES = [["erb_enc", "df_enc0"], ["df_enc1", "convp"], [f"gru{j}" for j in range(N_CORES)],
          ["erb_dec"]]
# Output drains into SB: (byte offset, sizes, strides).
DRAINS = {
    "erb_enc": (S_E, [COUT], [1]), "df_enc0": (S_C0, [2 * COUT], [1]),
    "df_enc1": (S_XENC, [COUT], [1]), "convp": (S_CONVP, [4 * COUT], [1]),
    "erb_dec": (S_DEC, [COUT], [1]),
    **{f"gru{j}": (S_GRU + 4 * U * j, [20, 4 * U], [TILE, 1]) for j in range(N_CORES)},
}


def slot_bytes(core):
    return TILE if core.startswith("gru") else CSLOT


def _w_offsets():
    offs, off = {}, 0
    for core in CORES:
        offs[core] = off
        off += sum(e is W_ for e in STREAMS[core]) * slot_bytes(core)
    return offs, off


W_OFF, W_BYTES = _w_offsets()


def pack_weights(oracle):
    """W: every core's weight slots, core by core in CORES order."""
    slots = conv_slots(oracle) | {f"gru{j}": gru_slots(oracle, j) for j in range(N_CORES)}
    for core in CORES:
        assert len(slots[core]) == sum(e is W_ for e in STREAMS[core]), core
        assert all(s.size == slot_bytes(core) for s in slots[core]), core
    return np.concatenate([s for core in CORES for s in slots[core]]).view(np.int8)


def stream_fills(core):
    """The core's stream as [buffer, byte offset, bytes] fills, weight runs merged."""
    n = slot_bytes(core)
    fills, w = [], W_OFF[core]
    for buf, off in STREAMS[core]:
        if buf == "w":
            if fills and fills[-1][0] == "w" and fills[-1][1] + fills[-1][2] == w:
                fills[-1][2] += n
            else:
                fills.append(["w", w, n])
            w += n
        else:
            fills.append([buf, off, n])
    return fills


# --- design --------------------------------------------------------------------
def gru_kernels():
    f = lambda n: np.ndarray[(n,), np.dtype[np.float32]]  # noqa: E731
    act_ty = np.ndarray[(ACT,), np.dtype[np.uint8]]
    tile_ty = np.ndarray[(TILE,), np.dtype[np.int8]]
    i32 = np.int32
    quant_g = ExternalFunction(
        "quant_g", source_file=str(HERE / "kernels/gru.cc"),
        arg_types=[f(GATHER), i32, i32, i32, act_ty],
        compile_flags=[f"-DUNITS={U}"],
        include_dirs=[cxx_header_path(), str(Path(cxx_header_path()) / "aie_kernels/common"), str(HERE / "kernels")],
    )
    obj = quant_g.object_file
    return {
        "quant_g": quant_g,
        "quant_t": obj.bind("quant_t", [tile_ty, i32, i32, i32, act_ty]),
        "from_slot": obj.bind("from_slot", [tile_ty, i32, f(ARENA), i32, i32]),
        "tile": obj.bind("gru_tile", [act_ty, act_ty, tile_ty, f(ARENA), i32, i32]),
        "gates": obj.bind("gru_gates", [f(ARENA), i32, i32, i32]),
        "glin": obj.bind("glin", [f(ARENA), i32, tile_ty, i32, i32, i32, i32, i32]),
        "vadd": obj.bind("vadd", [f(ARENA), i32, i32, i32, i32]),
        "slice": obj.bind("to_slice", [f(ARENA), i32, f(256), i32, i32]),
        "dot": obj.bind("dot_aux", [f(ARENA), i32, tile_ty, i32]),
    }

def conv_kernels():
    slot = np.ndarray[(CSLOT,), np.dtype[np.int8]]
    arena = np.ndarray[(CARENA,), np.dtype[np.uint8]]
    out = np.ndarray[(COUT,), np.dtype[np.int8]]
    i = np.int32
    s2a = ExternalFunction(
        "s2a", source_file=str(HERE / "kernels/conv.cc"), arg_types=[slot, i, arena, i, i],
        include_dirs=[cxx_header_path(), str(Path(cxx_header_path()) / "aie_kernels/common"), str(HERE / "kernels")],
    )
    sig = {
        "a2o": [arena, i, out, i, i],
        "s2b": [slot, i, arena, i, i, i, i],
        "conv_in": [slot, i, i, arena, i, i, i, i],
        "dw_a": [slot, arena, i, i, i, i, i],
        "dw_s": [slot, arena, i, i, i, i, i],
        "pw_a": [slot, i, arena, i, i, i, i, i],
        "pw_o": [slot, i, arena, i, i, out, i],
        "convt": [slot, arena, i, i, i],
        "outconv": [arena, i, i, i, i, out, i],
        "flin": [slot, arena, i, i, i, i, i, i],
        "flin_o": [slot, arena, i, i, i, i, out, i, i],
        "addb_s": [slot, arena, i, i, i],
        "convp": [slot, arena, i, i, i, i, out],
    }
    return {"s2a": s2a} | {name: s2a.object_file.bind(name, types) for name, types in sig.items()}


# Conv core bodies: (input slots, output objects, arena, kernels). Arena offsets in bytes.
def erb_enc(i_h, o_h, a, k):
    XB, PREV, E, TMP = 0, 256, 7424, 15616              # PREV/E: e0 @0, e1 @4096, e2 @6144, e3 @7168
    s = i_h.acquire(1); k["s2b"](s, 0, a, XB, 96, -1, -1); i_h.release(1)
    s = i_h.acquire(1); k["s2a"](s, 0, a, PREV, 7168); i_h.release(1)
    s = i_h.acquire(1); k["conv_in"](s, 0, 1152, a, XB, 1, 32, E); i_h.release(1)
    for nf, st, src, dst in ((32, 2, 0, 4096), (16, 2, 4096, 6144), (8, 1, 6144, 7168)):
        s = i_h.acquire(1)
        k["dw_a"](s, a, PREV + src, E + src, nf, st, TMP)
        k["pw_a"](s, 768, a, TMP, (nf - 1) // st + 1, E + dst, -1, -1)
        i_h.release(1)
    o = o_h.acquire(1); k["a2o"](a, E, o, 0, 8192); o_h.release(1)


def df_enc0(i_h, o_h, a, k):
    XB, TMP = 0, 1152
    s = i_h.acquire(1); k["s2b"](s, 0, a, XB, 576, -1, -1); i_h.release(1)
    s = i_h.acquire(1)
    k["conv_in"](s, 0, -1, a, XB, 2, 96, TMP)
    for f0, nf in ((0, 64), (64, 32)):                  # c0 [96][64] over two output objects
        o = o_h.acquire(1); k["pw_o"](s, 1152, a, TMP + 128 * f0, nf, o, 0); o_h.release(1)
    i_h.release(1)


def df_enc1(i_h, o_h, a, k):
    DWW, PREV, TMP = 0, 768, 13056
    C1, CEMB, EMB = 768, 6912, 8960                     # over PREV once the dw is done
    s = i_h.acquire(1); k["s2a"](s, 0, a, DWW, 768); i_h.release(1)
    s = i_h.acquire(1); k["s2a"](s, 0, a, PREV, 12288); i_h.release(1)
    s = i_h.acquire(1); k["dw_s"](s, a, DWW, PREV, 96, 2, TMP); i_h.release(1)
    s = i_h.acquire(1); k["pw_a"](s, 0, a, TMP, 48, C1, -1, -1); i_h.release(1)
    for g in range(16):                                 # df_fc_emb, one group per slot
        s = i_h.acquire(1); k["flin"](s, a, C1 + 384 * g, 1, 192, 32, CEMB + 128 * g, 1); i_h.release(1)
    s = i_h.acquire(1); k["addb_s"](s, a, CEMB, EMB, 512); i_h.release(1)   # emb = e3 + cemb
    o = o_h.acquire(1)
    for g0, ng in ((0, 6), (6, 6), (12, 4)):            # x_enc = relu(enc lin_in(emb))
        s = i_h.acquire(1); k["flin_o"](s, a, EMB + 64 * g0, ng, 32, 32, o, 128 * g0, 1); i_h.release(1)
    o_h.release(1)


def convp(i_h, o_h, a, k):
    WT, W2, ST = 0, 12288, 13440
    s = i_h.acquire(1); k["s2a"](s, 0, a, WT, 12288); i_h.release(1)
    s = i_h.acquire(1); k["s2a"](s, 0, a, W2, 1152); i_h.release(1)
    for _ in range(4):                                  # 24 frequencies each: state, c0
        s = i_h.acquire(1); k["s2a"](s, 0, a, ST, 6144); i_h.release(1)
        s = i_h.acquire(1)
        o = o_h.acquire(1)
        k["convp"](s, a, WT, W2, ST, 24, o)
        i_h.release(1)
        o_h.release(1)


def erb_dec(i_h, o_h, a, k):
    SKW, E, ST, D0, D13, D2, TMP = 0, 2432, 10624, 15744, 16768, 20864, 22912
    s = i_h.acquire(1); k["s2a"](s, 0, a, SKW, 2368); i_h.release(1)  # skips, conv0_out
    s = i_h.acquire(1); k["s2a"](s, 0, a, E, 8192); i_h.release(1)
    s = i_h.acquire(1); k["s2a"](s, 0, a, ST, 5120); i_h.release(1)   # convt3, conv0_out state
    s = i_h.acquire(1); k["s2b"](s, 0, a, D0, 512, SKW, E + 7168); i_h.release(1)  # d + conv3p(e3)
    s = i_h.acquire(1)                                  # convt3, + conv2p(e2)
    k["dw_a"](s, a, ST, D0, 8, 1, TMP)
    k["pw_a"](s, 768, a, TMP, 8, D13, SKW + 384, E + 6144)
    i_h.release(1)
    s = i_h.acquire(1)                                  # convt2, + conv1p(e1)
    k["convt"](s, a, D13, 8, TMP)
    k["pw_a"](s, 768, a, TMP, 16, D2, SKW + 768, E + 4096)
    i_h.release(1)
    s = i_h.acquire(1)                                  # convt1, + conv0p(e0)
    k["convt"](s, a, D2, 16, TMP)
    k["pw_a"](s, 768, a, TMP, 32, D13, SKW + 1152, E)
    i_h.release(1)
    o = o_h.acquire(1)                                  # [m][convt3 state][conv0_out state]
    k["outconv"](a, ST + 1024, D13, SKW + 1536, SKW + 2304, o, 0)
    k["a2o"](a, D0, o, 128, 1024)
    k["a2o"](a, D13, o, 1152, 4096)
    o_h.release(1)


CONV_BODIES = {"erb_enc": erb_enc, "df_enc0": df_enc0, "df_enc1": df_enc1, "convp": convp,
               "erb_dec": erb_dec}


@iron.jit
def dfn_hop(X: In, W: In, SA: In, SB: Out):
    f = lambda n: np.ndarray[(n,), np.dtype[np.float32]]  # noqa: E731
    b = lambda n: np.ndarray[(n,), np.dtype[np.int8]]  # noqa: E731
    tile_ty = b(TILE)
    act_ty = np.ndarray[(ACT,), np.dtype[np.uint8]]
    k = gru_kernels()
    n_cores = N_CORES

    of_w = [ObjectFifo(tile_ty, name=f"w{j}", depth=2) for j in range(n_cores)]
    of_r = [ObjectFifo(f(ARENA), name=f"r{j}", depth=1) for j in range(n_cores)]
    of_g = ObjectFifo(f(GATHER), name="gather", depth=1)
    slices = of_g.prod().join([256 * j for j in range(n_cores)], obj_types=[f(256)] * n_cores,
                              names=[f"gs{j}" for j in range(n_cores)])

    def core(w_h, g_h, gs_h, r_h, act_x, act_h, k_quant_g, k_quant_t, k_from_slot, k_tile,
             k_gates, k_glin, k_vadd, k_slice, k_dot, j):
        r = r_h.acquire(1)

        def gru_step(quant_x, h_index):
            hp = w_h.acquire(1)                                         # previous state slot
            k_quant_t(hp, 0, K, K, act_h)
            k_from_slot(hp, U * j, r, HP_OFF, U)
            w_h.release(1)
            quant_x()
            for i in range_(GRU_TILES):
                w = w_h.acquire(1)
                k_tile(act_x, act_h, w, r, PRE, arith.index_cast(i, to=np_dtype_to_mlir_type(np.int32)))
                w_h.release(1)
            k_gates(r, PRE, HP_OFF, H_OFF[h_index])

        def lin(x, groups, n_in, out_pad, y, act):
            w = w_h.acquire(1)
            k_glin(r, x, w, groups, n_in, out_pad, y, act)
            w_h.release(1)

        xe = w_h.acquire(1)                                             # x_enc slot
        k_quant_t(xe, 0, K, K, act_x)
        w_h.release(1)
        gru_step(lambda: None, 0)                                       # encoder GRU
        w = w_h.acquire(1)                                              # lin_out + lsnr
        k_glin(r, H_OFF[0], w, 4, 32, 32, EMB, 1)
        k_dot(r, EMB, w, LSNR)
        w_h.release(1)
        lin(EMB, 4, 32, 32, PRE, 1)                                     # erb lin_in -> x_erb1
        lin(EMB, 1, 64, 64, PRE + U, 1)                                 # df lin_in, group 2j
        lin(EMB + 64, 1, 64, 64, PRE + U + 64, 1)                       # df lin_in, group 2j+1
        lin(EMB, 4, 32, 32, SKIP, 0)                                    # df skip
        gs = gs_h.acquire(1)
        k_slice(r, PRE, gs, 0, 2 * U)
        gs_h.release(1)

        g = g_h.acquire(1)                                              # [x_erb1 | x_df1]
        gru_step(lambda: k_quant_g(g, 0, U, 256, act_x), 1)             # erb GRU 1
        gru_step(lambda: k_quant_g(g, U, U, 256, act_x), 2)             # df GRU 1
        g_h.release(1)
        gs = gs_h.acquire(1)
        k_slice(r, H_OFF[1], gs, 0, U)
        k_slice(r, H_OFF[2], gs, U, U)
        gs_h.release(1)

        g = g_h.acquire(1)                                              # [h_erb1 | h_df1]
        gru_step(lambda: k_quant_g(g, 0, U, 256, act_x), 3)             # erb GRU 2
        lin(H_OFF[3], 4, 32, 32, D_OFF, 1)                              # erb lin_out -> d
        gru_step(lambda: k_quant_g(g, U, U, 256, act_x), 4)             # df GRU 2
        g_h.release(1)
        gs = gs_h.acquire(1)
        k_slice(r, H_OFF[4], gs, 0, U)
        k_slice(r, H_OFF[4], gs, U, U)
        gs_h.release(1)

        g = g_h.acquire(1)                                              # [h_df2 | h_df2]
        gru_step(lambda: k_quant_g(g, 0, U, 256, act_x), 5)             # df GRU 3
        g_h.release(1)
        k_vadd(r, H_OFF[5], SKIP, C_OFF, U)                             # c = h_df3 + skip
        lin(C_OFF, 2, 32, 64, COEF, 2)                                  # tanh(df_out)
        lin(C_OFF + 64, 2, 32, 64, COEF + 128, 2)
        r_h.release(1)

    workers = [
        Worker(core, [
            of_w[j].cons(), of_g.cons(), slices[j].prod(), of_r[j].prod(),
            Buffer(act_ty, name=f"act_x{j}"), Buffer(act_ty, name=f"act_h{j}"),
            k["quant_g"], k["quant_t"], k["from_slot"], k["tile"], k["gates"], k["glin"],
            k["vadd"], k["slice"], k["dot"], j,
        ], stack_size=2048)
        for j in range(n_cores)
    ]
    ins = {f"gru{j}": of_w[j] for j in range(n_cores)}
    outs = {f"gru{j}": of_r[j] for j in range(n_cores)}

    kc = conv_kernels()
    names = list(kc)

    def conv_worker(body):
        def core_fn(i_h, o_h, a, *ks):
            body(i_h, o_h, a, dict(zip(names, ks)))
        return core_fn

    for c, body in CONV_BODIES.items():
        ins[c] = ObjectFifo(b(CSLOT), name=f"in_{c}", depth=2)
        outs[c] = ObjectFifo(b(COUT), name=f"out_{c}", depth=1)
        workers.append(Worker(conv_worker(body), [
            ins[c].cons(), outs[c].prod(), Buffer(np.ndarray[(CARENA,), np.dtype[np.uint8]], name=f"arena_{c}"),
            *kc.values(),
        ], stack_size=2048))

    def sequence(x, w, sa, sb, in_hs, out_hs):
        bufs = {"x": (x, X_BYTES), "w": (w, W_BYTES), "sa": (sa, S_BYTES), "sb": (sb, S_BYTES)}
        in_h, out_h = dict(zip(CORES, in_hs)), dict(zip(CORES, out_hs))
        for phase in PHASES:
            # A phase's drains must land in SB before the next phase reads it (the
            # sequence's implicit group would defer every await to the end), and its fills
            # are awaited too, so the next phase never reprograms a BD still in flight.
            tg = TaskGroup()
            # Round-robin across cores: a shim channel queues few tasks, and the command
            # processor blocks on a full queue, so one core's whole stream first would stall
            # the others' (and anything waiting on them).
            fills = {c: stream_fills(c) for c in phase}
            for i in range(max(map(len, fills.values()))):
                for c in phase:
                    if i < len(fills[c]):
                        buf, off, n = fills[c][i]
                        data, size = bufs[buf]
                        in_h[c].fill(data, TensorAccessPattern((size,), off, [n], [1]), wait=True,
                                     group=tg)
            for c in phase:
                off, sizes, strides = DRAINS[c]
                out_h[c].drain(sb, TensorAccessPattern((S_BYTES,), off, sizes, strides), wait=True,
                               group=tg)
            tg.finish()

    rt = Runtime(sequence, [
        b(X_BYTES), b(W_BYTES), b(S_BYTES), b(S_BYTES),
        [ins[c].prod() for c in CORES], [outs[c].cons() for c in CORES],
    ])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


# --- host ----------------------------------------------------------------------
class NpuHop:
    """Host side of dfn_hop: feature history in X, SA/SB swapped every hop."""

    def __init__(self, oracle):
        self.x = iron.zeros(X_BYTES, dtype=np.int8, device="npu")
        self.w = iron.tensor(pack_weights(oracle), dtype=np.int8, device="npu")
        self.sa = iron.zeros(S_BYTES, dtype=np.int8, device="npu")
        self.sb = iron.zeros(S_BYTES, dtype=np.int8, device="npu")
        self.erb = np.zeros((3, 32), np.float32)
        self.spec = np.zeros((3, 2, 96), np.float32)
        self.lsnr_b = float(oracle.lsnr.b[0])

    def __call__(self, feat_erb, feat_spec):
        """feat_erb [32], feat_spec [2, 96] -> lsnr, m [32], coefs [96, 10]."""
        self.erb = np.roll(self.erb, -1, 0)
        self.erb[2] = feat_erb
        self.spec = np.roll(self.spec, -1, 0)
        self.spec[2] = feat_spec
        x = np.zeros(X_BYTES, np.uint8)
        x[X_ERB:X_ERB + self.erb.nbytes] = self.erb.view(np.uint8).reshape(-1)
        x[X_SPEC:X_SPEC + self.spec.nbytes] = self.spec.view(np.uint8).reshape(-1)
        self.x[:] = x.view(np.int8)
        dfn_hop(self.x, self.w, self.sa, self.sb)
        out = unpack(self.sb.numpy().view(np.uint8), self.lsnr_b)
        self.sa, self.sb = self.sb, self.sa
        return out


def unpack(s, lsnr_b):
    """SB -> lsnr (dB), m [32], coefs [96, 10]."""
    slot = lambda i: s[S_GRU + i * TILE:S_GRU + i * TILE + 2048].view(np.float32)  # noqa: E731
    lsnr = 1 / (1 + np.exp(-(slot(9)[::U].sum() + lsnr_b))) * 50 - 15
    coef_t = np.concatenate([slot(7).reshape(N_CORES, U), slot(8).reshape(N_CORES, U)], 1)
    coef_t = coef_t.reshape(N_CORES, 4, 64)[:, :, :60].reshape(96, 10)
    m = s[S_DEC:S_DEC + 128].view(np.float32)
    p = np.concatenate([s[S_CONVP + q * COUT + 6144:S_CONVP + q * COUT + 7680].view(np.float32)
                        for q in range(4)]).reshape(96, 16)[:, :10]
    return np.float32(lsnr), m.copy(), coef_t + p


def export(out_dir):
    """Write dfn3_ll_npu.{xclbin,insts,weights} and dfn_npu_layout.h (the host shim's).

    BUILD_ID hashes the three artifacts; it ends the weights file and is compiled into
    the shim, which refuses artifacts from any other export.
    """
    import hashlib

    sys.path.insert(0, str(HERE.parents[1]))
    from plugin.npu.dfn_oracle import Oracle

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    iron.set_current_device(from_name("npu2", n_cols=None))
    xclbin, insts = out / "dfn3_ll_npu.xclbin", out / "dfn3_ll_npu.insts"
    dfn_hop.specialize().compile(xclbin_path=str(xclbin), inst_path=str(insts))
    oracle = Oracle("int8", "fp32", "bf16")
    weights = pack_weights(oracle).tobytes()
    build_id = hashlib.sha256(xclbin.read_bytes() + insts.read_bytes() + weights).hexdigest()[:32]
    (out / "dfn3_ll_npu.weights").write_bytes(weights + build_id.encode())
    consts = {
        "NB_ERB": 32, "NB_DF": 96, "N_CORES": N_CORES, "U": U, "TILE": TILE, "COUT": COUT,
        "X_ERB": X_ERB, "X_SPEC": X_SPEC, "X_BYTES": X_BYTES, "W_BYTES": W_BYTES,
        "S_BYTES": S_BYTES, "S_GRU": S_GRU, "S_DEC": S_DEC, "S_CONVP": S_CONVP,
        "CONVP_P": 6144, "S_OUT_BEGIN": S_GRU + 7 * TILE, "S_OUT_END": S_CONVP + 4 * COUT,
    }
    lines = ["// Generated by plugin/npu/dfn_npu.py --export; matches dfn3_ll_npu.xclbin.",
             "#pragma once", "#include <cstddef>"]
    lines += [f"constexpr size_t {k} = {v};" for k, v in consts.items()]
    lines.append(f"constexpr float LSNR_BIAS = {float(oracle.lsnr.b[0])!r}f;")
    lines.append(f'constexpr char BUILD_ID[] = "{build_id}";')
    (out / "dfn_npu_layout.h").write_text("\n".join(lines) + "\n")


# Quality gate vs ORT fp32: the shipped int8 graph's errors (3.74 dB, 0.0049, 0.00045,
# 0.036 on this signal) with headroom for the bf16 convs; stage flips may exceed the int8
# graph's by at most FLIP_MARGIN at every threshold set.
LIMITS = {"lsnr_max_abs_db": 4.0, "m_max_abs": 0.01, "m_rms": 0.002, "coefs_relative_rms": 0.05}
FLIP_MARGIN = 0.01
THRESHOLD_SETS = {"defaults": (-15.0, 35.0, 35.0), "df at 20 dB": (-15.0, 35.0, 20.0),
                  "erb at 10, df at 5 dB": (-15.0, 10.0, 5.0)}


def main():
    if sys.argv[1:2] == ["--export"]:
        export(sys.argv[2])
        return
    sys.path.insert(0, str(HERE.parents[1]))
    from plugin.npu.dfn_oracle import FP32, INT8, Oracle
    from plugin.tools.dfn_export import (STAGES, feat_sequence, graph_info, quantization_metrics,
                                         run_sequence, stage_sessions)

    iron.set_current_device(from_name("npu2", n_cols=None))
    frames = 300
    features = feat_sequence(frames)
    oracle = Oracle("int8", "fp32", "bf16")
    npu = NpuHop(oracle)
    worst = {}
    got = {"lsnr": [], "m": [], "coefs": []}
    for t in range(frames):
        fe, fs = features["feat_erb"][0, 0, t], features["feat_spec"][0, :, t]
        ref = oracle.hop(fe, fs)
        # The device's lsnr dot is fp32 (512 weights); the oracle's is int8.
        emb = oracle.trace["emb"]
        ref["lsnr"] = 1 / (1 + np.exp(-(emb @ oracle.lsnr.w[:, 0] + oracle.lsnr.b[0]))) * 50 - 15
        lsnr, m, coefs = npu(fe, fs)
        for name, a in (("lsnr", lsnr), ("m", m), ("coefs", coefs)):
            if not np.all(np.isfinite(a)):
                sys.exit(f"FAIL: hop {t}: non-finite {name} from the NPU")
            got[name].append(a)
            worst[name] = max(worst.get(name, 0.0), float(np.abs(a - ref[name].reshape(np.shape(a))).max()))
        if t in (0, 1, 2, 5, 10, 100, 299):
            print(f"hop {t}: " + "  ".join(f"{k} {v:.2e}" for k, v in worst.items()), flush=True)
    print(f"max |npu - oracle| over {frames} hops:", {k: f"{v:.3e}" for k, v in worst.items()})

    npu_out = {"enc": {"lsnr": np.array(got["lsnr"]).reshape(1, -1, 1)},
               "erb_dec": {"m": np.array(got["m"]).reshape(1, 1, -1, 32)},
               "df_dec": {"coefs": np.array(got["coefs"]).reshape(1, -1, 96, 10)}}
    ref = {}
    for name, paths in (("ort-fp32", FP32), ("ort-int8", INT8)):
        states = {s: graph_info(paths[s])[1] for s in STAGES}
        ref[name] = run_sequence(stage_sessions(paths), states, features, frames)
    fp32_lsnr = ref["ort-fp32"]["enc"]["lsnr"]
    print(f"fp32 lsnr range on this signal: {fp32_lsnr.min():.1f} .. {fp32_lsnr.max():.1f} dB")
    print("quality vs ort-fp32 (lsnr dB max, m max/rms, coefs rel rms):")
    q = {label: quantization_metrics(ref["ort-fp32"], r)
         for label, r in (("ort-int8", ref["ort-int8"]), ("npu", npu_out))}
    for label, m in q.items():
        print(f"  {label:<10} {m['lsnr_max_abs_db']:.3f}  {m['m_max_abs']:.5f}/{m['m_rms']:.6f}"
              f"  {m['coefs_relative_rms']:.4f}")
    failures = [f"{k} {q['npu'][k]:.4g} > {limit}" for k, limit in LIMITS.items() if q["npu"][k] > limit]
    print("stage flips vs ort-fp32 (int8 graph / npu):")
    for label, thresholds in THRESHOLD_SETS.items():
        flips = {name: quantization_metrics(ref["ort-fp32"], r, thresholds)["apply_stages_flip_fraction"]
                 for name, r in (("ort-int8", ref["ort-int8"]), ("npu", npu_out))}
        print(f"  {label:<22} {flips['ort-int8']:.3f} / {flips['npu']:.3f}")
        if flips["npu"] > flips["ort-int8"] + FLIP_MARGIN:
            failures.append(f"flips at {label} {flips['npu']:.3f} > int8 {flips['ort-int8']:.3f} + {FLIP_MARGIN}")
    if failures:
        sys.exit("FAIL: " + "; ".join(failures))
    print("PASS")


if __name__ == "__main__":
    main()
