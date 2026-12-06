"""DeepFilterNet3-LL single-hop reference in numpy, with switchable arithmetic.

The NPU port's oracle. Weights come from the shipped fp32 graphs (BatchNorm
folded, GRUs as MatMuls) and int8 graphs (per-channel int8 GRU/linear weights);
the hop is written out layer by layer so each layer's arithmetic can be chosen:

  gemv="fp32"   float32 matmuls (parity with the fp32 graphs)
  gemv="int8"   ORT dynamic quantization: uint8 activations per call, int8
                weights per channel, int32 accumulation (parity with int8 graphs)
  act="fp32"    float32 sigmoid/tanh
  act="bf16"    sigmoid/tanh with bf16 inputs and outputs
  conv="bf16"   convs and grouped linears on bf16 operands, fp32 accumulation
  conv="int8"   convs and grouped linears on uint8 per-tensor dynamic activations
                and int8 per-output-channel weights

Usage: ~/.cache/clearvoice/gpu-venv/bin/python -s plugin/npu/dfn_oracle.py
"""
import sys
from pathlib import Path

import ml_dtypes
import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from plugin.tools.dfn_export import (  # noqa: E402
    MAIN_OUTPUTS,
    STAGES,
    graph_info,
    feat_sequence,
    quantization_metrics,
    run_sequence,
    stage_sessions,
)

FP32 = {stage: ROOT / f"plugin/models/dfn3_ll_fp32_{stage}.onnx" for stage in STAGES}
INT8 = {stage: ROOT / f"plugin/models/dfn3_ll_int8_{stage}.onnx" for stage in STAGES}
H = 512


class Graph:
    """Initializers of one graph, looked up by the node that produces an output."""

    def __init__(self, path):
        model = onnx.load(path)
        self.init = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
        self.by_output = {o: n for n in model.graph.node for o in n.output}

    def node_inputs(self, output):
        node = self.by_output[output]
        return [self.init.get(name) for name in node.input]

    def conv(self, output):
        _, w, *b = self.node_inputs(output)
        return w.astype(np.float32), (b[0].astype(np.float32) if b and b[0] is not None else None)

    def einsum(self, output):
        return self.node_inputs(output)[1].astype(np.float32)


def dyn_quant(x):
    """onnx DynamicQuantizeLinear: uint8, asymmetric, per tensor."""
    lo = min(np.float32(0), x.min())
    hi = max(np.float32(0), x.max())
    scale = np.float32((hi - lo) / np.float32(255))
    if scale == 0:
        return np.zeros_like(x, np.uint8), np.float32(1), np.uint8(0)
    zp = np.uint8(np.clip(np.rint(-lo / scale), 0, 255))
    q = np.clip(np.rint(x / scale) + zp, 0, 255).astype(np.uint8)
    return q, scale, zp


class Linear:
    """y = x @ W + b with W [in, out], fp32 or int8 per output channel."""

    def __init__(self, w, b, wq=None, wscale=None):
        self.w, self.b, self.wq, self.wscale = w, b, wq, wscale

    def __call__(self, x, mode):
        if mode == "int8":
            q, s, zp = dyn_quant(x)
            acc = (q.astype(np.int32) - np.int32(zp)) @ self.wq.astype(np.int32)
            y = acc.astype(np.float32) * (s * self.wscale)
        else:
            y = x @ self.w
        return y if self.b is None else y + self.b


def gru_weights(fp, q, prefix):
    gates = {}
    for gate in ("z", "r", "h"):
        for kind in ("w", "r"):
            name = f"{prefix}_step_{gate}_{kind}"
            gates[gate + kind] = Linear(
                fp.init[name], fp.init[name + "b"],
                q.init[name + "_quantized"], q.init[name + "_scale"],
            )
            if np.any(q.init[name + "_zero_point"]):
                raise RuntimeError(f"{name}: asymmetric weight quantization is not handled")
    return gates


class Oracle:
    def __init__(self, gemv="fp32", act="fp32", conv="fp32"):
        self.gemv, self.act, self.conv = gemv, act, conv
        enc, erb, df = (Graph(FP32[s]) for s in STAGES)
        qenc, qerb, qdf = (Graph(INT8[s]) for s in STAGES)

        c = enc.conv
        self.erb_conv0 = c("/erb_conv0/1/Conv_output_0")
        self.erb_conv1 = (c("/erb_conv1/1/Conv_output_0")[0], c("/erb_conv1/2/Conv_output_0"))
        self.erb_conv2 = (c("/erb_conv2/Conv_output_0")[0], c("/erb_conv2/Conv_1_output_0"))
        self.erb_conv3 = (c("/erb_conv3/1/Conv_output_0")[0], c("/erb_conv3/2/Conv_output_0"))
        self.df_conv0 = (c("/df_conv0/1/Conv_output_0")[0], c("/df_conv0/2/Conv_output_0"))
        self.df_conv1 = (c("/df_conv1/Conv_output_0")[0], c("/df_conv1/Conv_1_output_0"))
        self.df_fc_emb = enc.einsum("/df_fc_emb/0/Einsum_output_0")
        self.enc_lin_in = enc.einsum("/emb_gru/linear_in/0/Einsum_output_0")
        self.enc_lin_out = enc.einsum("/emb_gru/linear_out/Einsum_output_0")
        self.enc_gru = gru_weights(enc, qenc, "emb_gru_GRU")
        lsnr_w = enc.node_inputs("/lsnr_fc/0/MatMul_output_0")[1]
        lsnr_b = enc.init["lsnr_fc.0.bias"]
        self.lsnr = Linear(lsnr_w, lsnr_b, qenc.init["onnx::MatMul_450_quantized"],
                           qenc.init["onnx::MatMul_450_scale"])

        c = erb.conv
        self.erb_lin_in = erb.einsum("/emb_gru/linear_in/Einsum_output_0")
        self.erb_lin_out = erb.einsum("/emb_gru/linear_out/Einsum_output_0")
        self.erb_gru = [gru_weights(erb, qerb, p) for p in ("emb_gru_GRU", "emb_gru_GRU_1")]
        self.conv3p = c("/conv3p/0/Conv_output_0")
        self.convt3 = (c("/convt3/Conv_output_0")[0], c("/convt3/Conv_1_output_0"))
        self.conv2p = c("/conv2p/Conv_output_0")
        self.convt2 = (c("/convt2/0/ConvTranspose_output_0")[0], c("/convt2/1/Conv_output_0"))
        self.conv1p = c("/conv1p/Conv_output_0")
        self.convt1 = (c("/convt1/ConvTranspose_output_0")[0], c("/convt1/Conv_output_0"))
        self.conv0p = c("/conv0p/Conv_output_0")
        self.conv0_out = c("/conv0_out/1/Conv_output_0")

        c = df.conv
        self.df_lin_in = df.einsum("/df_gru/linear_in/linear_in.0/Einsum_output_0")
        self.df_gru = [gru_weights(df, qdf, p) for p in
                       ("df_gru_gru_GRU", "df_gru_gru_GRU_1", "df_gru_gru_GRU_2")]
        self.df_skip = df.einsum("/df_skip/Einsum_output_0")
        self.df_convp = (c("/df_convp/df_convp.1/Conv_output_0")[0],
                         c("/df_convp/df_convp.2/Conv_output_0"))
        a_w = df.node_inputs("/df_fc_a/df_fc_a.0/MatMul_output_0")[1]
        self.df_fc_a = Linear(a_w, df.init["df_fc_a.0.bias"],
                              qdf.init["onnx::MatMul_408_quantized"],
                              qdf.init["onnx::MatMul_408_scale"])
        self.df_out = df.einsum("/df_out/df_out.0/Einsum_output_0")
        self.reset()

    def reset(self):
        z = lambda *s: np.zeros(s, np.float32)  # noqa: E731
        self.s = {
            "erb0": z(1, 2, 32), "erb1": z(64, 1, 32), "erb2": z(64, 1, 16), "erb3": z(64, 1, 8),
            "df0": z(2, 2, 96), "df1": z(64, 1, 96), "convt3": z(64, 1, 8), "conv0_out": z(64, 1, 32),
            "convp": z(64, 4, 96),
            "h_enc": z(H), "h_erb": [z(H), z(H)], "h_df": [z(H), z(H), z(H)],
        }

    # --- activations -------------------------------------------------------
    def _bf(self, x):
        return x.astype(ml_dtypes.bfloat16).astype(np.float32) if self.act == "bf16" else x

    def sigmoid(self, x):
        x = self._bf(x)
        return self._bf((1 / (1 + np.exp(-x.astype(np.float64)))).astype(np.float32))

    def tanh(self, x):
        return self._bf(np.tanh(self._bf(x)))

    # --- layers ------------------------------------------------------------
    def _bc(self, x, w, reduce_axes=(1, 2, 3)):
        """Conv/grouped-linear operands (x, w) in the conv arithmetic; reduce_axes are
        w's input axes, so the int8 weight scale is per output channel."""
        if self.conv == "bf16":
            return tuple(a.astype(ml_dtypes.bfloat16).astype(np.float32) for a in (x, w))
        if self.conv == "int8":
            q, s, zp = dyn_quant(x)
            ws = np.abs(w).max(axis=reduce_axes, keepdims=True) / np.float32(127)
            ws = np.where(ws == 0, np.float32(1), ws).astype(np.float32)
            wq = np.clip(np.rint(w / ws), -127, 127)
            return (q.astype(np.float32) - np.float32(zp)) * s, (wq * ws).astype(np.float32)
        return x, w

    def conv_frame(self, ctx, w, groups=1, stride=1, pad=1):
        """One output frame of a causal 2-D conv. ctx [Cin, kt, F], w [Cout, Cin/g, kt, kf]."""
        ctx, w = self._bc(ctx, w)
        cin, kt, f = ctx.shape
        cout, cg, _, kf = w.shape
        x = np.pad(ctx, ((0, 0), (0, 0), (pad, pad)))
        fout = (f + 2 * pad - kf) // stride + 1
        out = np.zeros((cout, fout), np.float32)
        og = cout // groups
        for g in range(groups):
            xs = x[g * cg:(g + 1) * cg]
            for k in range(kf):
                cols = xs[:, :, k:k + stride * (fout - 1) + 1:stride]  # [cg, kt, fout]
                out[g * og:(g + 1) * og] += np.einsum(
                    "ctf,oct->of", cols, w[g * og:(g + 1) * og, :, :, k], dtype=np.float32)
        return out

    def pointwise(self, x, wb, relu=True):
        w, b = wb
        x, w = self._bc(x, w)
        y = np.einsum("oc,cf->of", w[:, :, 0, 0], x, dtype=np.float32) + b[:, None]
        return np.maximum(y, 0) if relu else y

    def depthwise_1x1(self, x, wb):
        w, b = wb
        x, w = self._bc(x, w)
        return np.maximum(w[:, 0, 0, 0, None] * x + b[:, None], 0)

    def convt_frame(self, x, w):
        """Depthwise ConvTranspose (1,3), stride 2, pads 1, output_padding 1: F -> 2F."""
        x, w = self._bc(x, w)
        c, f = x.shape
        out = np.zeros((c, 2 * f), np.float32)
        for k in range(3):
            o = np.arange(f) * 2 + k - 1
            keep = (o >= 0) & (o < 2 * f)
            out[:, o[keep]] += x[:, keep] * w[:, 0, 0, k, None]
        return out

    def grouped(self, x, w):
        x, w = self._bc(x, w, reduce_axes=(1,))
        g, i, h = w.shape
        return np.einsum("gi,gih->gh", x.reshape(g, i), w, dtype=np.float32).reshape(-1)

    def stream(self, key, frame):
        """Concatenate a conv's past frames with this one and roll its state."""
        ctx = np.concatenate([self.s[key], frame[:, None, :]], axis=1)
        self.s[key] = ctx[:, 1:]
        return ctx

    def gru(self, g, x, h):
        m = self.gemv
        z = self.sigmoid(g["zw"](x, m) + g["zr"](h, m))
        r = self.sigmoid(g["rw"](x, m) + g["rr"](h, m))
        n = self.tanh(g["hw"](x, m) + r * g["hr"](h, m))
        return (1 - z) * n + z * h

    # --- hop ---------------------------------------------------------------
    def hop(self, feat_erb, feat_spec):
        """feat_erb [32], feat_spec [2, 96] -> dict of the graphs' main outputs."""
        relu = lambda v: np.maximum(v, 0)  # noqa: E731
        ctx = np.concatenate([self.s["erb0"], feat_erb[None, None, :]], axis=1)
        self.s["erb0"] = ctx[:, 1:]
        w, b = self.erb_conv0
        e0 = relu(self.conv_frame(ctx, w) + b[:, None])
        e1 = self.pointwise(self.conv_frame(self.stream("erb1", e0), self.erb_conv1[0], 64, 2),
                            self.erb_conv1[1])
        e2 = self.pointwise(self.conv_frame(self.stream("erb2", e1), self.erb_conv2[0], 64, 2),
                            self.erb_conv2[1])
        e3 = self.pointwise(self.conv_frame(self.stream("erb3", e2), self.erb_conv3[0], 64, 1),
                            self.erb_conv3[1])
        ctx = np.concatenate([self.s["df0"], feat_spec[:, None, :]], axis=1)
        self.s["df0"] = ctx[:, 1:]
        c0 = self.pointwise(self.conv_frame(ctx, self.df_conv0[0], 2), self.df_conv0[1])
        c1 = self.pointwise(self.conv_frame(self.stream("df1", c0), self.df_conv1[0], 64, 2),
                            self.df_conv1[1])
        cemb = relu(self.grouped(c1.T.reshape(-1), self.df_fc_emb))
        emb = e3.T.reshape(-1) + cemb
        x = relu(self.grouped(emb, self.enc_lin_in))
        self.trace = {"x_enc": x}
        self.s["h_enc"] = self.gru(self.enc_gru, x, self.s["h_enc"])
        emb = relu(self.grouped(self.s["h_enc"], self.enc_lin_out))
        self.trace["emb"] = emb
        lsnr = self.sigmoid(self.lsnr(emb, self.gemv)) * np.float32(50) + np.float32(-15)

        # ERB decoder
        x = relu(self.grouped(emb, self.erb_lin_in))
        for i, g in enumerate(self.erb_gru):
            x = self.s["h_erb"][i] = self.gru(g, x, self.s["h_erb"][i])
        d = relu(self.grouped(x, self.erb_lin_out))
        self.trace["d"] = d
        d = d.reshape(8, 64).T  # [64, 8]
        d = self.depthwise_1x1(e3, self.conv3p) + d
        d = self.pointwise(self.conv_frame(self.stream("convt3", d), self.convt3[0], 64, 1),
                           self.convt3[1])
        d = self.depthwise_1x1(e2, self.conv2p) + d
        d = self.pointwise(self.convt_frame(d, self.convt2[0]), self.convt2[1])
        d = self.depthwise_1x1(e1, self.conv1p) + d
        d = self.pointwise(self.convt_frame(d, self.convt1[0]), self.convt1[1])
        d = self.depthwise_1x1(e0, self.conv0p) + d
        w, b = self.conv0_out
        m = self.sigmoid(self.conv_frame(self.stream("conv0_out", d), w)[0] + b[0])

        # DF decoder
        x = relu(self.grouped(emb, self.df_lin_in))
        for i, g in enumerate(self.df_gru):
            x = self.s["h_df"][i] = self.gru(g, x, self.s["h_df"][i])
        c = x + self.grouped(emb, self.df_skip)
        alpha = self.sigmoid(self.df_fc_a(c, self.gemv))
        conv = self.conv_frame(self.stream("convp", c0), self.df_convp[0], 2, pad=0)
        p = self.pointwise(conv, self.df_convp[1])  # [10, 96]
        self.trace["coef_t"] = self.tanh(self.grouped(c, self.df_out))
        coefs = self.trace["coef_t"].reshape(96, 10) + p.T
        return {
            "e0": e0, "e1": e1, "e2": e2, "e3": e3, "emb": emb, "c0": c0, "lsnr": lsnr,
            "m": m, "coefs": coefs, "302": alpha,
        }


def run(oracle, features, frames):
    keys = [name for stage in STAGES for name in MAIN_OUTPUTS[stage]]
    out = {k: [] for k in keys}
    for t in range(frames):
        r = oracle.hop(features["feat_erb"][0, 0, t], features["feat_spec"][0, :, t])
        for k in keys:
            out[k].append(r[k])
    shape = {"e0": (1, 64, -1, 32), "e1": (1, 64, -1, 16), "e2": (1, 64, -1, 8),
             "e3": (1, 64, -1, 8), "c0": (1, 64, -1, 96), "emb": (1, -1, 512),
             "lsnr": (1, -1, 1), "m": (1, 1, -1, 32), "coefs": (1, -1, 96, 10), "302": (1, -1, 1)}
    stacked = {}
    for k, items in out.items():
        a = np.stack(items)
        if k in ("e0", "e1", "e2", "e3", "c0"):
            a = a.transpose(1, 0, 2)
        stacked[k] = a.reshape(shape[k]).astype(np.float32)
    return {stage: {k: stacked[k] for k in MAIN_OUTPUTS[stage]} for stage in STAGES}


def max_diff(a, b):
    return max((float(np.abs(a[s][k] - b[s][k]).max()), f"{s}.{k}")
               for s in STAGES for k in MAIN_OUTPUTS[s])


def main():
    frames = 300
    features = feat_sequence(frames)
    ref = {}
    for name, paths in (("ort-fp32", FP32), ("ort-int8", INT8)):
        states = {s: graph_info(paths[s])[1] for s in STAGES}
        ref[name] = run_sequence(stage_sessions(paths), states, features, frames)
    combos = [("fp32", "fp32", "fp32"), ("int8", "fp32", "fp32"), ("int8", "fp32", "bf16"),
              ("int8", "fp32", "int8"), ("int8", "bf16", "bf16"), ("fp32", "bf16", "fp32")]
    results = {combo: run(Oracle(*combo), features, frames) for combo in combos}
    print(f"oracle fp32 vs ort-fp32: max|diff| {max_diff(results[combos[0]], ref['ort-fp32'])}")
    print(f"oracle int8 vs ort-int8: max|diff| {max_diff(results[combos[1]], ref['ort-int8'])}")
    print("quality vs ort-fp32 (lsnr dB max, m max/rms, coefs rel rms, stage flips):")
    rows = [("ort-int8", ref["ort-int8"])] + [("oracle " + "/".join(c), r) for c, r in results.items()]
    for label, r in rows:
        q = quantization_metrics(ref["ort-fp32"], r)
        print(f"  {label:<24} {q['lsnr_max_abs_db']:.3f}  {q['m_max_abs']:.5f}/{q['m_rms']:.6f}"
              f"  {q['coefs_relative_rms']:.4f}  {q['apply_stages_flip_fraction']:.3f}")


if __name__ == "__main__":
    main()
