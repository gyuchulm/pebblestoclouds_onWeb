#!/usr/bin/env python3
"""Convert RAVE TorchScript (.ts) models to browser-ready ONNX and benchmark.

For every *.ts in the model dir (globbed, no hardcoded names) it produces, in ./onnx/:
  <name>_encode.onnx / _decode.onnx           fp32, noise externalized as an input
  <name>_encode_fp16.onnx / _decode_fp16.onnx float16 (download-size)

Noise externalization (option b): RAVE bakes torch.randn into the graph (VAE
reparametrization in encode, noise synthesizer in decode). We replace every
RandomNormal(Like) node with an explicit graph input `noise_k` of shape
[B, C, L_latent] (C captured per model). The browser supplies the noise:
  - zeros  -> deterministic MAP output (stable latent for editing)
  - randn  -> stochastic sampling
This also means the graph no longer needs RandomNormalLike at runtime.

Known export blocker: RAVE v1 decoders (latent<full_latent) use an FFT-based
noise synthesizer (aten::view_as_complex / fft_rfft / fft_irfft). torch.onnx
cannot emit these (no DFT symbolic in the TorchScript exporter), so those
decodes are reported blocked. Encode always exports. The block is at export,
not at ORT-Web runtime (WASM does implement DFT).

Run: <venv>/bin/python convert_rave_onnx.py [model_dir]
"""
import sys, os, glob, time, json, warnings, statistics
import numpy as np
import torch, onnx, onnxruntime as ort
from onnx import helper, TensorProto
from onnxconverter_common import float16

torch.set_grad_enabled(False)
warnings.simplefilter("ignore")

MODEL_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(MODEL_DIR, "onnx")
os.makedirs(OUT_DIR, exist_ok=True)
OPSET, SECONDS, WARMUP, RUNS = 17, 5.0, 2, 5


class Enc(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return self.m.encode(x)

class Dec(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, z): return self.m.decode(z)


def sine_sweep(n, sr, f0=40.0, f1=8000.0):
    t = np.arange(n) / sr
    k = (f1 / f0) ** (1.0 / (t[-1] if t[-1] > 0 else 1.0))
    x = 0.6 * np.sin(2 * np.pi * f0 * ((k ** t - 1.0) / np.log(k))) + 0.2 * np.sin(t)
    return (x * np.hanning(n) ** 0.1).astype(np.float32)


def export_method(wrapper, example, in_name, out_name, path):
    scripted = torch.jit.script(wrapper); scripted.eval()
    ax = {in_name: {0: "batch", 2: "time"}, out_name: {0: "batch", 2: "time"}}
    torch.onnx.export(scripted, (example,), path, opset_version=OPSET,
                      input_names=[in_name], output_names=[out_name],
                      dynamic_axes=ax, do_constant_folding=True, dynamo=False)


def externalize_noise(path, feed_name, feed_arr):
    """Replace RandomNormal(Like) nodes with graph inputs. Returns [(name, channels)]."""
    m = onnx.load(path); g = m.graph
    rnd = [n for n in g.node if n.op_type in ("RandomNormal", "RandomNormalLike")]
    if not rnd:
        return []
    # probe concrete channel dim by exposing each noise output and running once
    probe = onnx.load(path)
    for n in rnd:
        probe.graph.output.append(helper.make_tensor_value_info(n.output[0], TensorProto.FLOAT, None))
    tmp = path + ".probe"; onnx.save(probe, tmp)
    outs = ort.InferenceSession(tmp, providers=["CPUExecutionProvider"]).run(None, {feed_name: feed_arr})
    names = [o.name for o in ort.InferenceSession(tmp, providers=["CPUExecutionProvider"]).get_outputs()]
    os.remove(tmp)
    contracts, keep = [], []
    for n in g.node:
        if n in rnd:
            out = n.output[0]
            C = int(outs[names.index(out)].shape[1])
            name = f"noise_{len(contracts)}"
            g.input.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, ["batch", C, "time"]))
            for c in g.node:
                c.input[:] = [name if i == out else i for i in c.input]
            contracts.append((name, C))
        else:
            keep.append(n)
    del g.node[:]; g.node.extend(keep)
    onnx.save(m, path)
    return contracts


def make_sess(path):
    so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def zeros_feed(contracts, L):
    return {name: np.zeros((1, C, L), np.float32) for name, C in contracts}

def randn_feed(contracts, L):
    return {name: np.random.randn(1, C, L).astype(np.float32) for name, C in contracts}


def spectral(y):
    y = np.asarray(y).reshape(-1)
    rms = float(np.sqrt(np.mean(y ** 2)))
    mag = np.abs(np.fft.rfft(y)); f = np.fft.rfftfreq(y.shape[0])
    return rms, float((f * mag).sum() / (mag.sum() + 1e-9))


def bench(fn):
    for _ in range(WARMUP): fn()
    ts = [(_t := time.perf_counter(), fn(), time.perf_counter() - _t)[2] for _ in range(RUNS)]
    return statistics.median(ts)


def _validated(out):
    """Load-check a written variant; delete and re-raise if ORT rejects it."""
    try:
        make_sess(out)
    except Exception:
        if os.path.exists(out):
            os.remove(out)
        raise
    return out

# Sequence ops (from the RAVE noise synth's band split) carry seq(tensor) types
# that the fp16 converter mishandles -> keep those nodes fp32.
_FP16_BLOCK = list(float16.DEFAULT_OP_BLOCK_LIST) + [
    "SplitToSequence", "SequenceAt", "ConcatFromSequence", "SequenceConstruct", "SequenceEmpty"]

def make_fp16(path):
    out = path.replace(".onnx", "_fp16.onnx")
    m16 = float16.convert_float_to_float16(onnx.load(path), keep_io_types=True, op_block_list=_FP16_BLOCK)
    onnx.save(m16, out)
    return _validated(out)


def process(path, report, bench_groups):
    name = os.path.splitext(os.path.basename(path))[0]
    m = torch.jit.load(path, map_location="cpu"); m.eval()
    meta = {a: (getattr(m, a).tolist() if hasattr(getattr(m, a), "tolist") else getattr(m, a))
            for a in ["sr", "latent_size", "full_latent_size", "encode_params", "decode_params"] if hasattr(m, a)}
    meta["params"] = sum(p.numel() for p in m.parameters())
    sr = int(meta.get("sr", 44100)); frame = meta.get("encode_params", [1, 1, 0, 2048])[3]
    ls = int(meta.get("latent_size", 0)); fl = int(meta.get("full_latent_size", 0))
    meta["compression_x"] = round(frame / max(ls, 1), 1)
    sig = (ls, fl, meta["params"])          # architecture signature -> benchmark once per group
    do_bench = sig not in bench_groups
    bench_groups.add(sig)

    n = int(round(SECONDS * sr / frame)) * frame
    x_np = sine_sweep(n, sr)[None, None, :]; x = torch.from_numpy(x_np)
    z = m.encode(x); L = z.shape[2]
    r = {"model": name, "ts_mb": os.path.getsize(path) / 1e6, "meta": meta,
         "arch_group": f"L{ls}_F{fl}_{meta['params']//1000}k", "benchmarked": do_bench,
         "encode": {}, "decode": {}}

    for tag, wrapper, example, in_name, feed_name, feed_arr in [
        ("encode", Enc(m), x, "audio", "audio", x_np),
        ("decode", Dec(m), z, "latent", "latent", z.numpy())]:
        d = r[tag]; p = os.path.join(OUT_DIR, f"{name}_{tag}.onnx")
        out_name = "latent" if tag == "encode" else "audio"
        try:
            export_method(wrapper, example, in_name, out_name, p)
        except Exception as e:
            op = next((t for t in ["view_as_complex", "fft_irfft", "fft_rfft", "index_put"] if t in str(e)), "?")
            d["ok"] = False; d["error"] = f"{type(e).__name__}: blocking op={op}"
            continue
        d["ok"] = True
        d["noise"] = externalize_noise(p, feed_name, feed_arr)  # [(name,C)]
        d["onnx_mb"] = os.path.getsize(p) / 1e6
        d["ops"] = sorted({nd.op_type for nd in onnx.load(p).graph.node})
        try:
            fp = make_fp16(p); d["fp16_mb"] = os.path.getsize(fp) / 1e6; d["fp16_ok"] = True
        except Exception as e:
            d["fp16_ok"] = False; d["fp16_err"] = f"{type(e).__name__}: {str(e)[:150]}"

    # ---- validation ----------------------------------------------------------
    if r["encode"]["ok"]:
        es = make_sess(os.path.join(OUT_DIR, f"{name}_encode.onnx"))
        nc = r["encode"]["noise"]
        # PyTorch vs ONNX: deterministic only when encode had no noise -> strict; else statistical
        if not nc:
            z_on = es.run(None, {"audio": x_np})[0]; dd = np.abs(z.numpy() - z_on)
            r["encode"]["valid_torch"] = {"mode": "strict", "max_abs": float(dd.max()), "mean_abs": float(dd.mean())}
        else:
            z_on = es.run(None, {"audio": x_np, **randn_feed(nc, L)})[0]
            r["encode"]["valid_torch"] = {"mode": "statistical",
                "mean_diff": float(abs(z.numpy().mean() - z_on.mean())),
                "std_diff": float(abs(z.numpy().std() - z_on.std()))}
        # precision quality: fp32 vs fp16 with SAME fed noise (isolates precision)
        fz = zeros_feed(nc, L)
        base = es.run(None, {"audio": x_np, **fz})[0]
        for v in ["fp16"]:
            if r["encode"].get(f"{v}_ok"):
                zv = make_sess(os.path.join(OUT_DIR, f"{name}_encode_{v}.onnx")).run(None, {"audio": x_np, **fz})[0]
                dd = np.abs(base - zv)
                r["encode"][f"valid_{v}"] = {"max_abs": float(dd.max()), "mean_abs": float(dd.mean())}

    if r["decode"]["ok"]:
        ds = make_sess(os.path.join(OUT_DIR, f"{name}_decode.onnx"))
        nc = r["decode"]["noise"]; z_np = z.numpy()
        y_t = m.decode(z).numpy()
        y_o = ds.run(None, {"latent": z_np, **(randn_feed(nc, L) if nc else {})})[0]
        if not nc:
            dd = np.abs(y_t - y_o)
            r["decode"]["valid_torch"] = {"mode": "strict", "max_abs": float(dd.max()), "mean_abs": float(dd.mean())}
        else:
            rt, ct = spectral(y_t); ro, co = spectral(y_o)
            r["decode"]["valid_torch"] = {"mode": "statistical", "rms_torch": rt, "rms_onnx": ro,
                "centroid_torch": ct, "centroid_onnx": co, "rms_rel_diff": abs(rt - ro) / (rt + 1e-9)}
        fz = zeros_feed(nc, L)
        base = ds.run(None, {"latent": z_np, **fz})[0]
        for v in ["fp16"]:
            if r["decode"].get(f"{v}_ok"):
                yv = make_sess(os.path.join(OUT_DIR, f"{name}_decode_{v}.onnx")).run(None, {"latent": z_np, **fz})[0]
                dd = np.abs(base - yv); rb, _ = spectral(base); rv, _ = spectral(yv)
                r["decode"][f"valid_{v}"] = {"max_abs": float(dd.max()),
                    "rms_rel_diff": abs(rb - rv) / (rb + 1e-9)}

    # ---- benchmark (once per arch group) ------------------------------------
    if do_bench:
        b = {"seconds": SECONDS}
        b["torch_roundtrip"] = bench(lambda: m.decode(m.encode(x)))
        if r["encode"]["ok"] and r["decode"]["ok"]:
            es = make_sess(os.path.join(OUT_DIR, f"{name}_encode.onnx"))
            ds = make_sess(os.path.join(OUT_DIR, f"{name}_decode.onnx"))
            enc_nz, dec_nz = zeros_feed(r["encode"]["noise"], L), zeros_feed(r["decode"]["noise"], L)
            b["onnx_roundtrip"] = bench(lambda: ds.run(None, {"latent": es.run(None, {"audio": x_np, **enc_nz})[0], **dec_nz})[0])
        elif r["encode"]["ok"]:
            es = make_sess(os.path.join(OUT_DIR, f"{name}_encode.onnx")); enc_nz = zeros_feed(r["encode"]["noise"], L)
            b["onnx_encode_only"] = bench(lambda: es.run(None, {"audio": x_np, **enc_nz})[0])
            b["torch_encode_only"] = bench(lambda: m.encode(x))
        r["bench"] = b
    report.append(r)
    return r


def main():
    files = sorted(glob.glob(os.path.join(MODEL_DIR, "*.ts")))
    print(f"found {len(files)} models\n")
    report, groups = [], set()
    for p in files:
        print(f"--- {os.path.basename(p)}")
        try:
            r = process(p, report, groups)
            print(f"    enc={'OK' if r['encode']['ok'] else 'FAIL'} "
                  f"dec={'OK' if r['decode']['ok'] else r['decode'].get('error')} "
                  f"noise_enc={r['encode'].get('noise')} bench={r['benchmarked']}")
        except Exception as e:
            print(f"    ERROR {type(e).__name__}: {str(e)[:200]}")
            report.append({"model": os.path.basename(p), "fatal": str(e)[:300]})
    json.dump(report, open(os.path.join(OUT_DIR, "report.json"), "w"), indent=2)
    print(f"\nreport.json -> {OUT_DIR}")


if __name__ == "__main__":
    main()
