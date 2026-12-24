#!/usr/bin/env python3
"""Acceptance test for the U-Net decoder op handlers in tflite_to_qdq_onnx.py.

Builds a tiny INT8 .tflite containing TRANSPOSE_CONV, CONCATENATION, and
RESIZE_NEAREST_NEIGHBOR from seeded weights, reconstructs it through the tool,
and asserts:
  1. onnx.checker.check_model passes on the reconstructed graph, and
  2. every op, fed the int8 inputs TFLite's reference kernels (the kernels
     TFLite Micro runs) give it, matches their int8 output within 1 LSB on
     onnxruntime. The reconstruction computes in float and rounds once, TFLite
     requantizes in fixed point, so a 1 LSB difference per op compounds over a
     chain; the per-op bound is what the reconstruction guarantees.

A second case asserts RESIZE_BILINEAR is rejected fail-loud: tflite's integer
bilinear kernel is not bit-exactly reproducible with a float QDQ graph, so the
tool must raise rather than emit a silently divergent model.

Run with the ESP32-S3 suite's requirements plus tflite and pytest:
    pytest cortex-m/deployability-hil/tools/test_decoder_ops.py
"""
import os, sys, subprocess, tempfile

import pytest
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np

TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tflite_to_qdq_onnx.py")


def _build_int8_tflite(path, resize_method, seed=0):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    inp = tf.keras.Input(shape=(16, 16, 3))
    c1 = tf.keras.layers.Conv2D(6, 3, strides=1, padding="same", activation="relu")(inp)
    c2 = tf.keras.layers.Conv2D(6, 3, strides=2, padding="same", activation="relu")(c1)
    u1 = tf.keras.layers.Conv2DTranspose(
        6, 2, strides=2, padding="same",
        bias_initializer=tf.keras.initializers.RandomNormal(stddev=0.5, seed=1))(c2)
    cat = tf.keras.layers.Concatenate(axis=-1)([u1, c1])
    up = tf.keras.layers.Lambda(
        lambda t: tf.image.resize(t, [32, 32], method=resize_method))(cat)
    out = tf.keras.layers.Conv2D(3, 1, padding="same")(up)
    model = tf.keras.Model(inp, out)

    def rep():
        rng = np.random.default_rng(0)
        for _ in range(60):
            yield [rng.standard_normal((1, 16, 16, 3)).astype(np.float32)]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    open(path, "wb").write(conv.convert())


def _reconstruct(tfl_path, onnx_path):
    subprocess.run([sys.executable, TOOL, tfl_path, onnx_path], check=True)


# TFLite ops that only build a static shape for the next op; the tool drops them.
_SHAPE_OPS = {"SHAPE", "STRIDED_SLICE", "PACK"}


def _per_op_worst(tfl_path, onnx_path):
    """op index -> (op name, worst int8 difference) over 8 random inputs, each
    reconstructed op fed the int8 inputs TFLite gives that op."""
    import tensorflow as tf
    import onnx
    import onnxruntime as ort

    model = onnx.load(onnx_path)
    onnx.checker.check_model(model)
    interp = tf.lite.Interpreter(
        model_path=tfl_path, experimental_preserve_all_tensors=True,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    interp.allocate_tensors()
    ops = interp._get_ops_details()
    inp_d = interp.get_input_details()[0]
    # The ONNX tensor that carries each tflite tensor, dequantized.
    carried = {inp_d["index"]: "input_dq"}
    for k, op in enumerate(ops):
        carried[op["outputs"][0]] = f"l{k}_dq"
    produced = {n.output[0] for n in model.graph.node}
    details = {d["index"]: d for d in interp.get_tensor_details()}

    worst = {}
    sessions = {}
    for k, op in enumerate(ops):
        if op["op_name"] in _SHAPE_OPS:
            continue
        assert f"l{k}_q" in produced, f"op {k} {op['op_name']} is not reconstructed"
        # Activation inputs; weights, biases and dropped shape ops carry none.
        sources = [i for i in op["inputs"] if carried.get(i) in produced]
        with tempfile.TemporaryDirectory() as d:
            part = os.path.join(d, "op.onnx")
            onnx.utils.extract_model(onnx_path, part, [carried[i] for i in sources], [f"l{k}_q"])
            sessions[k] = (ort.InferenceSession(part, providers=["CPUExecutionProvider"]), sources)
        worst[k] = (op["op_name"], 0)

    rng = np.random.default_rng(7)
    for _ in range(8):
        interp.set_tensor(inp_d["index"], rng.integers(-128, 128, size=inp_d["shape"], dtype=np.int8))
        interp.invoke()
        for k, (sess, sources) in sessions.items():
            feed = {}
            for i in sources:
                scale, zp = details[i]["quantization"]
                x = (interp.get_tensor(i).astype(np.float32) - zp) * scale
                feed[carried[i]] = np.transpose(x, (0, 3, 1, 2)) if x.ndim == 4 else x
            ours = sess.run(None, feed)[0].astype(np.int32)
            if ours.ndim == 4:
                ours = np.transpose(ours, (0, 2, 3, 1))
            theirs = interp.get_tensor(ops[k]["outputs"][0]).astype(np.int32)
            worst[k] = (worst[k][0], max(worst[k][1], int(np.abs(ours - theirs).max())))
    return worst


@pytest.mark.parametrize("seed", [0, 3, 17])
def test_transpose_conv_concat_resize_nearest(seed):
    """Every op of TransposeConv + Concat + ResizeNearestNeighbor model
    reconstructs within 1 LSB of TFLite's reference kernels."""
    import tensorflow as tf
    with tempfile.TemporaryDirectory() as d:
        tfl = os.path.join(d, "m.tflite")
        onx = os.path.join(d, "m.onnx")
        _build_int8_tflite(tfl, tf.image.ResizeMethod.NEAREST_NEIGHBOR, seed)
        _reconstruct(tfl, onx)
        worst = _per_op_worst(tfl, onx)
    names = {name for name, _ in worst.values()}
    assert {"TRANSPOSE_CONV", "CONCATENATION", "RESIZE_NEAREST_NEIGHBOR"} <= names
    over = {k: v for k, v in worst.items() if v[1] > 1}
    assert not over, f"ops beyond 1 LSB of TFLite's reference kernels: {over}"


def test_resize_bilinear_is_rejected():
    """RESIZE_BILINEAR is not bit-exactly reproducible, so the tool must fail loud."""
    import tensorflow as tf
    with tempfile.TemporaryDirectory() as d:
        tfl = os.path.join(d, "m.tflite")
        onx = os.path.join(d, "m.onnx")
        _build_int8_tflite(tfl, tf.image.ResizeMethod.BILINEAR)
        r = subprocess.run([sys.executable, TOOL, tfl, onx],
                           capture_output=True, text=True)
        assert r.returncode != 0, "expected the tool to reject RESIZE_BILINEAR"
        assert "RESIZE_BILINEAR" in r.stderr, r.stderr
        print("[bilinear] rejected fail-loud as expected")
