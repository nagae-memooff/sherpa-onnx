#!/usr/bin/env python3
"""Generate tiny deterministic ONNX graphs and run public API regressions.

Only Python's standard library is used. Adapted from the 2026-12-24 B1/B2/B3/B4
synthetic fixtures. These graphs do not perform speech recognition.
"""
import pathlib
import struct
import subprocess
import sys

from test_model_loading_exceptions import blob, integer


def value(name, shape, dtype=1):
    dims = b"".join(blob(1, blob(2, d) if isinstance(d, str) else integer(1, d))
                    for d in shape)
    return blob(1, name) + blob(2, blob(1, integer(1, dtype) + blob(2, dims)))


def tensor(shape, data, dtype=1):
    raw = struct.pack("<" + ("f" if dtype == 1 else "q") * len(data), *data)
    return (b"".join(integer(1, d) for d in shape) + integer(2, dtype)
            + blob(9, raw))


def node(op, inputs, outputs, **attrs):
    result = (b"".join(blob(1, x) for x in inputs)
              + b"".join(blob(2, x) for x in outputs) + blob(4, op))
    for name, val in attrs.items():
        attr = blob(1, name)
        attr += (blob(5, val) + integer(20, 4) if isinstance(val, bytes)
                 else integer(3, val) + integer(20, 2))
        result += blob(5, attr)
    return result


def constant(name, shape, data, dtype=1):
    return node("Constant", [], [name], value=tensor(shape, data, dtype))


def save(root, name, inputs, outputs, nodes, props=None):
    graph = blob(2, name) + b"".join(blob(1, n) for n in nodes)
    graph += b"".join(blob(11, value(*v)) for v in inputs)
    graph += b"".join(blob(12, value(*v)) for v in outputs)
    model = integer(1, 8) + blob(7, graph) + blob(8, integer(2, 13))
    for key, val in (props or {}).items():
        model += blob(14, blob(1, key) + blob(2, val))
    (root / (name + ".onnx")).write_bytes(model)


def batch(inp):
    return [node("Shape", [inp], ["size"]), constant("zero", [1], [0], 7),
            node("Gather", ["size", "zero"], ["N"], axis=0)]


def expand(inp, output, shape, data):
    return batch(inp) + [
        constant("tail", [len(shape)], shape, 7),
        node("Concat", ["N", "tail"], ["target"], axis=0),
        constant("one", [1] + shape, data),
        node("Expand", ["one", "target"], [output])]


def fixtures(root):
    root.mkdir(parents=True, exist_ok=True)
    meta = dict(framework="wespeaker", output_dim="3", sample_rate="16000",
                normalize_samples="0", language="English",
                feature_normalize_type="global-mean")
    for name, shape, dtype, count in [
            ("ok", ["N", 3], 1, 3), ("wide", ["N", 4], 1, 4),
            ("rank", [3], 1, 3), ("rank3", [1, 3, 2], 1, 6),
            ("rows", [2, 3], 1, 6), ("empty", [0, 3], 1, 0),
            ("type", [1, 3], 7, 3), ("zero-meta", ["N", 3], 1, 3),
            ("unknown", ["N", 3], 1, 3)]:
        data = list(range(1, count + 1))
        nodes = (expand("features", "out", [count], data) if shape[0] == "N"
                 else [constant("out", shape, data, dtype)])
        props = {**meta, "output_dim": "0" if name == "zero-meta" else "3"}
        if name == "unknown":
            props["framework"] = "unsupported"
        save(root, "emb-" + name, [("features", ["N", "T", 80])],
             [("out", shape, dtype)], nodes, props)
    for name, speaker in [("voice", 1), ("silence", 0), ("excess", 1)]:
        props = dict(sample_rate="16000", window_size="16000",
                     receptive_field_shift="160", receptive_field_size="160",
                     num_speakers="3",
                     powerset_max_classes="3" if name == "excess" else "2",
                     num_classes="8" if name == "excess" else "7")
        classes = int(props["num_classes"])
        save(root, "seg-" + name, [("samples", ["N", 1, 16000])],
             [("out", ["N", 100, classes])],
             expand("samples", "out", [100, classes],
                    [int(i == speaker) for i in range(classes)] * 100), props)
    save(root, "encoder", [("x", ["N", "T", 80]), ("l", ["N"], 7)],
         [("a", ["N", "T", 80]), ("len", ["N"], 7)],
         [node("Identity", ["x"], ["a"]), node("Identity", ["l"], ["len"])])
    save(root, "decoder", [("x", ["N", 2], 7)], [("dec", ["N", 2])],
         [node("Cast", ["x"], ["dec"], to=1)],
         dict(context_size="2", vocab_size="3"))
    inputs = [("enc", ["N", 80]), ("pred", ["N", 2])]
    for name, width, dtype in [("ok", 3, 1), ("wide", 4, 1), ("type", 3, 7)]:
        output = "out" if dtype == 1 else "floatout"
        nodes = expand("enc", output, [width], [0, 5, 0, 0][:width])
        if dtype == 7:
            nodes.append(node("Cast", ["floatout"], ["out"], to=7))
        save(root, "join-" + name, inputs, [("out", ["N", width], dtype)], nodes)
    # The same recognizer and streams succeed, fail, then recover by changing
    # only batch size. Batch 1/2 produces width 4/3 or 3/4 respectively.
    for bad in [1, 2]:
        nodes = batch("enc") + [
            constant("basis", [1], [5 if bad == 1 else 2], 7),
            node("Sub" if bad == 1 else "Add", ["basis", "N"], ["width"]),
            constant("row", [1, 4], [0, 5, 0, 0]),
            constant("axis", [1], [1], 7),
            node("Slice", ["row", "zero", "width", "axis"], ["sliced"]),
            node("Concat", ["N", "width"], ["shape"], axis=0),
            node("Expand", ["sliced", "shape"], ["out"])]
        save(root, "join-bad" + str(bad), inputs, [("out", ["N", "V"])], nodes)
    save(root, "join-rows", inputs, [("out", [1, 3])],
         [constant("out", [1, 3], [0, 5, 0])])
    (root / "speaker-good.conf").write_text(
        "# comment\nDEBUG=1\nGraphOptimizationLevel = 0\nEnableMemPattern=0\n"
        "SessionConfig.session.disable_prepacking=1\nFixture=not-for-debug-output\n", encoding="utf-8")
    (root / "speaker-malformed.conf").write_text(
        "DEBUG=1\nnot-for-debug-output\n=empty-key\nSessionConfig.=1\n", encoding="utf-8")
    (root / "speaker-oversized.conf").write_text(
        "SessionConfig.not-for-debug-output" + "x" * 1024 + "=1\n", encoding="utf-8")
    (root / "speaker-bad-value.conf").write_text("EnableCpuMemArena=not-an-integer\n", encoding="utf-8")
    (root / "tokens.txt").write_text("<blk> 0\nA 1\nB 2\n", encoding="utf-8")


def main():
    binary, directory, case = sys.argv[1:]
    root = pathlib.Path(directory).resolve()
    fixtures(root)
    for subcase in map(str, range(6)) if case == "example" else [case]:
        result = subprocess.run([str(pathlib.Path(binary).resolve()), subcase],
                                cwd=root, timeout=120)
        if result.returncode:
            raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
