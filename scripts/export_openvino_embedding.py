#!/usr/bin/env python3
"""Write an OpenVINO model directory for the engine's `openvino` executor."""

import argparse
import shutil
from pathlib import Path

import openvino as ov
from openvino import opset13 as ops


# The numerics class names only the run-time precision, so the source graph must be FP32.
REDUCED_TYPES = [
    ov.Type.f16,
    ov.Type.bf16,
    ov.Type.i8,
    ov.Type.u8,
    ov.Type.i4,
    ov.Type.u4,
    ov.Type.nf4,
]


def require_fp32(model: ov.Model) -> None:
    for op in model.get_ordered_ops():
        kinds = [out.get_element_type() for out in op.outputs()]
        reduced = [k for k in kinds if k in REDUCED_TYPES]
        if reduced or op.get_type_name() == "FakeQuantize":
            what = reduced[0] if reduced else "FakeQuantize"
            raise SystemExit(f"source graph is not FP32 ({what} at {op.friendly_name})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("onnx", type=Path)
    ap.add_argument("tokenizer", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--model-id", default="bge-m3")
    # Run-time precision; the NPU has no f32.
    ap.add_argument("--precision", default="f16", choices=["f16", "f32"])
    ap.add_argument("--pooling", default="cls", choices=["cls", "mean"])
    args = ap.parse_args()

    model = ov.Core().read_model(args.onnx)
    require_fp32(model)
    names = [i.get_any_name() for i in model.inputs]
    if sorted(names) != ["attention_mask", "input_ids"]:
        raise SystemExit(f"expected input_ids and attention_mask, got {names}")
    model.reshape({n: [args.batch, args.seq] for n in names})
    states = model.get_results()[0].input_value(0)
    shape = states.get_partial_shape()
    if shape.rank.get_length() != 3:
        raise SystemExit(f"first output must be [batch, seq, hidden], got {shape}")
    if not shape[2].is_static:
        raise SystemExit(f"hidden size must be fixed, got {shape}")
    hidden = shape[2].get_length()
    if args.pooling == "cls":
        # A scalar index drops axis 1, leaving [batch, hidden].
        cls = ops.gather(
            states, ops.constant(0, ov.Type.i64), ops.constant(1, ov.Type.i64)
        )
        model = ov.Model([cls], model.get_parameters(), "cls_pooled")
        pooled = model.get_results()[0].get_output_partial_shape(0)
        if pooled.rank.get_length() != 2:
            raise SystemExit(f"pooled output must be [batch, hidden], got {pooled}")
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"b{args.batch}s{args.seq}.xml"
    ov.save_model(model, args.out / name, compress_to_fp16=False)
    shutil.copyfile(args.tokenizer, args.out / "tokenizer.json")
    (args.out / "npu-manifest.toml").write_text(
        f'model_id = "{args.model_id}"\n'
        f'tokenizer_path = "tokenizer.json"\n'
        f'pooling = "{"graph" if args.pooling == "cls" else "mean"}"\n'
        f'executor = "openvino"\n'
        f'numerics = "openvino-{args.precision}"\n'
        f"hidden_dim = {hidden}\n"
        f"max_seq_len = {args.seq}\n\n"
        f"[[graphs]]\n"
        f"batch = {args.batch}\n"
        f"seq = {args.seq}\n"
        f'dtype = "f32"\n'
        f'file_name = "{name}"\n'
    )


if __name__ == "__main__":
    main()
