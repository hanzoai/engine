#!/usr/bin/env python3
"""Write an OpenVINO model directory for the engine's `openvino` executor."""

import argparse
import json
from pathlib import Path

import openvino as ov
from openvino import opset13 as ops


def is_fp32_graph_type(kind: ov.Type) -> bool:
    if kind in (ov.Type.f32, ov.Type.boolean) or not kind.is_static():
        return True
    return kind.is_integral_number() and kind.bitwidth >= 32


# The numerics class names only the run-time precision, so the source graph must be FP32.
def require_fp32(model: ov.Model) -> None:
    for op in model.get_ordered_ops():
        kinds = [out.get_element_type() for out in op.outputs()]
        # Exporters leave stray f64 constants that are cast to f32 before use.
        if op.get_type_name() == "Constant":
            kinds = [k for k in kinds if k != ov.Type.f64]
        other = [k for k in kinds if not is_fp32_graph_type(k)]
        if other or op.get_type_name() == "FakeQuantize":
            what = other[0] if other else "FakeQuantize"
            raise SystemExit(f"source graph is not FP32 ({what} at {op.friendly_name})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("onnx", type=Path)
    ap.add_argument("tokenizer", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--model-id", help="default: the name of OUT")
    # Run-time precision; the NPU has no f32.
    ap.add_argument("--precision", default="f16", choices=["f16", "f32"])
    ap.add_argument("--pooling", default="cls", choices=["cls", "mean"])
    args = ap.parse_args()
    if args.batch < 1 or args.seq < 1:
        ap.error("--batch and --seq must be positive")
    model_id = args.model_id or args.out.resolve().name

    tokenizer = args.tokenizer.read_bytes()
    model = ov.Core().read_model(args.onnx)
    require_fp32(model)
    names = [i.get_any_name() for i in model.inputs]
    if sorted(names) != ["attention_mask", "input_ids"]:
        raise SystemExit(f"expected input_ids and attention_mask, got {names}")
    for port in model.inputs:
        if port.get_element_type() not in (ov.Type.i32, ov.Type.i64):
            raise SystemExit(
                f"{port.get_any_name()} must be i32 or i64, got {port.get_element_type()}"
            )
    model.reshape({n: [args.batch, args.seq] for n in names})
    states = model.get_results()[0].input_value(0)
    if states.get_element_type() != ov.Type.f32:
        raise SystemExit(f"first output must be f32, got {states.get_element_type()}")
    shape = states.get_partial_shape()
    if shape.rank.get_length() != 3:
        raise SystemExit(f"first output must be [batch, seq, hidden], got {shape}")
    if shape.is_dynamic or list(shape.to_shape())[:2] != [args.batch, args.seq]:
        raise SystemExit(
            f"first output must be [{args.batch}, {args.seq}, hidden], got {shape}"
        )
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
    (args.out / "tokenizer.json").write_bytes(tokenizer)
    (args.out / "npu-manifest.toml").write_text(
        f"model_id = {json.dumps(model_id, ensure_ascii=False)}\n"
        f'tokenizer_path = "tokenizer.json"\n'
        f'pooling = "{"graph" if args.pooling == "cls" else "mean"}"\n'
        f'executor = "openvino"\n'
        f'numerics = "openvino-{args.precision}"\n'
        f"hidden_dim = {hidden}\n"
        f"max_seq_len = {args.seq}\n\n"
        f"[[graphs]]\n"
        f"batch = {args.batch}\n"
        f"seq = {args.seq}\n"
        f'dtype = "{args.precision}"\n'
        f'file_name = "{name}"\n'
    )


if __name__ == "__main__":
    main()
