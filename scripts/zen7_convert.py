#!/usr/bin/env python3
"""Convert a published Zen 7 checkpoint directory to the Zen 7 standard (docs/zen7.md).

    python3 scripts/zen7_convert.py SRC DST [--rename-code] [--flip-config]

Weights are never touched: large files are symlinked, every other file is copied or rewritten.

  (default)       prose only: README*.md, chat_template.jinja comments, manifest strings.
  --rename-code   `*_<base>.py` -> `zen7_*.py`, `Zen7*` tokenizer/processor classes, `auto_map`,
                  `tokenizer_class`, `processor_class`. Needs `trust_remote_code` consumers to
                  resolve `auto_map`, which they do.
  --flip-config   `config.json` model_type / architectures (+ nested) become `zen7` /
                  `Zen7ForCausalLM`. Breaks every consumer that selects its model class from
                  those keys until it registers Zen 7 (docs/zen7.md, "Future").

This file is one of two that spell the base's names, because converting needs them
(the other is hanzo-engine/src/legacy.rs).
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

MODIFIED = "# Modified by Hanzo AI, Inc. and Zoo Labs Foundation. Original distributed under Apache-2.0.\n"
WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".bin", ".model")
CODE_FILES = {
    "encoding_qwen4.py": "encoding_zen7.py",
    "tokenization_qwen4.py": "tokenization_zen7.py",
    "processing_qwen4.py": "processing_zen7.py",
    "qwen4_detector.py": "zen7_detector.py",
    "test_tokenization_qwen4.py": "test_tokenization_zen7.py",
}
# Identifiers first, then the module names, then prose.
CODE_SUBS = [
    ("Qwen4VLProcessor", "Zen7Processor"),
    ("Qwen4ChatEncoder", "Zen7ChatEncoder"),
    ("Qwen4Tokenizer", "Zen7Tokenizer"),
    ("Qwen4Detector", "Zen7Detector"),
    ("qwen4_detector", "zen7_detector"),
    ("encoding_qwen4", "encoding_zen7"),
    ("tokenization_qwen4", "tokenization_zen7"),
    ("processing_qwen4", "processing_zen7"),
    ("Tokenizer-Qwen4", "Tokenizer-Zen7"),
]
PROSE_SUBS = [("Qwen3.8 BPE", "Zen 7 BPE"), ("Qwen4's", "Zen 7's"), ("Qwen4", "Zen 7"), ("qwen4", "zen7")]
CONFIG_KEYS = {
    "model_type": {"qwen4_moe": "zen7", "qwen4_moe_text": "zen7_text", "qwen4_moe_vision": "zen7_vision"},
}


def sub(text, pairs):
    for a, b in pairs:
        text = text.replace(a, b)
    return text


def flip_config(cfg):
    cfg["architectures"] = ["Zen7ForCausalLM"]
    for node in (cfg, cfg.get("text_config", {}), cfg.get("vision_config", {})):
        mt = node.get("model_type")
        if mt in CONFIG_KEYS["model_type"]:
            node["model_type"] = CONFIG_KEYS["model_type"][mt]
    rel = cfg.get("zen7_release")
    if rel:
        rel["architecture"] = "Zen7ForCausalLM"
        rel.pop("compatible_architecture", None)
    return cfg


def convert(src: Path, dst: Path, rename_code: bool, flip: bool):
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(p for p in src.rglob("*") if p.is_file()):
        rel = f.relative_to(src)
        name = f.name
        # Attribution files keep the base's name by design.
        if name in ("LICENSE", "NOTICE") or name.endswith(WEIGHT_SUFFIXES):
            out = dst / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            if name.endswith(WEIGHT_SUFFIXES):
                out.symlink_to(f.resolve())
            else:
                shutil.copy2(f, out)
            continue
        text = f.read_text(encoding="utf-8")
        if name.endswith(".py"):
            if not rename_code:
                shutil.copy2(f, dst / rel)
                continue
            text = sub(sub(text, CODE_SUBS), PROSE_SUBS)
            if not text.startswith(MODIFIED):
                text = MODIFIED + text
            rel = rel.with_name(CODE_FILES.get(name, name))
        elif name.endswith(".md") or name.endswith(".jinja"):
            text = sub(text, CODE_SUBS if rename_code else [])
            text = sub(text, PROSE_SUBS)
        elif name.endswith(".json"):
            if name == "config.json":
                cfg = json.loads(text)
                if flip:
                    cfg = flip_config(cfg)
                text = json.dumps(cfg, indent=2, ensure_ascii=False) + "\n"
            elif rename_code and name in (
                "tokenizer_config.json", "processor_config.json",
                "preprocessor_config.json", "video_preprocessor_config.json",
            ):
                text = sub(text, CODE_SUBS)
            else:
                text = sub(text, [("qwen4", "base"), ("Qwen4", "Base")]) if name.endswith("manifest.json") else text
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--rename-code", action="store_true")
    ap.add_argument("--flip-config", action="store_true")
    a = ap.parse_args()
    if a.dst.exists() and any(a.dst.iterdir()):
        sys.exit(f"{a.dst} is not empty")
    convert(a.src, a.dst, a.rename_code, a.flip_config)


if __name__ == "__main__":
    main()
