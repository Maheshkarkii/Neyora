"""Download and verify AI4Bharat IndicTrans2 distilled checkpoints for Neyora.

Reads authentication from the HF_TOKEN environment variable or an existing
Hugging Face CLI login. Never hardcode credentials in this script.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_BASE_DIR = REPO_ROOT / "backend" / "models" / "indictrans2"


@dataclass(frozen=True)
class ModelSpec:
    direction: str
    repo_id: str
    local_dir: Path
    required_files: tuple[str, ...]


COMMON_FILES = (
    "config.json",
    "generation_config.json",
    "configuration_indictrans.py",
    "modeling_indictrans.py",
    "tokenization_indictrans.py",
    "tokenizer_config.json",
    "dict.SRC.json",
    "dict.TGT.json",
    "model.SRC",
    "model.TGT",
    "model.safetensors",
)

MODELS: dict[str, ModelSpec] = {
    "en-indic": ModelSpec(
        direction="en-indic",
        repo_id="ai4bharat/indictrans2-en-indic-dist-200M",
        local_dir=MODELS_BASE_DIR / "en-indic",
        required_files=COMMON_FILES + ("special_tokens_map.json",),
    ),
    "indic-en": ModelSpec(
        direction="indic-en",
        repo_id="ai4bharat/indictrans2-indic-en-dist-200M",
        local_dir=MODELS_BASE_DIR / "indic-en",
        required_files=COMMON_FILES,
    ),
}


def verify_model(spec: ModelSpec) -> bool:
    print(f"\n[{spec.direction}] Checking {spec.local_dir}")
    missing: list[str] = []
    total_bytes = 0

    for filename in spec.required_files:
        file_path = spec.local_dir / filename
        if file_path.is_file() and file_path.stat().st_size > 0:
            total_bytes += file_path.stat().st_size
        else:
            missing.append(filename)

    if missing:
        print(f"  STATUS: INCOMPLETE ({len(missing)} missing file(s))")
        for filename in missing:
            print(f"    - missing: {filename}")
        return False

    print(f"  STATUS: OK ({total_bytes / (1024**2):.1f} MB verified)")
    return True


def download_model(spec: ModelSpec, include_pytorch_bin: bool) -> bool:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print(
            "ERROR: 'huggingface_hub' is not installed. "
            "Install it with: pip install huggingface_hub",
            file=sys.stderr,
        )
        return False

    spec.local_dir.mkdir(parents=True, exist_ok=True)
    ignore_patterns = [] if include_pytorch_bin else ["pytorch_model.bin"]
    token = os.environ.get("HF_TOKEN") or None

    print(f"\n[{spec.direction}] Downloading {spec.repo_id} -> {spec.local_dir}")
    if not include_pytorch_bin:
        print("  Excluding redundant pytorch_model.bin (using model.safetensors).")

    try:
        snapshot_download(
            repo_id=spec.repo_id,
            local_dir=str(spec.local_dir),
            ignore_patterns=ignore_patterns,
            token=token,
        )
    except Exception as exc:
        print(f"  ERROR downloading {spec.repo_id}: {exc}", file=sys.stderr)
        print(
            "  Ensure you have accepted the gated model terms on Hugging Face "
            f"(https://huggingface.co/{spec.repo_id}) and authenticated via "
            "HF_TOKEN or 'huggingface-cli login'.",
            file=sys.stderr,
        )
        return False

    return verify_model(spec)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download or verify Neyora's IndicTrans2 distilled checkpoints."
    )
    parser.add_argument(
        "--direction",
        choices=("en-indic", "indic-en", "both"),
        default="both",
        help="Which model direction to download or verify (default: both).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify local model files without downloading.",
    )
    parser.add_argument(
        "--include-pytorch-bin",
        action="store_true",
        help="Also download pytorch_model.bin in addition to model.safetensors.",
    )
    args = parser.parse_args()

    selected = (
        list(MODELS.values())
        if args.direction == "both"
        else [MODELS[args.direction]]
    )

    if args.verify:
        results = [verify_model(spec) for spec in selected]
        return 0 if all(results) else 1

    results = [
        download_model(spec, include_pytorch_bin=args.include_pytorch_bin)
        for spec in selected
    ]
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
