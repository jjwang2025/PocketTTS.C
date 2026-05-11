from __future__ import annotations

import argparse
import base64
import shutil
import json
import os
from pathlib import Path
import sys

import torch
from sentencepiece import sentencepiece_model_pb2 as sp_pb2

from pocket_tts import TTSModel
from pocket_tts.utils.utils import download_if_necessary
from pocket_tts.models.tts_model import export_model_state

from onnx_wrappers import (
    FlowLMPrefillOnnxWrapper,
    FlowLMStepOnnxWrapper,
    MimiDecoderStepOnnxWrapper,
    VoiceEncoderOnnxWrapper,
    build_state_spec,
    make_zero_state_inputs,
    spec_to_metadata,
)


def _export_if_possible(
    module: torch.nn.Module,
    args: tuple[torch.Tensor, ...],
    output_path: Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]] | None = None,
    dynamic_shapes: object | None = None,
) -> str:
    try:
        module = module.eval()
        torch.onnx.export(
            module,
            args,
            output_path,
            input_names=input_names,
            output_names=output_names,
            opset_version=18,
            do_constant_folding=False,
            dynamic_axes=dynamic_axes,
            dynamic_shapes=dynamic_shapes,
        )
        return "exported"
    except Exception as ex:  # pragma: no cover - best effort bootstrap path
        message = str(ex).encode("ascii", errors="replace").decode("ascii")
        return f"pending: {type(ex).__name__}: {message}"


def _state_tensor_names(prefix: str, state_spec) -> list[str]:
    return [f"{prefix}_{item.name}" for item in state_spec]


def _static_shape_spec(shape: tuple[int, ...] | list[int]) -> dict[int, int]:
    return {index: int(dim) for index, dim in enumerate(shape)}


def _export_tokenizer_vocab(tokenizer_model_path: Path, output_path: Path) -> dict[str, int]:
    model = sp_pb2.ModelProto()
    model.ParseFromString(tokenizer_model_path.read_bytes())

    pieces: list[dict[str, object]] = []
    byte_fallback_ids: dict[str, int] = {}
    unk_id = -1
    bos_id = -1
    eos_id = -1
    pad_id = -1

    for index, piece in enumerate(model.pieces):
        piece_type = int(piece.type)
        if piece_type == 1:
            pieces.append(
                {
                    "id": index,
                    "score": float(piece.score),
                    "piece_base64": base64.b64encode(piece.piece.encode("utf-8")).decode("ascii"),
                }
            )
        elif piece_type == 6 and piece.piece.startswith("<0x") and piece.piece.endswith(">"):
            byte_fallback_ids[str(int(piece.piece[3:5], 16))] = index
        elif piece_type == 2:
            unk_id = index
        elif piece_type == 3:
            if piece.piece == "<s>":
                bos_id = index
            elif piece.piece == "</s>":
                eos_id = index
            elif piece.piece == "<pad>":
                pad_id = index

    exported = {
        "normalizer": {
            "add_dummy_prefix": bool(model.normalizer_spec.add_dummy_prefix),
            "remove_extra_whitespaces": bool(model.normalizer_spec.remove_extra_whitespaces),
            "escape_whitespaces": bool(model.normalizer_spec.escape_whitespaces),
        },
        "unk_id": unk_id,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "pad_id": pad_id,
        "pieces": pieces,
        "byte_fallback_ids": byte_fallback_ids,
    }
    output_path.write_text(json.dumps(exported, indent=2) + "\n", encoding="utf-8")
    return {"unk_id": unk_id, "bos_id": bos_id, "eos_id": eos_id, "pad_id": pad_id}


def main() -> None:
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Bootstrap exporter for PocketTTS.C split ONNX graphs and runtime metadata."
    )
    parser.add_argument("--language", default="english_2026-04")
    parser.add_argument("--output-dir", default="PocketTTS.C/assets")
    parser.add_argument(
        "--voice",
        default="anna",
        help="Voice name or audio path used to produce a default exported voice-state.",
    )
    parser.add_argument(
        "--cache-length",
        type=int,
        default=4096,
        help="Reference cache capacity used when tracing ONNX wrappers.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    onnx_dir = output_dir / "onnx"
    voices_dir = output_dir / "voices"
    config_dir = output_dir / "config"

    onnx_dir.mkdir(parents=True, exist_ok=True)
    voices_dir.mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)

    model = TTSModel.load_model(language=args.language)
    model.eval()
    voice_state = model.get_state_for_audio_prompt(args.voice)
    export_model_state(voice_state, voices_dir / "default.safetensors")
    tokenizer_source = download_if_necessary(model.config.flow_lm.lookup_table.tokenizer_path)
    tokenizer_dest = config_dir / "tokenizer.model"
    shutil.copyfile(tokenizer_source, tokenizer_dest)
    tokenizer_ids = _export_tokenizer_vocab(tokenizer_dest, config_dir / "tokenizer_vocab.json")

    flow_state_spec = build_state_spec(
        model.flow_lm, batch_size=1, sequence_length=args.cache_length
    )
    mimi_state_spec = build_state_spec(model.mimi, batch_size=1, sequence_length=args.cache_length)

    voice_encoder = VoiceEncoderOnnxWrapper(model)
    flow_prefill = FlowLMPrefillOnnxWrapper(model, flow_state_spec)
    flow_step = FlowLMStepOnnxWrapper(
        model,
        flow_state_spec,
        lsd_decode_steps=model.lsd_decode_steps,
        temp=model.temp,
        noise_clamp=model.noise_clamp,
        eos_threshold=model.eos_threshold,
    )
    mimi_step = MimiDecoderStepOnnxWrapper(
        model,
        mimi_state_spec,
        mimi_steps_per_latent=int(model.mimi.encoder_frame_rate / model.mimi.frame_rate),
    )

    dummy_audio = torch.zeros((1, 1, model.sample_rate), dtype=torch.float32)
    dummy_text_tokens = torch.ones((1, 8), dtype=torch.int64)
    dummy_audio_conditioning = torch.zeros((1, 4, model.flow_lm.dim), dtype=model.flow_lm.dtype)
    dummy_backbone = torch.full((1, 1, model.flow_lm.ldim), float("nan"), dtype=model.flow_lm.dtype)
    flow_state_inputs = make_zero_state_inputs(flow_state_spec)
    mimi_state_inputs = make_zero_state_inputs(mimi_state_spec)

    voice_encoder_status = _export_if_possible(
        voice_encoder,
        (dummy_audio,),
        onnx_dir / "voice_encoder.onnx",
        input_names=["audio"],
        output_names=["voice_conditioning"],
        dynamic_shapes=({0: 1, 1: 1, 2: torch.export.Dim("audio_samples", min=2400, max=720000)},),
    )
    flow_prefill_status = _export_if_possible(
        flow_prefill,
        (dummy_text_tokens, dummy_audio_conditioning, *flow_state_inputs),
        onnx_dir / "flow_lm_prefill.onnx",
        input_names=[
            "text_tokens",
            "audio_conditioning",
            *_state_tensor_names("in", flow_state_spec),
        ],
        output_names=_state_tensor_names("out", flow_state_spec),
        dynamic_shapes=(
            {0: 1, 1: torch.export.Dim("text_tokens", min=1, max=256)},
            {0: 1, 1: torch.export.Dim("conditioning_frames", min=0, max=256)},
            tuple(_static_shape_spec(item.shape) for item in flow_state_spec),
        ),
    )
    flow_step_status = _export_if_possible(
        flow_step,
        (dummy_backbone, *flow_state_inputs),
        onnx_dir / "flow_lm_step.onnx",
        input_names=[
            "backbone_input_latents",
            *_state_tensor_names("in", flow_state_spec),
        ],
        output_names=[
            "next_latent",
            "is_eos",
            *_state_tensor_names("out", flow_state_spec),
        ],
    )
    mimi_step_status = _export_if_possible(
        mimi_step,
        (dummy_backbone, *mimi_state_inputs),
        onnx_dir / "mimi_decoder_step.onnx",
        input_names=["latent_frame", *_state_tensor_names("in", mimi_state_spec)],
        output_names=["audio_chunk", *_state_tensor_names("out", mimi_state_spec)],
    )

    (config_dir / "flow_state_spec.json").write_text(
        json.dumps(spec_to_metadata(flow_state_spec), indent=2) + "\n", encoding="utf-8"
    )
    (config_dir / "mimi_state_spec.json").write_text(
        json.dumps(spec_to_metadata(mimi_state_spec), indent=2) + "\n", encoding="utf-8"
    )

    manifest = {
        "schema_version": 1,
        "language": args.language,
        "sample_rate": model.sample_rate,
        "model_recommended_frames_after_eos": model.model_recommended_frames_after_eos,
        "pad_with_spaces_for_short_inputs": model.pad_with_spaces_for_short_inputs,
        "remove_semicolons": model.remove_semicolons,
        "tokenizer": {
            "type": "sentencepiece",
            "path": "tokenizer.model",
            "vocab_path": "tokenizer_vocab.json",
            "vocab_size": 4000,
            **tokenizer_ids,
        },
        "export_strategy": "split_graphs",
        "status": "bootstrap",
        "graphs": {
            "voice_encoder": {"path": "../onnx/voice_encoder.onnx", "status": voice_encoder_status},
            "flow_lm_prefill": {
                "path": "../onnx/flow_lm_prefill.onnx",
                "status": flow_prefill_status,
            },
            "flow_lm_step": {"path": "../onnx/flow_lm_step.onnx", "status": flow_step_status},
            "mimi_decoder_step": {
                "path": "../onnx/mimi_decoder_step.onnx",
                "status": mimi_step_status,
            },
        },
        "default_voice_state": "../voices/default.safetensors",
        "state_specs": {"flow_lm": "flow_state_spec.json", "mimi": "mimi_state_spec.json"},
        "notes": [
            "This script exports runtime metadata, state specs, and a default voice state.",
            "Graph export is attempted best-effort and may remain pending depending on operator/export support.",
        ],
    }

    (config_dir / "runtime_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Wrote {config_dir / 'runtime_manifest.json'}")
    print(f"Wrote {config_dir / 'flow_state_spec.json'}")
    print(f"Wrote {config_dir / 'mimi_state_spec.json'}")
    print(f"Wrote {config_dir / 'tokenizer.model'}")
    print(f"Wrote {config_dir / 'tokenizer_vocab.json'}")
    print(f"Wrote {voices_dir / 'default.safetensors'}")
    print(f"voice_encoder: {voice_encoder_status}")
    print(f"flow_lm_prefill: {flow_prefill_status}")
    print(f"flow_lm_step: {flow_step_status}")
    print(f"mimi_decoder_step: {mimi_step_status}")


if __name__ == "__main__":
    main()
