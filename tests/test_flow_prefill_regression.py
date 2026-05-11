from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from pocket_tts import TTSModel
from pocket_tts.models.tts_model import _import_model_state


ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "assets" / "config" / "runtime_manifest.json"
STATE_SPEC = ROOT / "assets" / "config" / "flow_state_spec.json"
ONNX_PATH = ROOT / "assets" / "onnx" / "flow_lm_prefill.onnx"
VOICE = ROOT / "assets" / "voices" / "default.safetensors"
OUTPUTS = ROOT / "outputs"


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _build_onnx_inputs_from_state(model_state: dict, state_spec: list[dict]) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    for item in state_spec:
        tensor = model_state[item["module_name"]][item["key"]].detach().cpu().numpy()
        target_shape = tuple(int(dim) for dim in item["shape"])
        if item["key"] == "offset":
            result[f"in_{item['name']}"] = tensor.astype(np.int64)
            continue

        padded = np.zeros(target_shape, dtype=tensor.dtype)
        if tensor.shape == padded.shape:
            padded[...] = tensor
        elif item["key"] == "cache" and tensor.ndim == 5 and padded.ndim == 5:
            padded[:, :, : tensor.shape[2], :, :] = tensor
        else:
            slices = tuple(slice(0, min(src, dst)) for src, dst in zip(tensor.shape, padded.shape, strict=True))
            padded[slices] = tensor[slices]
        result[f"in_{item['name']}"] = padded
    return result


def _get_valid_cache_length(model_state: dict, module_name: str) -> int:
    return int(model_state[module_name]["offset"].view(-1)[0].item())


def test_flow_prefill_regression() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    manifest = _load_json(MANIFEST)
    state_spec = _load_json(STATE_SPEC)
    text = "TUNIS, May 4 (Xinhua) -- The 40th Tunis International Book Fair concluded Sunday in Tunis,"

    model = TTSModel.load_model(language="english_2026-04")
    model_state = _import_model_state(VOICE, device=torch.device("cpu"))
    prepared = model.flow_lm.conditioner.prepare(text)
    token_np = prepared.tokens.detach().cpu().numpy()
    audio_conditioning = np.zeros((1, 0, model.flow_lm.dim), dtype=np.float32)

    current_end = model._flow_lm_current_end(model_state)
    model._expand_kv_cache(model_state, sequence_length=current_end + prepared.tokens.shape[1] + 8)

    model._run_flow_lm_and_increment_step(model_state=model_state, text_tokens=prepared.tokens)
    python_state = model_state

    initial_state = _import_model_state(VOICE, device=torch.device("cpu"))
    onnx_inputs = {
        "text_tokens": token_np.astype(np.int64),
        "audio_conditioning": audio_conditioning,
    }
    onnx_inputs.update(_build_onnx_inputs_from_state(initial_state, state_spec))

    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    output_names = [f"out_{item['name']}" for item in state_spec]
    onnx_outputs = session.run(output_names, onnx_inputs)

    metrics: dict[str, object] = {"tensors": []}
    max_mae = 0.0
    max_abs = 0.0
    for item, onnx_tensor in zip(state_spec, onnx_outputs, strict=True):
        py_np = python_state[item["module_name"]][item["key"]].detach().cpu().numpy()
        onnx_np = np.asarray(onnx_tensor)
        if item["key"] == "cache" and py_np.ndim == 5 and onnx_np.ndim == 5:
            valid_length = _get_valid_cache_length(python_state, item["module_name"])
            py_np = py_np[:, :, :valid_length, :, :]
            onnx_np = onnx_np[:, :, :valid_length, :, :]
        mae = float(np.mean(np.abs(py_np.astype(np.float64) - onnx_np.astype(np.float64))))
        abs_max = float(np.max(np.abs(py_np.astype(np.float64) - onnx_np.astype(np.float64))))
        max_mae = max(max_mae, mae)
        max_abs = max(max_abs, abs_max)
        metrics["tensors"].append(
            {
                "name": item["name"],
                "module_name": item["module_name"],
                "key": item["key"],
                "shape": list(py_np.shape),
                "mae": mae,
                "max_abs": abs_max,
            }
        )

    metrics["max_mae"] = max_mae
    metrics["max_abs"] = max_abs
    (OUTPUTS / "flow-prefill-regression-metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    assert max_mae <= 1.0e-6, metrics
    assert max_abs <= 2.0e-5, metrics


if __name__ == "__main__":
    test_flow_prefill_regression()
