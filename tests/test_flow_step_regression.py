from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from pocket_tts import TTSModel
from pocket_tts.models.tts_model import _import_model_state


ROOT = Path(__file__).resolve().parent.parent
STATE_SPEC = ROOT / "assets" / "config" / "flow_state_spec.json"
PREFILL_ONNX = ROOT / "assets" / "onnx" / "flow_lm_prefill.onnx"
STEP_ONNX = ROOT / "assets" / "onnx" / "flow_lm_step.onnx"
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


def test_flow_step_regression() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    state_spec = _load_json(STATE_SPEC)
    text = "TUNIS, May 4 (Xinhua) -- The 40th Tunis International Book Fair concluded Sunday in Tunis,"

    model = TTSModel.load_model(language="english_2026-04")
    prepared = model.flow_lm.conditioner.prepare(text)

    python_state = _import_model_state(VOICE, device=torch.device("cpu"))
    current_end = model._flow_lm_current_end(python_state)
    model._expand_kv_cache(python_state, sequence_length=current_end + prepared.tokens.shape[1] + 8)
    model._run_flow_lm_and_increment_step(model_state=python_state, text_tokens=prepared.tokens)

    torch.manual_seed(1234)
    backbone_input = torch.full((1, 1, model.flow_lm.ldim), float("nan"), dtype=model.flow_lm.dtype)
    py_next_latent, py_is_eos = model._run_flow_lm_and_increment_step(
        model_state=python_state, backbone_input_latents=backbone_input
    )

    onnx_state = _import_model_state(VOICE, device=torch.device("cpu"))
    prefill_session = ort.InferenceSession(str(PREFILL_ONNX), providers=["CPUExecutionProvider"])
    prefill_inputs = {
        "text_tokens": prepared.tokens.detach().cpu().numpy().astype(np.int64),
        "audio_conditioning": np.zeros((1, 0, model.flow_lm.dim), dtype=np.float32),
    }
    prefill_inputs.update(_build_onnx_inputs_from_state(onnx_state, state_spec))
    prefill_output_names = [f"out_{item['name']}" for item in state_spec]
    prefill_outputs = prefill_session.run(prefill_output_names, prefill_inputs)

    step_inputs = {
        "backbone_input_latents": backbone_input.detach().cpu().numpy().astype(np.float32),
    }
    for item, value in zip(state_spec, prefill_outputs, strict=True):
        step_inputs[f"in_{item['name']}"] = value

    torch.manual_seed(1234)
    step_session = ort.InferenceSession(str(STEP_ONNX), providers=["CPUExecutionProvider"])
    step_output_names = ["next_latent", "is_eos", *prefill_output_names]
    step_outputs = step_session.run(step_output_names, step_inputs)

    onnx_next_latent = np.asarray(step_outputs[0])
    onnx_is_eos = np.asarray(step_outputs[1])

    py_next_latent_np = py_next_latent.detach().cpu().numpy()
    py_is_eos_np = py_is_eos.detach().cpu().numpy()
    latent_mae = float(
        np.mean(np.abs(py_next_latent_np.astype(np.float64) - onnx_next_latent.astype(np.float64)))
    )
    latent_max_abs = float(
        np.max(np.abs(py_next_latent_np.astype(np.float64) - onnx_next_latent.astype(np.float64)))
    )
    eos_equal = bool(np.array_equal(py_is_eos_np, onnx_is_eos))

    state_metrics: list[dict[str, object]] = []
    max_state_mae = 0.0
    max_state_abs = 0.0
    for item, onnx_tensor in zip(state_spec, step_outputs[2:], strict=True):
        py_np = python_state[item["module_name"]][item["key"]].detach().cpu().numpy()
        onnx_np = np.asarray(onnx_tensor)
        if item["key"] == "cache" and py_np.ndim == 5 and onnx_np.ndim == 5:
            valid_length = _get_valid_cache_length(python_state, item["module_name"])
            py_np = py_np[:, :, :valid_length, :, :]
            onnx_np = onnx_np[:, :, :valid_length, :, :]
        mae = float(np.mean(np.abs(py_np.astype(np.float64) - onnx_np.astype(np.float64))))
        abs_max = float(np.max(np.abs(py_np.astype(np.float64) - onnx_np.astype(np.float64))))
        max_state_mae = max(max_state_mae, mae)
        max_state_abs = max(max_state_abs, abs_max)
        state_metrics.append(
            {
                "name": item["name"],
                "module_name": item["module_name"],
                "key": item["key"],
                "mae": mae,
                "max_abs": abs_max,
            }
        )

    metrics = {
        "latent_mae": latent_mae,
        "latent_max_abs": latent_max_abs,
        "eos_equal": eos_equal,
        "max_state_mae": max_state_mae,
        "max_state_abs": max_state_abs,
        "state_metrics": state_metrics,
    }
    (OUTPUTS / "flow-step-regression-metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    assert eos_equal, metrics
    assert max_state_abs <= 2.0e-5, metrics


if __name__ == "__main__":
    test_flow_step_regression()
