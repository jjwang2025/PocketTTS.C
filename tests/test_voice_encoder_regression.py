from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from pocket_tts import TTSModel


ROOT = Path(__file__).resolve().parent.parent
ONNX_PATH = ROOT / "assets" / "onnx" / "voice_encoder.onnx"
OUTPUTS = ROOT / "outputs"


def test_voice_encoder_regression() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)

    sample_rate = 24000
    t = np.arange(sample_rate, dtype=np.float32) / sample_rate
    audio = (0.1 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)[None, None, :]

    model = TTSModel.load_model(language="english_2026-04")
    conditioning = model._encode_audio(torch.from_numpy(audio))
    if model.flow_lm.insert_bos_before_voice:
        conditioning = torch.cat([model.flow_lm.bos_before_voice, conditioning], dim=1)
    conditioning_np = conditioning.detach().cpu().numpy()

    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    onnx_output = session.run(["voice_conditioning"], {"audio": audio})[0]

    mae = float(np.mean(np.abs(conditioning_np - onnx_output)))
    max_abs = float(np.max(np.abs(conditioning_np - onnx_output)))
    corr = float(np.corrcoef(conditioning_np.reshape(-1), onnx_output.reshape(-1))[0, 1])

    metrics = {
        "mae": mae,
        "max_abs": max_abs,
        "corr": corr,
        "shape": list(conditioning_np.shape),
    }
    (OUTPUTS / "voice-encoder-regression-metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    assert conditioning_np.shape == onnx_output.shape, metrics
    assert mae <= 1.0e-6, metrics
    assert max_abs <= 1.0e-5, metrics
    assert corr >= 0.999999, metrics


if __name__ == "__main__":
    test_voice_encoder_regression()
