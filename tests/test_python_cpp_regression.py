from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.io import wavfile

from pocket_tts import TTSModel


ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
MANIFEST = ROOT / "assets" / "config" / "runtime_manifest.json"
VOICE = ROOT / "assets" / "voices" / "default.safetensors"
CLI = ROOT / "build" / "bin" / "Release" / "pocket_tts_cli.exe"


def _frame_rms(audio: np.ndarray, frame: int = 512, hop: int = 256) -> np.ndarray:
    values: list[float] = []
    for index in range(0, max(1, len(audio) - frame + 1), hop):
        chunk = audio[index : index + frame]
        if len(chunk) < frame:
            break
        values.append(float(np.sqrt(np.mean(chunk * chunk))))
    return np.asarray(values, dtype=np.float64)


def test_python_cpp_regression() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    text = "PocketTTS regression comparison sample."

    model = TTSModel.load_model(language="english_2026-04")
    voice_state = model.get_state_for_audio_prompt(str(VOICE))
    py_audio = model.generate_audio(voice_state, text, frames_after_eos=2, copy_state=True)
    py_audio_np = py_audio.detach().cpu().numpy().astype(np.float32)

    py_path = OUTPUTS / "python-regression.wav"
    cpp_path = OUTPUTS / "cpp-regression.wav"
    wavfile.write(py_path, model.sample_rate, np.clip(py_audio_np, -1.0, 1.0))

    subprocess.run(
        [
            str(CLI),
            "--text",
            text,
            "--manifest",
            str(MANIFEST),
            "--voice-path",
            str(VOICE),
            "--output",
            str(cpp_path),
        ],
        check=True,
    )

    py_wave, py_sr = sf.read(py_path)
    cpp_wave, cpp_sr = sf.read(cpp_path)

    assert py_sr == cpp_sr == 24000

    aligned = min(len(py_wave), len(cpp_wave))
    assert aligned > 0
    py_wave = py_wave[:aligned]
    cpp_wave = cpp_wave[:aligned]

    py_spec = np.abs(np.fft.rfft(py_wave[:8192] if aligned >= 8192 else np.pad(py_wave, (0, 8192 - aligned))))
    cpp_spec = np.abs(
        np.fft.rfft(cpp_wave[:8192] if aligned >= 8192 else np.pad(cpp_wave, (0, 8192 - aligned)))
    )
    spec_corr = float(np.corrcoef(np.log1p(py_spec), np.log1p(cpp_spec))[0, 1])

    py_rms = float(np.sqrt(np.mean(py_wave * py_wave)))
    cpp_rms = float(np.sqrt(np.mean(cpp_wave * cpp_wave)))
    rms_ratio = cpp_rms / max(py_rms, 1.0e-8)

    py_energy = _frame_rms(py_wave)
    cpp_energy = _frame_rms(cpp_wave)
    m = min(len(py_energy), len(cpp_energy))
    energy_corr = float(np.corrcoef(py_energy[:m], cpp_energy[:m])[0, 1]) if m > 1 else 0.0

    metrics = {
        "spec_corr": spec_corr,
        "energy_corr": energy_corr,
        "rms_ratio": rms_ratio,
        "aligned_samples": aligned,
    }
    (ROOT / "outputs" / "python-cpp-regression-metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    assert spec_corr >= 0.50, metrics
    assert 0.50 <= rms_ratio <= 1.50, metrics


if __name__ == "__main__":
    test_python_cpp_regression()
