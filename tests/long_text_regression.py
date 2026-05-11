from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal
from scipy.io import wavfile

from pocket_tts import TTSModel


ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT.parent
OUTPUTS = ROOT / "outputs"
MANIFEST = ROOT / "assets" / "config" / "runtime_manifest.json"
VOICE = ROOT / "assets" / "voices" / "default.safetensors"
CLI = ROOT / "build" / "bin" / "Release" / "pocket_tts_cli.exe"
TEXT_PATH = REPO_ROOT / "news_text.txt"


def _wav_duration_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as wav:
        return wav.getnframes() / wav.getframerate()


def _resample_to_length(signal: np.ndarray, target_length: int) -> np.ndarray:
    if target_length <= 0:
        return np.zeros((0,), dtype=np.float32)
    if signal.size == 0:
        return np.zeros((target_length,), dtype=np.float32)
    if signal.size == target_length:
        return signal.astype(np.float32, copy=False)
    src_x = np.linspace(0.0, 1.0, num=signal.size, endpoint=False)
    dst_x = np.linspace(0.0, 1.0, num=target_length, endpoint=False)
    return np.interp(dst_x, src_x, signal).astype(np.float32)


def _frame_rms(audio: np.ndarray, frame: int = 2048, hop: int = 512) -> np.ndarray:
    values: list[float] = []
    if audio.size < frame:
        padded = np.pad(audio, (0, max(0, frame - audio.size)))
        return np.asarray([float(np.sqrt(np.mean(padded * padded)))], dtype=np.float64)
    for index in range(0, audio.size - frame + 1, hop):
        chunk = audio[index : index + frame]
        values.append(float(np.sqrt(np.mean(chunk * chunk))))
    return np.asarray(values, dtype=np.float64)


def _resample_feature_2d(feature: np.ndarray, target_frames: int) -> np.ndarray:
    if feature.shape[1] == target_frames:
        return feature.astype(np.float32, copy=False)
    src_x = np.linspace(0.0, 1.0, num=feature.shape[1], endpoint=False)
    dst_x = np.linspace(0.0, 1.0, num=target_frames, endpoint=False)
    result = np.empty((feature.shape[0], target_frames), dtype=np.float32)
    for row in range(feature.shape[0]):
        result[row] = np.interp(dst_x, src_x, feature[row]).astype(np.float32)
    return result


def _envelope_corr(a: np.ndarray, b: np.ndarray, target_bins: int = 256) -> float:
    a_env = _frame_rms(a)
    b_env = _frame_rms(b)
    a_env = _resample_to_length(a_env.astype(np.float32), target_bins)
    b_env = _resample_to_length(b_env.astype(np.float32), target_bins)
    return float(np.corrcoef(a_env, b_env)[0, 1])


def _long_spectrogram_corr(
    a: np.ndarray,
    b: np.ndarray,
    sample_rate: int,
    n_fft: int = 1024,
    hop: int = 256,
    target_frames: int = 256,
    max_freq_bins: int = 128,
) -> float:
    _, _, a_spec = signal.stft(a, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop, boundary=None)
    _, _, b_spec = signal.stft(b, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop, boundary=None)
    a_log = np.log1p(np.abs(a_spec)).astype(np.float32)
    b_log = np.log1p(np.abs(b_spec)).astype(np.float32)
    a_log = a_log[:max_freq_bins]
    b_log = b_log[:max_freq_bins]
    a_log = _resample_feature_2d(a_log, target_frames)
    b_log = _resample_feature_2d(b_log, target_frames)
    return float(np.corrcoef(a_log.reshape(-1), b_log.reshape(-1))[0, 1])


def _content_similarity(reference_path: Path, candidate_path: Path) -> dict[str, float]:
    ref_audio, ref_sr = sf.read(reference_path)
    cand_audio, cand_sr = sf.read(candidate_path)
    if ref_audio.ndim > 1:
        ref_audio = ref_audio[:, 0]
    if cand_audio.ndim > 1:
        cand_audio = cand_audio[:, 0]
    if ref_sr != cand_sr:
        raise ValueError(f"Sample rate mismatch: {ref_sr} vs {cand_sr}")

    target_length = max(ref_audio.size, cand_audio.size)
    ref_norm = _resample_to_length(np.asarray(ref_audio, dtype=np.float32), target_length)
    cand_norm = _resample_to_length(np.asarray(cand_audio, dtype=np.float32), target_length)

    energy_corr = _envelope_corr(ref_norm, cand_norm)
    log_spectral_corr = _long_spectrogram_corr(ref_norm, cand_norm, ref_sr)
    return {
        "energy_corr": energy_corr,
        "log_spectral_corr": log_spectral_corr,
    }


def main() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    text = TEXT_PATH.read_text(encoding="utf-8")
    seeds = [0, 1, 2]

    model = TTSModel.load_model(language="english_2026-04")
    voice_state = model.get_state_for_audio_prompt(str(VOICE))

    python_runs: list[dict[str, object]] = []
    python_durations: list[float] = []
    python_samples: list[int] = []
    for seed in seeds:
        torch = __import__("torch")
        torch.manual_seed(seed)
        audio = model.generate_audio(voice_state, text, copy_state=True)
        audio_np = audio.detach().cpu().numpy().astype(np.float32)
        out_path = OUTPUTS / f"python-news-seed-{seed}.wav"
        wavfile.write(out_path, model.sample_rate, np.clip(audio_np, -1.0, 1.0))
        duration = float(audio_np.size / model.sample_rate)
        python_runs.append(
            {
                "seed": seed,
                "path": str(out_path),
                "samples": int(audio_np.size),
                "seconds": duration,
            }
        )
        python_durations.append(duration)
        python_samples.append(int(audio_np.size))

    cpp_path = OUTPUTS / "cpp-news-current.wav"
    subprocess.run(
        [
            str(CLI),
            "--text-file",
            str(TEXT_PATH),
            "--manifest",
            str(MANIFEST),
            "--voice-path",
            str(VOICE),
            "--output",
            str(cpp_path),
        ],
        cwd=ROOT,
        check=True,
    )
    cpp_seconds = _wav_duration_seconds(cpp_path)
    with wave.open(str(cpp_path), "rb") as wav:
        cpp_samples = int(wav.getnframes())

    content_similarity_runs: list[dict[str, object]] = []
    energy_corrs: list[float] = []
    log_spectral_corrs: list[float] = []
    for run in python_runs:
        similarity = _content_similarity(Path(run["path"]), cpp_path)
        content_similarity_runs.append(
            {
                "seed": run["seed"],
                **similarity,
            }
        )
        energy_corrs.append(similarity["energy_corr"])
        log_spectral_corrs.append(similarity["log_spectral_corr"])

    metrics = {
        "text_path": str(TEXT_PATH),
        "voice_path": str(VOICE),
        "python_runs": python_runs,
        "python_summary": {
            "min_seconds": float(min(python_durations)),
            "max_seconds": float(max(python_durations)),
            "mean_seconds": float(sum(python_durations) / len(python_durations)),
            "min_samples": int(min(python_samples)),
            "max_samples": int(max(python_samples)),
            "mean_samples": float(sum(python_samples) / len(python_samples)),
        },
        "cpp_run": {
            "path": str(cpp_path),
            "samples": cpp_samples,
            "seconds": cpp_seconds,
        },
        "cpp_vs_python": {
            "within_python_min_max": bool(min(python_durations) <= cpp_seconds <= max(python_durations)),
            "delta_vs_python_mean_seconds": float(cpp_seconds - (sum(python_durations) / len(python_durations))),
            "delta_vs_python_min_seconds": float(cpp_seconds - min(python_durations)),
            "delta_vs_python_max_seconds": float(cpp_seconds - max(python_durations)),
        },
        "content_similarity": {
            "runs": content_similarity_runs,
            "energy_corr": {
                "min": float(min(energy_corrs)),
                "max": float(max(energy_corrs)),
                "mean": float(sum(energy_corrs) / len(energy_corrs)),
            },
            "log_spectral_corr": {
                "min": float(min(log_spectral_corrs)),
                "max": float(max(log_spectral_corrs)),
                "mean": float(sum(log_spectral_corrs) / len(log_spectral_corrs)),
            },
        },
    }

    output_path = OUTPUTS / "long-text-regression-metrics.json"
    output_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(output_path)


if __name__ == "__main__":
    main()
