from __future__ import annotations

import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
CLI = ROOT / "build" / "bin" / "Release" / "pocket_tts_cli.exe"
MANIFEST = ROOT / "assets" / "config" / "runtime_manifest.json"
VOICE = ROOT / "assets" / "voices" / "default.safetensors"
OUTPUTS = ROOT / "outputs"


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(CLI), *args],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def test_failure_cases() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)

    missing_manifest = ROOT / "assets" / "config" / "missing-runtime-manifest.json"
    result = _run_cli(
        "--text",
        "Failure case manifest test.",
        "--manifest",
        str(missing_manifest),
        "--voice-path",
        str(VOICE),
        "--output",
        str(OUTPUTS / "should-not-exist.wav"),
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert "Failed to open file:" in result.stderr, result.stderr

    broken_manifest = ROOT / "assets" / "config" / "runtime_manifest_missing_tokenizer_vocab.json"
    manifest_data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest_data["tokenizer"]["vocab_path"] = "missing-tokenizer-vocab.json"
    broken_manifest.write_text(json.dumps(manifest_data, indent=2) + "\n", encoding="utf-8")
    try:
        result = _run_cli(
            "--text",
            "Failure case tokenizer vocab test.",
            "--manifest",
            str(broken_manifest),
            "--voice-path",
            str(VOICE),
            "--output",
            str(OUTPUTS / "should-not-exist-2.wav"),
        )
        assert result.returncode != 0, result.stdout + result.stderr
        assert "Failed to open file:" in result.stderr, result.stderr
        assert "missing-tokenizer-vocab.json" in result.stderr, result.stderr
    finally:
        if broken_manifest.exists():
            broken_manifest.unlink()

    malformed_vocab = ROOT / "assets" / "config" / "malformed-tokenizer-vocab.json"
    broken_manifest_with_bad_vocab = ROOT / "assets" / "config" / "runtime_manifest_bad_tokenizer_vocab.json"
    malformed_vocab.write_text('{"pieces": []}\n', encoding="utf-8")
    manifest_data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest_data["tokenizer"]["vocab_path"] = malformed_vocab.name
    broken_manifest_with_bad_vocab.write_text(json.dumps(manifest_data, indent=2) + "\n", encoding="utf-8")
    try:
        result = _run_cli(
            "--text",
            "Failure case malformed tokenizer vocab test.",
            "--manifest",
            str(broken_manifest_with_bad_vocab),
            "--voice-path",
            str(VOICE),
            "--output",
            str(OUTPUTS / "should-not-exist-3.wav"),
        )
        assert result.returncode != 0, result.stdout + result.stderr
        assert "Missing JSON key:" in result.stderr, result.stderr
        assert "unk_id" in result.stderr, result.stderr
    finally:
        if malformed_vocab.exists():
            malformed_vocab.unlink()
        if broken_manifest_with_bad_vocab.exists():
            broken_manifest_with_bad_vocab.unlink()

    bad_wav = OUTPUTS / "bad-prompt.wav"
    bad_wav.write_text("this is not a wav file\n", encoding="utf-8")
    try:
        result = _run_cli(
            "--text",
            "Failure case malformed wav prompt test.",
            "--manifest",
            str(MANIFEST),
            "--voice-path",
            str(VOICE),
            "--voice-audio",
            str(bad_wav),
            "--output",
            str(OUTPUTS / "should-not-exist-4.wav"),
        )
        assert result.returncode != 0, result.stdout + result.stderr
        assert "Unsupported wav file:" in result.stderr, result.stderr
        assert bad_wav.name in result.stderr, result.stderr
    finally:
        if bad_wav.exists():
            bad_wav.unlink()

    bad_voice_state = OUTPUTS / "bad-voice-state.safetensors"
    bad_voice_state.write_text("not a safetensors file\n", encoding="utf-8")
    try:
        result = _run_cli(
            "--text",
            "Failure case malformed voice state test.",
            "--manifest",
            str(MANIFEST),
            "--voice-path",
            str(bad_voice_state),
            "--output",
            str(OUTPUTS / "should-not-exist-5.wav"),
        )
        assert result.returncode != 0, result.stdout + result.stderr
        assert "Invalid safetensors file:" in result.stderr, result.stderr
    finally:
        if bad_voice_state.exists():
            bad_voice_state.unlink()

    broken_manifest_with_missing_onnx = ROOT / "assets" / "config" / "runtime_manifest_missing_onnx.json"
    manifest_data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest_data["graphs"]["flow_lm_step"]["path"] = "../onnx/missing-flow-lm-step.onnx"
    broken_manifest_with_missing_onnx.write_text(
        json.dumps(manifest_data, indent=2) + "\n", encoding="utf-8"
    )
    try:
        result = _run_cli(
            "--text",
            "Failure case missing onnx test.",
            "--manifest",
            str(broken_manifest_with_missing_onnx),
            "--voice-path",
            str(VOICE),
            "--output",
            str(OUTPUTS / "should-not-exist-6.wav"),
        )
        assert result.returncode != 0, result.stdout + result.stderr
        assert "Required ONNX file not found:" in result.stderr, result.stderr
        assert "missing-flow-lm-step.onnx" in result.stderr, result.stderr
    finally:
        if broken_manifest_with_missing_onnx.exists():
            broken_manifest_with_missing_onnx.unlink()

    bad_onnx = ROOT / "assets" / "onnx" / "bad-flow-lm-step.onnx"
    broken_manifest_with_bad_onnx = ROOT / "assets" / "config" / "runtime_manifest_bad_onnx.json"
    bad_onnx.write_text("not an onnx file\n", encoding="utf-8")
    manifest_data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest_data["graphs"]["flow_lm_step"]["path"] = "../onnx/bad-flow-lm-step.onnx"
    broken_manifest_with_bad_onnx.write_text(
        json.dumps(manifest_data, indent=2) + "\n", encoding="utf-8"
    )
    try:
        result = _run_cli(
            "--text",
            "Failure case malformed onnx test.",
            "--manifest",
            str(broken_manifest_with_bad_onnx),
            "--voice-path",
            str(VOICE),
            "--output",
            str(OUTPUTS / "should-not-exist-7.wav"),
        )
        assert result.returncode != 0, result.stdout + result.stderr
        assert "Protobuf parsing failed" in result.stderr, result.stderr
        assert bad_onnx.name in result.stderr, result.stderr
    finally:
        if bad_onnx.exists():
            bad_onnx.unlink()
        if broken_manifest_with_bad_onnx.exists():
            broken_manifest_with_bad_onnx.unlink()


if __name__ == "__main__":
    test_failure_cases()
