# PocketTTS.C

![Language](https://img.shields.io/badge/language-C%2B%2B17-blue)
![Runtime](https://img.shields.io/badge/runtime-ONNX%20Runtime-green)
![Platform](https://img.shields.io/badge/platform-Windows%20x64-lightgrey)
![License](https://img.shields.io/badge/license-MIT-black)

PocketTTS.C is a Windows x64 C++17 runtime for Pocket TTS built on ONNX Runtime.

It runs Pocket TTS from exported split ONNX graphs, loads voice-state assets from `.safetensors`, performs native text tokenization in C++, and writes 24 kHz WAV output without requiring Python at runtime.

## Highlights

- Windows x64 C++17 runtime for Pocket TTS
- ONNX Runtime-backed split graph inference
- Native tokenizer path using exported SentencePiece vocab metadata
- Voice-state loading from exported `.safetensors`
- Optional reference-audio prompting through `voice_encoder.onnx`
- Small embeddable C++ API and CLI example
- Regression tooling for smoke tests, Python/C++ checks, voice encoder parity, and long-text comparisons

## Architecture

PocketTTS.C uses four ONNX graphs instead of one monolithic export:

1. `voice_encoder.onnx`
2. `flow_lm_prefill.onnx`
3. `flow_lm_step.onnx`
4. `mimi_decoder_step.onnx`

This split keeps responsibilities clean:

- C++ owns text preparation, tokenization, chunking, session orchestration, cache buffers, and EOS handling
- ONNX owns numeric inference for conditioning, latent generation, and waveform decoding

The export contract is documented in `assets/config/onnx_export_spec.json`.

## Requirements

- Windows x64
- CMake 3.16+
- Visual Studio 2022 or another Windows C++17-capable generator
- PowerShell
- Python 3.10+ only for export and regression scripts

Once assets are prepared, runtime inference is intended to work without Python.

## Repository Layout

- `include/pocket_tts_c.hpp`: public C++ API
- `src/pocket_tts_engine.cpp`: runtime implementation
- `examples/demo_cpp.cpp`: minimal embedding example
- `examples/pocket_tts_cli.cpp`: command-line example
- `assets/config/`: runtime manifest templates, tokenizer metadata, state specs
- `assets/onnx/`: exported ONNX graphs
- `assets/voices/`: exported voice-state assets
- `scripts/restore-assets.ps1`: restore ONNX Runtime and check local asset layout
- `scripts/export-onnx.py`: export runtime assets and ONNX graphs
- `tests/`: smoke tests and regression scripts

## Quick Start

### 1. Restore local dependencies

```powershell
./scripts/restore-assets.ps1
```

This restores ONNX Runtime under `third_party/onnxruntime` and checks whether runtime assets are present.

### 2. Configure and build

```powershell
cmake -S . -B build -DONNXRUNTIME_ROOT="third_party/onnxruntime"
cmake --build build --config Release
```

### 3. Run the demo

```powershell
.\build\bin\Release\pocket_tts_c_demo.exe
```

This writes `outputs/demo.wav`.

### 4. Run the CLI

```powershell
.\build\bin\Release\pocket_tts_cli.exe --text "Hello from PocketTTS.C" --output outputs\hello.wav
```

Run from a text file:

```powershell
.\build\bin\Release\pocket_tts_cli.exe --text-file input.txt --output outputs\speech.wav
```

Run with reference-audio prompting:

```powershell
.\build\bin\Release\pocket_tts_cli.exe --text "Hello from PocketTTS.C" --voice-audio prompt.wav --output outputs\hello-voice.wav
```

## Makefile Workflow

The included `Makefile` wraps the common Windows workflow:

- `make help`: show available targets
- `make deps`: restore ONNX Runtime and verify local asset layout
- `make configure`: run CMake configure
- `make build`: build Release binaries
- `make demo`: build and run the demo
- `make cli`: build and run the CLI with a short sample
- `make cli-file`: build and run the CLI on `../news_text.txt`
- `make test`: run CTest
- `make smoke`: run the native smoke test
- `make export-onnx`: export ONNX assets with the configured Python interpreter
- `make long-test`: run the long-text regression script
- `make clean`: remove build outputs and generated WAVs
- `make distclean`: clean plus downloaded ONNX Runtime archives

## Assets

The runtime expects these files by default:

- `assets/config/runtime_manifest.json`
- `assets/config/flow_state_spec.json`
- `assets/config/mimi_state_spec.json`
- `assets/config/tokenizer.model`
- `assets/config/tokenizer_vocab.json`
- `assets/onnx/voice_encoder.onnx`
- `assets/onnx/flow_lm_prefill.onnx`
- `assets/onnx/flow_lm_step.onnx`
- `assets/onnx/mimi_decoder_step.onnx`
- `assets/voices/default.safetensors`

For a clean public repository, large ONNX weights, `.onnx.data` sidecars, generated WAVs, downloaded runtimes, and private local assets should normally stay out of git.

Use `assets/config/runtime_manifest.example.json` as the public template for documenting asset layout.

## C++ API

```cpp
#include "pocket_tts_c.hpp"

int main() {
    pocket_tts::Engine engine;

    pocket_tts::SynthesisOptions options;
    options.manifest_path = "assets/config/runtime_manifest.json";
    options.voice_path = "assets/voices/default.safetensors";

    auto audio = engine.Synthesize("Hello from PocketTTS.C.", options);
    engine.SaveWav("outputs/demo.wav", audio);
}
```

`SynthesisOptions` currently supports:

- `manifest_path`
- `voice_path`
- `voice_audio_path`
- `speed`
- `input_is_tokens`

## CLI Options

`pocket_tts_cli` currently supports:

- `--text "..."`
- `--text-file path.txt`
- `--output out.wav`
- `--voice default`
- `--voice-path path.safetensors`
- `--voice-audio prompt.wav`
- `--manifest runtime_manifest.json`
- `--config config.json`
- `--speed 1.0`
- `--tokens`

## Testing And Regression

### Automated Tests

```powershell
ctest --test-dir build -C Release --output-on-failure
```

This runs:

- `pocket_tts_smoke_test`
- `pocket_tts_python_cpp_regression`
- `pocket_tts_voice_encoder_regression`
- `pocket_tts_failure_cases`

Generated metrics include:

- `outputs/python-cpp-regression-metrics.json`
- `outputs/voice-encoder-regression-metrics.json`
- `outputs/flow-prefill-regression-metrics.json`
- `outputs/flow-step-regression-metrics.json`

### Long-Text Regression

Run:

```powershell
python .\tests\long_text_regression.py
```

This writes:

- `outputs/python-news-seed-0.wav`
- `outputs/python-news-seed-1.wav`
- `outputs/python-news-seed-2.wav`
- `outputs/cpp-news-current.wav`
- `outputs/long-text-regression-metrics.json`

The main field to watch is `cpp_vs_python.within_python_min_max`.

`content_similarity` is included as a soft diagnostic only. Long-form stochastic generation can drift in local timing, so duration-range agreement is currently the primary long-text regression signal.

## Export Workflow

The export flow is:

1. Load `TTSModel` in Python for a target language
2. Export a reusable default voice state
3. Export the four ONNX graphs defined in `onnx_export_spec.json`
4. Write a runtime manifest consumed by PocketTTS.C

The current exporter is `scripts/export-onnx.py` and uses wrapper modules from `scripts/onnx_wrappers.py`.

## License

PocketTTS.C is released under the MIT License. See `LICENSE`.
