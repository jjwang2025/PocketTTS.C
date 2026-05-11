BUILD_DIR := build
OUTPUT_DIR := outputs
THIRD_PARTY_DIR := third_party
ONNXRUNTIME_ROOT ?= $(CURDIR)/$(THIRD_PARTY_DIR)/onnxruntime
PYTHON ?= python
NEWS_TEXT ?= ../news_text.txt
DEMO_EXE := $(BUILD_DIR)/bin/Release/pocket_tts_c_demo.exe
CLI_EXE := $(BUILD_DIR)/bin/Release/pocket_tts_cli.exe

.PHONY: help all deps configure build demo cli cli-file test smoke export-onnx long-test clean distclean

help:
	@Write-Output "Available targets:"; \
	Write-Output "  make deps        - restore ONNX Runtime and verify asset layout"; \
	Write-Output "  make configure   - run CMake configure"; \
	Write-Output "  make build       - build Release binaries"; \
	Write-Output "  make demo        - run demo_cpp example"; \
	Write-Output "  make cli         - run CLI with a short sample"; \
	Write-Output "  make cli-file    - run CLI on $(NEWS_TEXT)"; \
	Write-Output "  make test        - run CTest"; \
	Write-Output "  make smoke       - run native smoke test"; \
	Write-Output "  make export-onnx - export ONNX assets with $(PYTHON)"; \
	Write-Output "  make long-test   - run long text regression"; \
	Write-Output "  make clean       - remove build outputs and generated wavs"; \
	Write-Output "  make distclean   - clean plus downloaded ONNX Runtime archives"

all: build

deps:
	powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\restore-assets.ps1

configure: deps
	cmake -S . -B $(BUILD_DIR) -DONNXRUNTIME_ROOT="$(ONNXRUNTIME_ROOT)"

build: configure
	cmake --build $(BUILD_DIR) --config Release

demo: build
	powershell -NoProfile -Command "if (!(Test-Path '$(OUTPUT_DIR)')) { New-Item -ItemType Directory -Path '$(OUTPUT_DIR)' | Out-Null }; & '$(CURDIR)\$(DEMO_EXE)'"

cli: build
	powershell -NoProfile -Command "if (!(Test-Path '$(OUTPUT_DIR)')) { New-Item -ItemType Directory -Path '$(OUTPUT_DIR)' | Out-Null }; & '$(CURDIR)\$(CLI_EXE)' --text 'Hello from PocketTTS.C.' --output '$(OUTPUT_DIR)/hello.wav'"

cli-file: build
	powershell -NoProfile -Command "if (!(Test-Path '$(OUTPUT_DIR)')) { New-Item -ItemType Directory -Path '$(OUTPUT_DIR)' | Out-Null }; & '$(CURDIR)\$(CLI_EXE)' --text-file '$(NEWS_TEXT)' --output '$(OUTPUT_DIR)/news.wav'"

test: build
	ctest --test-dir $(BUILD_DIR) -C Release --output-on-failure

smoke: build
	powershell -NoProfile -Command "& '$(CURDIR)\$(BUILD_DIR)\bin\Release\pocket_tts_smoke_test.exe'"

export-onnx:
	$(PYTHON) .\scripts\export-onnx.py --language english_2026-04 --output-dir .\assets --voice anna --cache-length 4096

long-test: build
	$(PYTHON) .\tests\long_text_regression.py

clean:
	powershell -NoProfile -Command "if (Test-Path '$(BUILD_DIR)') { Remove-Item '$(BUILD_DIR)' -Recurse -Force }"
	powershell -NoProfile -Command "if (Test-Path '$(OUTPUT_DIR)') { Remove-Item '$(OUTPUT_DIR)' -Recurse -Force }"
	powershell -NoProfile -Command "if (Test-Path 'pocket_tts_c_demo.wav') { Remove-Item 'pocket_tts_c_demo.wav' -Force }"

distclean: clean
	powershell -NoProfile -Command "if (Test-Path '$(THIRD_PARTY_DIR)/onnxruntime.zip') { Remove-Item '$(THIRD_PARTY_DIR)/onnxruntime.zip' -Force }"
	powershell -NoProfile -Command "if (Test-Path '$(THIRD_PARTY_DIR)/onnxruntime.nupkg') { Remove-Item '$(THIRD_PARTY_DIR)/onnxruntime.nupkg' -Force }"
