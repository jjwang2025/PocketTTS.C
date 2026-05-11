# PocketTTS.C ONNX Design

## Chosen Boundary

Pocket TTS is exported as four ONNX graphs instead of one end-to-end graph:

1. `voice_encoder`
2. `flow_lm_prefill`
3. `flow_lm_step`
4. `mimi_decoder_step`

## Why Not One Graph

The Python runtime is explicitly stateful.

- FlowLM stores per-layer KV caches and offsets through `StatefulModule`
- Mimi decoder streaming also carries mutable state across latent frames
- `get_state_for_audio_prompt()` already turns reference audio into a reusable cache snapshot

Exporting all of that as one graph would make cache ownership opaque and would be awkward to drive from C++.

## Runtime Ownership

### C++ side

- Text preprocessing and chunking
- SentencePiece tokenization
- Voice-state file loading
- Cache allocation and growth policy
- Session orchestration across graphs
- EOS stopping policy

### ONNX side

- Audio prompt encoding
- FlowLM transformer inference
- LSD latent decoding
- Mimi decoder inference

## Mapping From Python

### Voice encoder

Maps to:

- `TTSModel._encode_audio()`
- `MimiModel.encode_to_latent()`
- `F.linear(latents, self.flow_lm.speaker_proj_weight)`

### FlowLM prefill

Maps to:

- `TTSModel._run_flow_lm_and_increment_step(... text_tokens=..., audio_conditioning=...)`

This consumes token ids and optional voice conditioning, then updates FlowLM caches.

### FlowLM step

Maps to:

- `TTSModel._run_flow_lm()`
- `FlowLMModel._sample_next_latent()`

This consumes the previous latent frame plus current caches and returns the next latent and EOS prediction.

### Mimi decoder step

Maps to:

- latent de-normalization using `emb_std` and `emb_mean`
- `self.mimi.quantizer(...)`
- `MimiModel.decode_from_latent()`

## Voice-State Format

Bundled and exported voices should stay as `.safetensors` files containing FlowLM cache tensors and offsets.

This matches the current Python helper:

- `export_model_state()`

That keeps voice cloning preprocessing outside the C++ runtime fast path.

## Exporter Roadmap

1. Wrapper modules now live in `scripts/onnx_wrappers.py`.
2. Cache tensors are exposed as explicit flattened inputs and outputs driven by JSON state specs.
3. `scripts/export-onnx.py` performs best-effort `torch.onnx.export` calls using opset 17.
4. Remaining work is parity testing and narrowing any export failures caused by unsupported operators.
