from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

from pocket_tts.conditioners.base import TokenizedText
from pocket_tts.modules.stateful_module import increment_steps, init_states


@dataclass(frozen=True)
class StateTensorSpec:
    name: str
    module_name: str
    key: str
    dtype: str
    shape: tuple[int, ...]


def build_state_spec(
    model: nn.Module, batch_size: int, sequence_length: int
) -> list[StateTensorSpec]:
    state = init_states(model, batch_size=batch_size, sequence_length=sequence_length)
    spec: list[StateTensorSpec] = []
    for module_name, module_state in state.items():
        for key, tensor in module_state.items():
            spec.append(
                StateTensorSpec(
                    name=f"{module_name.replace('.', '__')}__{key}",
                    module_name=module_name,
                    key=key,
                    dtype=str(tensor.dtype).removeprefix("torch."),
                    shape=tuple(int(dim) for dim in tensor.shape),
                )
            )
    return spec


def spec_to_metadata(spec: list[StateTensorSpec]) -> list[dict[str, object]]:
    return [asdict(item) for item in spec]


def flatten_state(
    model_state: dict[str, dict[str, torch.Tensor]], spec: list[StateTensorSpec]
) -> tuple[torch.Tensor, ...]:
    tensors: list[torch.Tensor] = []
    for item in spec:
        tensors.append(model_state[item.module_name][item.key])
    return tuple(tensors)


def unflatten_state(
    flat_tensors: tuple[torch.Tensor, ...] | list[torch.Tensor],
    spec: list[StateTensorSpec],
    clone_tensors: bool = True,
) -> dict[str, dict[str, torch.Tensor]]:
    if len(flat_tensors) != len(spec):
        raise ValueError(f"Expected {len(spec)} state tensors but received {len(flat_tensors)}")

    result: dict[str, dict[str, torch.Tensor]] = {}
    for item, tensor in zip(spec, flat_tensors, strict=True):
        module_state = result.setdefault(item.module_name, {})
        module_state[item.key] = tensor.clone() if clone_tensors else tensor
    return result


def make_zero_state_inputs(
    spec: list[StateTensorSpec], device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, ...]:
    tensors: list[torch.Tensor] = []
    for item in spec:
        dtype = getattr(torch, item.dtype)
        if dtype == torch.bool:
            tensor = torch.zeros(item.shape, dtype=dtype, device=device)
        elif dtype.is_floating_point:
            tensor = torch.zeros(item.shape, dtype=dtype, device=device)
        else:
            tensor = torch.zeros(item.shape, dtype=dtype, device=device)
        tensors.append(tensor)
    return tuple(tensors)


class VoiceEncoderOnnxWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model.eval()

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        conditioning = self.model._encode_audio(audio)
        if self.model.flow_lm.insert_bos_before_voice:
            conditioning = torch.cat([self.model.flow_lm.bos_before_voice, conditioning], dim=1)
        return conditioning


class FlowLMPrefillOnnxWrapper(nn.Module):
    def __init__(self, model, state_spec: list[StateTensorSpec]):
        super().__init__()
        self.model = model.eval()
        self.state_spec = state_spec

    def forward(
        self,
        text_tokens: torch.Tensor,
        audio_conditioning: torch.Tensor,
        *state_tensors: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        model_state = unflatten_state(state_tensors, self.state_spec)
        text_embeddings = self.model.flow_lm.conditioner(TokenizedText(text_tokens))
        combined = torch.cat([text_embeddings, audio_conditioning], dim=1)
        _ = self.model.flow_lm.transformer(combined, model_state)
        increment_steps(self.model.flow_lm, model_state, increment=combined.shape[1])
        return flatten_state(model_state, self.state_spec)


class FlowLMStepOnnxWrapper(nn.Module):
    def __init__(
        self,
        model,
        state_spec: list[StateTensorSpec],
        lsd_decode_steps: int,
        temp: float,
        noise_clamp: float | None,
        eos_threshold: float,
    ):
        super().__init__()
        self.model = model.eval()
        self.state_spec = state_spec
        self.lsd_decode_steps = lsd_decode_steps
        self.temp = float(temp)
        self.noise_clamp = noise_clamp
        self.eos_threshold = float(eos_threshold)

    def forward(
        self,
        backbone_input_latents: torch.Tensor,
        *state_tensors: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        model_state = unflatten_state(state_tensors, self.state_spec)
        empty_text = torch.empty(
            (backbone_input_latents.shape[0], 0, self.model.flow_lm.dim),
            dtype=self.model.flow_lm.dtype,
            device=backbone_input_latents.device,
        )

        next_latent, is_eos = self.model.flow_lm._sample_next_latent(
            sequence=backbone_input_latents,
            text_embeddings=empty_text,
            model_state=model_state,
            lsd_decode_steps=self.lsd_decode_steps,
            temp=self.temp,
            noise_clamp=self.noise_clamp,
            eos_threshold=self.eos_threshold,
        )

        increment_steps(self.model.flow_lm, model_state, increment=backbone_input_latents.shape[1])
        flat_state = flatten_state(model_state, self.state_spec)
        return (next_latent[:, None, :], is_eos, *flat_state)


class MimiDecoderStepOnnxWrapper(nn.Module):
    def __init__(self, model, state_spec: list[StateTensorSpec], mimi_steps_per_latent: int):
        super().__init__()
        self.model = model.eval()
        self.state_spec = state_spec
        self.mimi_steps_per_latent = mimi_steps_per_latent

    def forward(
        self, latent_frame: torch.Tensor, *state_tensors: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        model_state = unflatten_state(state_tensors, self.state_spec)
        latent = latent_frame * self.model.flow_lm.emb_std + self.model.flow_lm.emb_mean
        quantized = self.model.mimi.quantizer(latent.transpose(-1, -2))
        audio_chunk = self.model.mimi.decode_from_latent(quantized, model_state)
        increment_steps(self.model.mimi, model_state, increment=self.mimi_steps_per_latent)
        flat_state = flatten_state(model_state, self.state_spec)
        return (audio_chunk, *flat_state)
