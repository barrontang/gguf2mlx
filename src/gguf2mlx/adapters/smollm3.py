"""HuggingFaceTB SmolLM3 architecture adapter (Llama layout + NoPE layers)."""

from __future__ import annotations

from typing import Any, ClassVar

from gguf import GGUFReader

from .base import ModelAdapter, PreservePolicy
from .llama import map_llama_tensor_name
from .metadata import get_metadata_int


class SmolLM3Adapter(ModelAdapter):
    """SmolLM3 adapter (Llama tensor map + periodic NoPE layers)."""

    name = "smollm3"
    arch_ids = ("smollm3",)
    hf_model_types: ClassVar[dict[str, str]] = {"smollm3": "smollm3"}
    strict_tensors = True
    direct_quant_supported = True
    rope_scaling_supported = True
    preserve = PreservePolicy(supported=True)

    def override_config(
        self,
        reader: GGUFReader,
        arch: str,
        config: dict[str, Any],
        *,
        ffn_size: int,
        shared_ffn_size: int,
        strict: bool = False,
    ) -> dict[str, Any]:
        num_layers = int(config["num_hidden_layers"])
        interval = (
            get_metadata_int(reader, "smollm3.attention.no_rope_layer_interval")
            or get_metadata_int(reader, "smollm3.rope.no_rope_layer_step")
            or 4
        )
        config["architectures"] = ["SmolLM3ForCausalLM"]
        config["attention_bias"] = False
        config["no_rope_layer_interval"] = interval
        config["no_rope_layers"] = [
            int((layer_idx + 1) % interval != 0) for layer_idx in range(num_layers)
        ]
        return config

    def map_tensor_name(self, gguf_name: str, arch: str) -> str:
        return map_llama_tensor_name(gguf_name)
