"""Centralized model registry for VLM benchmarking.

Known gap: GGUF vision loading is not supported. bartowski / unsloth GGUF
quants for Gemma4 and Qwen3.5 vision architectures do not currently round-trip
through transformers 5.5.3's `gguf_file=` kwarg — the multimodal projection /
image-token handling is not wired up for those arches. If / when it lands,
add entries with a `gguf_file` field here and branch in `load_model`.
"""

MODEL_MAP = {
    "qwen25-72b": {
        "hf_id": "Qwen/Qwen2.5-VL-72B-Instruct",
        "cls": "Qwen2_5_VLForConditionalGeneration",
        "params_b": 72.0,
        "family": "qwen25",
    },
    "qwen25-7b": {
        "hf_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "cls": "Qwen2_5_VLForConditionalGeneration",
        "params_b": 7.0,
        "family": "qwen25",
    },
    "qwen3-8b": {
        "hf_id": "Qwen/Qwen3-VL-8B-Instruct",
        "cls": "Qwen3VLForConditionalGeneration",
        "params_b": 8.0,
        "family": "qwen3",
    },
    "qwen3-4b": {
        "hf_id": "Qwen/Qwen3-VL-4B-Instruct",
        "cls": "Qwen3VLForConditionalGeneration",
        "params_b": 4.0,
        "family": "qwen3",
    },
    "qwen35-9b": {
        "hf_id": "Qwen/Qwen3.5-9B",
        "cls": "Qwen3_5ForConditionalGeneration",
        "params_b": 9.0,
        "family": "qwen35",
        "quantization": None,
        "offload": None,
        "notes": "fp16, ~18GB, fits on 24GB",
    },
    "qwen35-27b-fp8": {
        "hf_id": "Qwen/Qwen3.5-27B-FP8",
        "cls": "Qwen3_5ForConditionalGeneration",
        "params_b": 27.0,
        "family": "qwen35",
        "quantization": None,
        "offload": {0: "22GiB", "cpu": "60GiB"},
        "slow": True,
        "notes": "native FP8 weights, CPU-offloaded, slow",
    },
    "gemma3-27b": {
        "hf_id": "google/gemma-3-27b-it",
        "cls": "Gemma3ForConditionalGeneration",
        "params_b": 27.0,
        "family": "gemma3",
    },
    "gemma4-e4b": {
        "hf_id": "google/gemma-4-e4b-it",
        "cls": "Gemma4ForConditionalGeneration",
        "params_b": 4.0,
        "family": "gemma4",
    },
    "gemma4-e2b": {
        "hf_id": "google/gemma-4-e2b-it",
        "cls": "Gemma4ForConditionalGeneration",
        "params_b": 2.0,
        "family": "gemma4",
    },
    "gemma4-26b-a4b": {
        "hf_id": "google/gemma-4-26B-A4B-it",
        "cls": "Gemma4ForConditionalGeneration",
        "params_b": 26.0,
        "family": "gemma4",
        "quantization": "bnb_4bit",
        "offload": None,
        "notes": "MoE 4B active, bnb 4-bit nf4 ~14GB",
    },
}


def get_model_class(cls_name: str):
    """Return the model class from transformers by name."""
    import transformers
    return getattr(transformers, cls_name)


def get_model_families() -> dict[str, list[str]]:
    """Return a mapping of family name → list of model keys in that family."""
    families: dict[str, list[str]] = {}
    for key, info in MODEL_MAP.items():
        family = info["family"]
        families.setdefault(family, []).append(key)
    return families


def load_model(model_key: str, device: str = "cuda"):
    """Load processor and model for the given model_key.

    Honors per-entry `quantization` ("bnb_4bit") and `offload` (max_memory
    dict) fields. Uses AutoModelForImageTextToText so new model_type strings
    resolve without a hardcoded class lookup.

    Returns:
        (processor, model) tuple. Model is set to eval mode.
    """
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText

    if model_key not in MODEL_MAP:
        raise KeyError(f"Unknown model key: {model_key!r}. Available: {list(MODEL_MAP)}")

    info = MODEL_MAP[model_key]
    hf_id = info["hf_id"]
    quant = info.get("quantization")
    offload = info.get("offload")
    slow = info.get("slow", False)

    processor = AutoProcessor.from_pretrained(hf_id, trust_remote_code=True)

    kwargs: dict = {"trust_remote_code": True, "device_map": "auto"}
    mode_label = "fp16"

    if quant == "bnb_4bit":
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        mode_label = "bnb-4bit-nf4"
    else:
        kwargs["torch_dtype"] = torch.float16 if device == "cuda" else torch.float32
        mode_label = "fp16" if device == "cuda" else "fp32"

    if offload:
        kwargs["max_memory"] = offload
        mode_label += f" +offload({offload})"

    if slow:
        print(f"[registry] WARNING: {model_key} is flagged slow (likely CPU offload)")
    print(f"[registry] loading {model_key}  id={hf_id}  mode={mode_label}")

    try:
        model = AutoModelForImageTextToText.from_pretrained(hf_id, **kwargs)
    except (KeyError, ValueError) as exc:
        cls_name = info["cls"]
        print(f"[registry] AutoModelForImageTextToText failed ({exc!r}); falling back to {cls_name}")
        model_cls = get_model_class(cls_name)
        model = model_cls.from_pretrained(hf_id, **kwargs)

    model.eval()
    return processor, model
