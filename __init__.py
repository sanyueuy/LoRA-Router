"""ComfyUI registration."""

from .lora_router import Router

NODE_CLASS_MAPPINGS = {"LoRARouter": Router}
NODE_DISPLAY_NAME_MAPPINGS = {"LoRARouter": "LoRA Router · Sampling Policy"}
