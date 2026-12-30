"""Precision selection shared by model loading and inference."""

import os


def bf16_requested() -> bool:
    return os.getenv("MAGI2_QUANT") == "bf16"


def int8_enabled(flag: str) -> bool:
    """An explicit BF16 run takes precedence over inherited INT8 switches."""
    return os.getenv(flag) == "1" and not bf16_requested()


def text_encoder_mode(default: str) -> str:
    mode = os.getenv("MAGI2_TEXT_MODE", default).strip().lower()
    if bf16_requested() and mode == "pp_w8a8":
        return "pp_bf16" if default == "pp_w8a8" else default
    return mode
