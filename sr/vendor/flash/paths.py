"""Resolve projector and decoder together: the decoder pins its projector SHA."""

FLASH_PAIR = ("projector.safetensors", "decoder_head.safetensors")
LEGACY_PAIR = ("projector_21000.pt", "decoder_head_1950.safetensors")


def flash_pair(root, overrides=()):
    current = tuple(root / name for name in FLASH_PAIR)
    legacy = tuple(root / name for name in LEGACY_PAIR)
    if not legacy[0].is_file() and legacy[0].with_suffix(".pth").is_file():
        legacy = (legacy[0].with_suffix(".pth"), legacy[1])
    for pair in (current, tuple(root / "Upsampler_Wan21" / name for name in FLASH_PAIR), legacy):
        if all(p.is_file() for p in pair):
            return pair
    return legacy if any(key in overrides for key in LEGACY_PAIR) else current
