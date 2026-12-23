"""Single-image preprocessing shared by InternVL actor and vLLM rollout."""

from PIL import Image, ImageOps

# InternVLProcessor defaults to dynamic tiling even when its nested image
# processor has crop_to_patches=False. Specify the setting on every call.
INTERNVL_IMAGE_KWARGS = {"crop_to_patches": False, "min_patches": 1, "max_patches": 1}
IMAGE_TOKENS = 256


def is_internvl(processor) -> bool:
    return type(processor).__name__ == "InternVLProcessor"


def internvl_images(messages: list[dict]) -> list[Image.Image]:
    """Load the original RGB image so only the native processor resizes it."""
    media = [
        part
        for message in messages
        for part in message["content"]
        if isinstance(part, dict) and part.get("type") in ("image", "video")
    ]
    if len(media) != 1 or media[0]["type"] != "image":
        raise ValueError("InternVL rollout requires one image and no videos")
    source = media[0]["image"]
    if isinstance(source, Image.Image):
        return [ImageOps.exif_transpose(source).convert("RGB")]
    with Image.open(source) as image:
        return [ImageOps.exif_transpose(image).convert("RGB")]


def _check_pixels(pixels):
    if tuple(pixels.shape) != (1, 3, 448, 448):
        raise ValueError(f"Expected one 448x448 RGB tile for InternVL, got {tuple(pixels.shape)}")


def internvl_inputs(processor, text: str, images):
    inputs = processor(text=[text], images=images, return_tensors="pt", **INTERNVL_IMAGE_KWARGS)
    _check_pixels(inputs["pixel_values"])
    if inputs["input_ids"].eq(processor.image_token_id).sum().item() != IMAGE_TOKENS:
        raise ValueError("Expected exactly 256 InternVL image tokens")
    return inputs


def internvl_pixels(processor, images):
    """The postprocessor already has expanded IDs. Reuse them without decoding."""
    pixels = processor.image_processor(images=images, return_tensors="pt", **INTERNVL_IMAGE_KWARGS)["pixel_values"]
    _check_pixels(pixels)
    return {"pixel_values": pixels}


def internvl_vllm_ids(prompt_ids: list[int], processor) -> list[int]:
    """Collapse the entire HF image span. vLLM inserts both delimiters itself.

    Operate on IDs to preserve every sampled draft token in continuation requests.
    """
    start = processor.start_image_token_id
    end = processor.end_image_token_id
    token = processor.image_token_id
    if prompt_ids.count(start) != 1 or prompt_ids.count(end) != 1 or prompt_ids.count(token) != IMAGE_TOKENS:
        raise ValueError("Expected one complete InternVL image span with 256 tokens")
    left = prompt_ids.index(start)
    right = prompt_ids.index(end)
    if prompt_ids[left + 1 : right] != [token] * IMAGE_TOKENS:
        raise ValueError("Malformed InternVL image span")
    return prompt_ids[:left] + [token] + prompt_ids[right + 1 :]
