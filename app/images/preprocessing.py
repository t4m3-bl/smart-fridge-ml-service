"""Adapted from smart-fridge-ml/src/scripts/images.py to accept downloaded bytes."""

import base64
from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import ImageConfig
from app.errors import ServiceError


def prepare_image(data: bytes, config: ImageConfig) -> str:
    """Correct EXIF, composite alpha, resize and return an encoded data URL."""
    try:
        with Image.open(BytesIO(data)) as source:
            if source.width * source.height > config.max_pixels:
                raise ServiceError("resource_exhausted", "Image exceeds pixel limit")
            if config.size and config.size[0] * config.size[1] > config.max_pixels:
                raise ServiceError(
                    "failed_precondition", "Configured output size exceeds pixel limit"
                )
            oriented = ImageOps.exif_transpose(source)
            rgba = oriented.convert("RGBA")
            background = Image.new("RGBA", rgba.size, config.background)
            background.alpha_composite(rgba)
            image = background.convert("RGB")
        if config.size:
            method = getattr(Image.Resampling, config.resample.upper())
            if config.mode == "stretch":
                image = image.resize(config.size, method)
            else:
                scale = min(config.size[0] / image.width, config.size[1] / image.height)
                if not config.allow_upscale:
                    scale = min(1.0, scale)
                target = tuple(
                    max(1, min(bound, round(dim * scale)))
                    for dim, bound in zip(image.size, config.size)
                )
                image = image.resize(target, method)
                if config.mode == "pad":
                    canvas = Image.new("RGB", config.size, config.background)
                    canvas.paste(
                        image,
                        ((canvas.width - image.width) // 2, (canvas.height - image.height) // 2),
                    )
                    image = canvas
        buffer = BytesIO()
        options = {} if config.format == "PNG" else {"quality": config.quality}
        image.save(buffer, format=config.format, **options)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:{Image.MIME[config.format]};base64,{encoded}"
    except Image.DecompressionBombError as exc:
        raise ServiceError("resource_exhausted", "Image exceeds decoder pixel limit") from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise ServiceError("invalid_argument", "Invalid or unsupported image") from exc
