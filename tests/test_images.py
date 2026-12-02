import base64
from io import BytesIO

import pytest
from PIL import Image

from app.config import ImageConfig
from app.errors import ServiceError
from app.images.preprocessing import prepare_image


def image_bytes(size=(200, 100), mode="RGB", color="red", exif=None):
    buffer = BytesIO()
    Image.new(mode, size, color).save(buffer, "PNG", **({"exif": exif} if exif else {}))
    return buffer.getvalue()


def decode(url):
    return Image.open(BytesIO(base64.b64decode(url.split(",", 1)[1])))


@pytest.mark.parametrize(
    "mode,expected", [("fit", (80, 40)), ("stretch", (80, 80)), ("pad", (80, 80))]
)
def test_resize_modes(mode, expected):
    image = decode(prepare_image(image_bytes(), ImageConfig(size=(80, 80), mode=mode)))
    assert image.size == expected


def test_alpha_and_no_upscale():
    data = image_bytes((20, 10), "RGBA", (0, 0, 0, 0))
    image = decode(prepare_image(data, ImageConfig(format="PNG")))
    assert image.size == (20, 10)
    assert image.getpixel((0, 0)) == (255, 255, 255)


def test_exif_orientation():
    exif = Image.Exif()
    exif[274] = 6
    image = decode(prepare_image(image_bytes(exif=exif), ImageConfig(size=None)))
    assert image.size == (100, 200)


@pytest.mark.parametrize(
    "data,config,code",
    [
        (b"broken", ImageConfig(), "invalid_argument"),
        (image_bytes(), ImageConfig(max_pixels=10), "resource_exhausted"),
    ],
)
def test_invalid_images(data, config, code):
    with pytest.raises(ServiceError) as error:
        prepare_image(data, config)
    assert error.value.code == code
