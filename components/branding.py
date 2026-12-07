"""Bundled Vectory artwork, available in installed wheels and offline apps."""
from base64 import b64encode
from functools import lru_cache
from importlib.resources import files
from io import BytesIO


@lru_cache(maxsize=None)
def _asset(name: str) -> bytes:
    return files("components").joinpath("assets", name).read_bytes()


def brand_icon():
    from PIL import Image
    return Image.open(BytesIO(_asset("vectory-logomark.png")))


def brand_wordmark(light: bool = False):
    from PIL import Image
    variant = "dark" if light else "white"
    return Image.open(BytesIO(_asset(f"vectory-logo-{variant}.png")))


def brand_image_html(*, light: bool = False, width: int = 180, mark: bool = False) -> str:
    name = "vectory-logomark.svg" if mark else f"vectory-logo-{'dark' if light else 'white'}.svg"
    encoded = b64encode(_asset(name)).decode("ascii")
    return f'<img src="data:image/svg+xml;base64,{encoded}" alt="Vectory" style="width:{int(width)}px;max-width:100%;height:auto;vertical-align:middle;" />'
