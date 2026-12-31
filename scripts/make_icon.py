"""Draw src/sotto/Sotto.icns: a voice wave that ends in a text cursor.

uv run python scripts/make_icon.py
"""

import subprocess
import tempfile
from pathlib import Path

from AppKit import (
    NSBezierPath, NSBitmapImageFileTypePNG, NSBitmapImageRep, NSColor, NSDeviceRGBColorSpace,
    NSGradient, NSGraphicsContext,
)
from Foundation import NSAffineTransform

OUT = Path(__file__).parent.parent / "src/sotto/Sotto.icns"
BARS = (200, 420, 300, 160)  # heights on Apple's 1024-point icon grid
BAR, GAP, CURSOR = 60, 48, 460


def color(value: int):
    return NSColor.colorWithSRGBRed_green_blue_alpha_(
        (value >> 16) / 255, (value >> 8 & 255) / 255, (value & 255) / 255, 1)


def pill(x: float, width: float, height: float, y: float = 512) -> None:
    r = min(width, height) / 2
    NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
        ((x, y - height / 2), (width, height)), r, r).fill()


def draw() -> None:
    tile = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(((100, 100), (824, 824)), 185, 185)
    NSGradient.alloc().initWithStartingColor_endingColor_(
        color(0x1F5F63), color(0x0B2530)).drawInBezierPath_angle_(tile, -90)
    x = 512 - (len(BARS) * (BAR + GAP) + 150) / 2
    color(0xF4EFE4).set()
    for height in BARS:
        pill(x, BAR, height)
        x += BAR + GAP
    color(0xFF8A5B).set()
    pill(x + 54, 42, CURSOR)
    for y in (512 - CURSOR / 2 + 21, 512 + CURSOR / 2 - 21):
        pill(x, 150, 42, y)


def png(pixels: int) -> bytes:
    rep = NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(
        None, pixels, pixels, 8, 4, True, False, NSDeviceRGBColorSpace, 0, 0)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.setCurrentContext_(NSGraphicsContext.graphicsContextWithBitmapImageRep_(rep))
    scale = NSAffineTransform.transform()
    scale.scaleBy_(pixels / 1024)
    scale.concat()
    draw()
    NSGraphicsContext.restoreGraphicsState()
    return bytes(rep.representationUsingType_properties_(NSBitmapImageFileTypePNG, {}))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(suffix=".iconset") as folder:
        # No 16 or 32: macOS puts those on a grey tile, but scales 128 down cleanly.
        for size in (128, 256, 512):
            (Path(folder) / f"icon_{size}x{size}.png").write_bytes(png(size))
            (Path(folder) / f"icon_{size}x{size}@2x.png").write_bytes(png(size * 2))
        subprocess.run(["iconutil", "-c", "icns", folder, "-o", OUT], check=True)
    print(OUT)
