"""Render the app icon: python3 scripts/render-icon.py helper/AppIcon.iconset docs/images/icon-1024.png

Warm paper and forest, the FentonDesignSystem palette."""

import sys
from PIL import Image, ImageDraw, ImageFilter

S = 2048  # draw at 2x, downsample


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def icon():
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    # macOS icon grid: 824/1024 body with ~185 radius
    m = int(S * 100 / 1024)
    r = int(S * 185 / 1024)
    # gradient
    top, bot = (99, 102, 241), (139, 92, 246)
    grad = Image.new("RGB", (1, S))
    for y in range(S):
        grad.putpixel((0, y), lerp((52, 112, 76), (26, 64, 43), y / S))
    grad = grad.resize((S, S))
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([m, m, S - m, S - m], r, fill=255)
    # drop shadow
    sh = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle(
        [m, m + int(S * 0.012), S - m, S - m + int(S * 0.012)], r, fill=(0, 0, 0, 90)
    )
    sh = sh.filter(ImageFilter.GaussianBlur(S * 0.012))
    img.alpha_composite(sh)
    body = Image.new("RGBA", (S, S))
    body.paste(grad, (0, 0))
    body.putalpha(mask)
    img.alpha_composite(body)
    # subtle top highlight
    hl = Image.new("L", (S, S), 0)
    ImageDraw.Draw(hl).ellipse([m - S * 0.3, m - S * 0.6, S - m + S * 0.3, S * 0.40], fill=12)
    hl = hl.filter(ImageFilter.GaussianBlur(S * 0.03))
    hl = Image.composite(hl, Image.new("L", (S, S), 0), mask)
    white = Image.new("RGBA", (S, S), (255, 255, 255, 0))
    white.putalpha(hl)
    img.alpha_composite(white)
    # back bubble (translucent), on its own layer so it blends
    back = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    bd = ImageDraw.Draw(back)
    bx0, by0, bx1, by1 = S * 0.40, S * 0.27, S * 0.78, S * 0.58
    bd.rounded_rectangle([bx0, by0, bx1, by1], S * 0.09, fill=(252, 249, 239, 255))
    bd.polygon(
        [(S * 0.66, by1 - 2), (S * 0.74, S * 0.66), (S * 0.60, by1 - 2)], fill=(252, 249, 239, 255)
    )
    back.putalpha(back.getchannel("A").point(lambda a: a * 95 // 255))
    img.alpha_composite(back)
    # front bubble
    fx0, fy0, fx1, fy1 = S * 0.22, S * 0.38, S * 0.64, S * 0.70
    sh2 = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(sh2).rounded_rectangle(
        [fx0, fy0 + S * 0.015, fx1, fy1 + S * 0.015], S * 0.1, fill=(10, 30, 18, 80)
    )
    img.alpha_composite(sh2.filter(ImageFilter.GaussianBlur(S * 0.015)))
    front = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(front)
    d.rounded_rectangle([fx0, fy0, fx1, fy1], S * 0.1, fill=(252, 249, 239, 255))
    d.polygon(
        [(S * 0.30, fy1 - 4), (S * 0.25, S * 0.79), (S * 0.40, fy1 - 4)], fill=(252, 249, 239, 255)
    )
    # three dots, fading like a whisper
    cy = (fy0 + fy1) / 2
    rr = S * 0.028
    for i, t in enumerate((0.0, 0.45, 0.75)):
        cx = S * 0.33 + i * S * 0.1
        d.ellipse(
            [cx - rr, cy - rr, cx + rr, cy + rr],
            fill=lerp((44, 98, 65), (252, 249, 239), t) + (255,),
        )
    img.alpha_composite(front)
    return img.resize((1024, 1024), Image.LANCZOS)


out = sys.argv[1]
base = icon()
import os

os.makedirs(out, exist_ok=True)
for size in (16, 32, 128, 256, 512):
    base.resize((size, size), Image.LANCZOS).save(f"{out}/icon_{size}x{size}.png")
    base.resize((size * 2, size * 2), Image.LANCZOS).save(f"{out}/icon_{size}x{size}@2x.png")
base.save(sys.argv[2])
