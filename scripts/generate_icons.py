"""
Build crisp Caltra app icons (rounded squircle PNG + multi-size Windows ICO) and
UI-ready transparent icon/logo variants from caltra-icon.png & caltra-logo.png.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw


def _black_bg_to_alpha(img: Image.Image) -> Image.Image:
    """Cleanly strip dark/compressed background noise so only crisp white strokes remain."""
    rgba = img.convert("RGBA")
    px = rgba.get_flattened_data() if hasattr(rgba, "get_flattened_data") else rgba.getdata()
    low, high = 95, 220
    new_px = []
    for r, g, b, a in px:
        lum = max(r, g, b)
        if lum <= low:
            new_px.append((255, 255, 255, 0))
        elif lum >= high:
            new_px.append((255, 255, 255, a))
        else:
            alpha = int(((lum - low) / (high - low)) * 255)
            new_px.append((255, 255, 255, min(a, alpha)))
    out = Image.new("RGBA", rgba.size)
    out.putdata(new_px)
    return out


def _make_rounded_app_icon(src_icon: Image.Image, size: int = 512) -> Image.Image:
    """Frame Caltra's crisp white mark centered inside a pure-black rounded squircle."""
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    pad = int(size * 0.04)
    radius = int(size * 0.21)
    draw.rounded_rectangle([pad, pad, size - pad, size - pad], radius=radius, fill=255)

    bg = Image.new("RGBA", (size, size), (0, 0, 0, 255))
    inner_size = int(size * 0.66)
    glyph = _black_bg_to_alpha(src_icon)
    bbox = glyph.getbbox()
    if bbox:
        glyph = glyph.crop(bbox)
    glyph.thumbnail((inner_size, inner_size), Image.Resampling.LANCZOS)
    gx = (size - glyph.width) // 2
    gy = (size - glyph.height) // 2
    bg.alpha_composite(glyph, (gx, gy))

    canvas.paste(bg, (0, 0), mask)
    return canvas


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    brand_dir = repo_root / "assets" / "brand"
    src_icon_path = brand_dir / "caltra-icon.png"
    src_logo_path = brand_dir / "caltra-logo.png"

    desktop_build = repo_root / "apps" / "desktop" / "build"
    static_dir = repo_root / "src" / "harness" / "web" / "static"
    desktop_build.mkdir(parents=True, exist_ok=True)
    static_dir.mkdir(parents=True, exist_ok=True)

    icon_img = Image.open(src_icon_path)
    logo_img = Image.open(src_logo_path)

    # 1. OS App Icons (Windows .ico + macOS/Linux 512px .png)
    app_icon = _make_rounded_app_icon(icon_img, size=512)
    png_path = desktop_build / "icon.png"
    ico_path = desktop_build / "icon.ico"
    app_icon.save(png_path, "PNG")
    app_icon.save(
        ico_path,
        "ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )

    # 2. Web/UI Static Brand Assets (favicon icon + trimmed transparent wordmark logo)
    app_icon.resize((256, 256), Image.Resampling.LANCZOS).save(static_dir / "caltra-icon.png", "PNG")
    logo_alpha = _black_bg_to_alpha(logo_img)
    lbox = logo_alpha.getbbox()
    if lbox:
        logo_alpha = logo_alpha.crop(lbox)
    logo_alpha.thumbnail((640, 220), Image.Resampling.LANCZOS)
    logo_alpha.save(static_dir / "caltra-logo.png", "PNG")

    print(f"[OK] Built clean Caltra icons -> {png_path}, {ico_path}")
    print(f"[OK] Built clean UI assets -> {static_dir / 'caltra-icon.png'}, {static_dir / 'caltra-logo.png'}")


if __name__ == "__main__":
    main()
