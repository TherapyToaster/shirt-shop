#!/usr/bin/env python3
"""Re-place the Mr. Toasty logo bottom-right on the three live prints.

Keeps the approved art layer pixel-identical. Strips the old bottom-center
logo and composites the same 1500x434 logo further right and slightly higher.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageDraw, ImageFilter, ImageFont

ROOT = Path("/workspace/shirt-shop")
WORK = ROOT / "work"
ASSETS = ROOT / "assets"
PRINT = ROOT / "print"
PRINT_V2 = PRINT / "v2"
MOCK = ROOT / "mockups"

CANVAS_W, CANVAS_H = 4500, 5400
DPI = 300
LOGO_WIDTH = 1500
# Original placement from build_prints.py: centered, LOGO_BOTTOM=220
OLD_LOGO_X, OLD_LOGO_Y = 1500, 4746

# New placement: 280 px from the right edge, 350 px from the canvas bottom.
# Hooded Yellow Skullz art (gold cloak hem) bottoms out at y=4625; this is the
# highest shared position that clears all three designs with no opaque overlap.
# (y≈4500 would cut ~9% of the logo into the hooded hem.)
RIGHT_MARGIN = 280
BOTTOM_MARGIN = 350

SLUGS = [
    ("hooded-yellow-skullz_4500x5400.png", "Hooded yellow Skullz"),
    ("toasty-cap-skullz_4500x5400.png", "Toasty-cap Skullz"),
    ("x-eyes-skull_4500x5400.png", "X-eyes skull"),
]


def srgb_icc() -> bytes:
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


ICC = srgb_icc()


def make_logo() -> Image.Image:
    logo = Image.open(ASSETS / "mr-toasty-logo.png").convert("RGBA")
    lw = LOGO_WIDTH
    lh = int(round(logo.height * (lw / logo.width)))
    logo_r = logo.resize((lw, lh), Image.Resampling.LANCZOS)
    logo_r = logo_r.filter(ImageFilter.UnsharpMask(radius=1.0, percent=60, threshold=2))
    return logo_r


def strip_old_logo(canvas: Image.Image, logo_r: Image.Image) -> Image.Image:
    """Clear the old bottom-center logo. Art does not enter that box."""
    arr = np.asarray(canvas).copy()
    lw, lh = logo_r.size
    x0, y0 = OLD_LOGO_X, OLD_LOGO_Y
    # Extra 4 px pad in case of any edge fringe; diagnostics found none.
    pad = 4
    y1 = min(CANVAS_H, y0 + lh + pad)
    x1 = min(CANVAS_W, x0 + lw + pad)
    xa, ya = max(0, x0 - pad), max(0, y0 - pad)
    arr[ya:y1, xa:x1] = 0
    return Image.fromarray(arr, "RGBA")


def place_logo(canvas: Image.Image, logo_r: Image.Image, xy: tuple[int, int]) -> Image.Image:
    out = canvas.copy()
    out.alpha_composite(logo_r, xy)
    return out


def save_print_png(im: Image.Image, path: Path) -> None:
    assert im.size == (CANVAS_W, CANVAS_H) and im.mode == "RGBA"
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, "PNG", dpi=(DPI, DPI), icc_profile=ICC, optimize=False)
    print(f"  saved {path} {im.size} {path.stat().st_size/1e6:.1f}MB", flush=True)


def shirt_mask(tee: np.ndarray) -> np.ndarray:
    lum = tee.mean(axis=2)
    m = (lum < 90).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (lab == i).astype(np.uint8)
    return m


def chest_box(tee_w: int, tee_h: int, scale: float) -> tuple[int, int, int, int]:
    cx = 510.5 * scale
    top = 268 * scale
    pw = 428 * scale
    ph = pw * (CANVAS_H / CANVAS_W)
    x0 = int(round(cx - pw / 2))
    y0 = int(round(top))
    return x0, y0, int(round(pw)), int(round(ph))


def composite_mockup(tee: np.ndarray, shirt: np.ndarray, print_im: Image.Image,
                     box: tuple[int, int, int, int]) -> Image.Image:
    x0, y0, pw, ph = box
    design = print_im.resize((pw, ph), Image.Resampling.LANCZOS)
    arr = np.asarray(design).astype(np.float32)
    a = arr[:, :, 3] / 255.0
    art = arr[:, :, :3]
    out = tee.copy().astype(np.float32)
    lum = tee.mean(axis=2).astype(np.float32)
    mid = np.percentile(lum[shirt > 0], 75)
    shade = np.clip(lum / max(mid, 1.0), 0.55, 1.18)
    y1, x1 = y0 + ph, x0 + pw
    roi_shade = shade[y0:y1, x0:x1]
    roi_shirt = shirt[y0:y1, x0:x1] > 0
    alpha = a * roi_shirt
    for c in range(3):
        src = art[:, :, c] * roi_shade
        dest = out[y0:y1, x0:x1, c]
        out[y0:y1, x0:x1, c] = src * alpha + dest * (1 - alpha)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def picks_preview(paths: list[Path], labels: list[str], dest: Path) -> None:
    imgs = [Image.open(p).convert("RGB") for p in paths]
    h = 1100
    scaled = []
    for im, lab in zip(imgs, labels):
        w = int(round(im.width * (h / im.height)))
        im = im.resize((w, h), Image.Resampling.LANCZOS)
        bar_h = 54
        canvas = Image.new("RGB", (w, h + bar_h), (32, 32, 32))
        canvas.paste(im, (0, 0))
        draw = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 28)
        except Exception:
            font = ImageFont.load_default()
        tw = draw.textlength(lab, font=font)
        draw.text(((w - tw) / 2, h + 12), lab, fill=(230, 230, 230), font=font)
        scaled.append(canvas)
    gap = 16
    total_w = sum(im.width for im in scaled) + gap * (len(scaled) + 1)
    total_h = scaled[0].height + gap * 2
    sheet = Image.new("RGB", (total_w, total_h), (24, 24, 24))
    x = gap
    for im in scaled:
        sheet.paste(im, (x, gap))
        x += im.width + gap
    sheet.save(dest, "JPEG", quality=92, subsampling=0)
    print(f"  picks preview {dest} {sheet.size}", flush=True)


def overlap_report(art_mask: np.ndarray, logo_r: Image.Image, xy: tuple[int, int]) -> dict:
    lw, lh = logo_r.size
    x, y = xy
    logo_a = np.asarray(logo_r)[:, :, 3] > 20
    roi = art_mask[y:y + lh, x:x + lw]
    ov = int((roi & logo_a).sum())
    return {"overlap_px": ov, "overlap_pct": 100.0 * ov / max(int(logo_a.sum()), 1)}


def main() -> None:
    PRINT_V2.mkdir(parents=True, exist_ok=True)
    logo_r = make_logo()
    lw, lh = logo_r.size
    assert (lw, lh) == (1500, 434), (lw, lh)
    logo_x = CANVAS_W - RIGHT_MARGIN - lw
    logo_y = CANVAS_H - BOTTOM_MARGIN - lh
    print(f"logo {lw}x{lh} at ({logo_x},{logo_y})  "
          f"right_margin={CANVAS_W - (logo_x + lw)} bottom_margin={CANVAS_H - (logo_y + lh)}",
          flush=True)

    prints = []
    labels = []
    for slug, label in SLUGS:
        src_path = PRINT / slug
        print(f"== {slug} ==", flush=True)
        src = Image.open(src_path).convert("RGBA")
        assert src.size == (CANVAS_W, CANVAS_H)

        # Art mask excluding the old logo box
        arr = np.asarray(src)
        art_mask = arr[:, :, 3] > 8
        art_mask[OLD_LOGO_Y:OLD_LOGO_Y + lh, OLD_LOGO_X:OLD_LOGO_X + lw] = False
        ys, xs = np.where(art_mask)
        art_box = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        print(f"  art bbox {art_box}", flush=True)
        rep = overlap_report(art_mask, logo_r, (logo_x, logo_y))
        print(f"  overlap with new logo: {rep}", flush=True)

        cleaned = strip_old_logo(src, logo_r)
        # Confirm old logo region is empty
        c_arr = np.asarray(cleaned)
        leftover = int(c_arr[OLD_LOGO_Y:OLD_LOGO_Y + lh, OLD_LOGO_X:OLD_LOGO_X + lw, 3].max())
        print(f"  old-logo-box leftover max alpha={leftover}", flush=True)

        out = place_logo(cleaned, logo_r, (logo_x, logo_y))
        dest = PRINT_V2 / slug
        save_print_png(out, dest)
        prints.append(out)
        labels.append(label)

        # Sanity: dimensions / dpi / mode
        chk = Image.open(dest)
        print(f"  verify {chk.size} {chk.mode} dpi={chk.info.get('dpi')} icc={'icc_profile' in chk.info}",
              flush=True)

    # Mockups, matching the original build_prints.py path
    print("== mockups ==", flush=True)
    tee0 = np.asarray(Image.open("/workspace/ashley/mens-ideas/blank-tee.jpg").convert("RGB"))
    scale = 2.5
    tw, th = int(tee0.shape[1] * scale), int(tee0.shape[0] * scale)
    tee_black = np.asarray(Image.fromarray(tee0).resize((tw, th), Image.Resampling.LANCZOS))
    shirt0 = shirt_mask(tee0)
    shirt = cv2.resize(shirt0, (tw, th), interpolation=cv2.INTER_NEAREST)
    box = chest_box(tw, th, scale)
    print(f"  tee {tw}x{th} chest box {box}", flush=True)

    black_paths = []
    for print_im, (slug, label) in zip(prints, SLUGS):
        mb = composite_mockup(tee_black, shirt, print_im, box)
        bp = MOCK / f"{Path(slug).stem}_black_v2.jpg"
        mb.save(bp, "JPEG", quality=92, subsampling=0)
        print(f"  {bp.name} {mb.size}", flush=True)
        black_paths.append(bp)

    picks_preview(black_paths, labels, MOCK / "picks-preview-v2.jpg")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
