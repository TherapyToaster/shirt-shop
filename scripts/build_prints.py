#!/usr/bin/env python3
"""Build Mr. Toasty print files (4500x5400, 300 DPI, sRGB), logo asset, and mockups."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageDraw, ImageFilter, ImageFont, ImageOps

ROOT = Path("/workspace/shirt-shop")
CAND = ROOT / "candidates"
WORK = ROOT / "work"
MASKS = WORK / "masks"
ASSETS = ROOT / "assets"
PRINT = ROOT / "print"
MOCK = ROOT / "mockups"
REMBG = WORK / "rembg-tests"

CANVAS_W, CANVAS_H = 4500, 5400
DPI = 300
SIDE_MARGIN = 240
TOP_MARGIN = 260
LOGO_WIDTH = 1500
LOGO_BOTTOM = 220
ART_LOGO_GAP = 120

for d in (MASKS, ASSETS, PRINT, MOCK):
    d.mkdir(parents=True, exist_ok=True)


def srgb_icc() -> bytes:
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


ICC = srgb_icc()


def save_print_png(im: Image.Image, path: Path) -> None:
    assert im.size == (CANVAS_W, CANVAS_H) and im.mode == "RGBA"
    im.save(path, "PNG", dpi=(DPI, DPI), icc_profile=ICC, optimize=False)
    print(f"  saved {path} {im.size} {path.stat().st_size/1e6:.1f}MB", flush=True)


def save_preview_rgba(im: Image.Image, path: Path, bg=(128, 128, 128), max_side=900) -> None:
    prev = im.copy()
    prev.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", prev.size, bg + ((255,) if len(bg) == 3 else ()))
    canvas.alpha_composite(prev)
    canvas.convert("RGB").save(path, "JPEG", quality=92)
    print(f"  preview {path.name}", flush=True)


def unpremultiply(rgba: np.ndarray, floor: float = 0.12) -> np.ndarray:
    """Recover edge color assuming blend-over-black; skip very faint pixels."""
    out = rgba.copy()
    rgb = rgba[:, :, :3].astype(np.float32)
    a = rgba[:, :, 3].astype(np.float32) / 255.0
    sel = (a > floor) & (a < 0.999)
    if not sel.any():
        return out
    rec = np.clip(rgb[sel] / np.maximum(a[sel, None], 1e-3), 0, 255)
    out[:, :, :3][sel] = rec.astype(np.uint8)
    return out


def soft_from_max(rgb: np.ndarray, lo: int = 12, hi: int = 36) -> np.ndarray:
    mx = rgb.max(axis=2).astype(np.float32)
    return np.clip((mx - lo) * 255.0 / max(hi - lo, 1), 0, 255).astype(np.uint8)


def grow_into(seed: np.ndarray, allow: np.ndarray, radius: int = 9, rounds: int = 20) -> np.ndarray:
    sub = (seed > 40).astype(np.uint8)
    allow_u = allow.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius, radius))
    for _ in range(rounds):
        dil = cv2.dilate(sub, k)
        new = (dil > 0) & (allow_u > 0) & (sub == 0)
        if int(new.sum()) == 0:
            break
        sub = np.where(new, 1, sub).astype(np.uint8)
    return sub


def badge_erase_mask(rgb: np.ndarray, band_frac: float = 0.80, dilate_px: int = 18,
                     box: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Mask covering a bottom corner MR ToaSty badge (color CC + optional box)."""
    H, W, _ = rgb.shape
    a = soft_from_max(rgb, 14, 40)
    band_y = int(H * band_frac)
    region = (a[band_y:] > 40).astype(np.uint8)
    # drop tiny speckles
    region = cv2.morphologyEx(region, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(region, 8)
    mask = np.zeros((H, W), np.uint8)
    # keep reasonably large components (the badge, possibly split M / body)
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        x, y, w, h = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        cy = band_y + y + h / 2
        cx = x + w / 2
        # badge lives in the bottom 22% and is wider than a drip
        if area >= 400 and cy > H * 0.86 and w >= 40:
            mask[band_y:][lab == i] = 255
    if box is not None:
        x0, y0, x1, y1 = box
        mask[y0:y1, x0:x1] = 255
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1))
        mask = cv2.dilate(mask, k)
    return mask


def bbox_of(alpha: np.ndarray, thr: int = 12, pad: int = 0) -> tuple[int, int, int, int]:
    ys, xs = np.where(alpha > thr)
    if len(xs) == 0:
        h, w = alpha.shape
        return 0, 0, w, h
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    h, w = alpha.shape
    return max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)


def crop_to_bbox(rgba: np.ndarray, pad: int = 8) -> np.ndarray:
    x0, y0, x1, y1 = bbox_of(rgba[:, :, 3], pad=pad)
    return rgba[y0:y1, x0:x1]


def mask_hooded(rgb: np.ndarray) -> np.ndarray:
    rem = np.asarray(Image.open(REMBG / "hooded_isnet-general-use.png").convert("RGBA"))
    seed = rem[:, :, 3]
    r, g, b = rgb[:, :, 0].astype(np.int16), rgb[:, :, 1].astype(np.int16), rgb[:, :, 2].astype(np.int16)
    yellow = ((r > 70) & (g > 40) & (r >= g - 15) & ((r + g) / 2 > b + 25) & (r > b + 18)).astype(np.uint8)
    grown = grow_into(seed, yellow, radius=9, rounds=22)
    alpha = np.maximum(seed, (grown * 255).astype(np.uint8))
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    H, W = alpha.shape
    near = cv2.dilate((seed > 40).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    added = ((alpha > 40) & (seed <= 40)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(added, 8)
    for i in range(1, n):
        x, y, w, h, area = (stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP],
                            stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT],
                            stats[i, cv2.CC_STAT_AREA])
        cx = x + w / 2
        isolated = not bool(near[lab == i].any())
        right_blotch = (cx > W * 0.68) and (w > 40)
        if isolated or right_blotch:
            alpha[lab == i] = 0
    # Isolated lower-left backdrop islands (weakly attached to the restored drape)
    region = np.zeros((H, W), np.uint8)
    region[1850:, :680] = (alpha[1850:, :680] > 30).astype(np.uint8)
    n2, lab2, stats2, _ = cv2.connectedComponentsWithStats(region, 8)
    for i in range(1, n2):
        if stats2[i, cv2.CC_STAT_AREA] < 25000:
            alpha[lab2 == i] = 0
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.6)
    return alpha



def mask_toasty_cap(rgb: np.ndarray) -> tuple:
    # rembg drops smoke/splatters; use non-black color key
    alpha = soft_from_max(rgb, lo=10, hi=32)
    alpha[alpha < 10] = 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    hard = cv2.morphologyEx((alpha > 80).astype(np.uint8), cv2.MORPH_CLOSE, k)
    alpha = np.maximum(alpha, hard * 255)
    # Full embroidered badge: purple/cyan outline CC, fill, dilate; protect pink drips.
    H, W, _ = rgb.shape
    r, g, b = rgb[:, :, 0].astype(np.int16), rgb[:, :, 1].astype(np.int16), rgb[:, :, 2].astype(np.int16)
    purple = ((r > 60) & (b > 80) & (g < 180) & (np.abs(r - b) < 70) & (r + b > g + 40))
    cyan = ((b > 80) & (g > 80) & (b > r + 20) & (g > r))
    combo = (purple | cyan).astype(np.uint8)
    combo[:2000] = 0
    combo[:, :900] = 0
    combo = cv2.morphologyEx(combo, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(combo, 8)
    best, bi = 0, 0
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_WIDTH] > best and stats[i, cv2.CC_STAT_AREA] > 2000:
            best, bi = int(stats[i, cv2.CC_STAT_WIDTH]), i
    bmask = np.zeros((H, W), np.uint8)
    if bi:
        bmask[lab == bi] = 255
        bmask = cv2.morphologyEx(bmask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
        ff = np.where(bmask > 0, 0, 255).astype(np.uint8)
        cv2.floodFill(ff, None, (0, 0), 0)
        bmask[ff == 255] = 255
        bmask = cv2.dilate(bmask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
        core = cv2.dilate((lab == bi).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        pink = ((r > 140) & (b > 70) & (r > g + 25) & (b > g - 10)).astype(np.uint8)
        pink[core > 0] = 0
        bmask[pink > 0] = 0
        print(f"    #2 badge outline w={best} erase bbox={cv2.boundingRect(bmask)}", flush=True)
    else:
        print("    WARNING: #2 badge outline not found", flush=True)
    alpha = alpha.copy()
    alpha[bmask > 0] = 0
    return alpha, bmask



def mask_stay_toasty(rgb: np.ndarray) -> np.ndarray:
    rem = np.asarray(Image.open(REMBG / "stay-toasty_isnet-general-use.png").convert("RGBA"))
    seed = rem[:, :, 3]
    r, g, b = rgb[:, :, 0].astype(np.int16), rgb[:, :, 1].astype(np.int16), rgb[:, :, 2].astype(np.int16)
    # flames / gold drips / sparks
    fire = ((r > 90) & (g > 30) & (r > b + 30) & (g > b)).astype(np.uint8)
    grown = grow_into(seed, fire, radius=7, rounds=14)
    alpha = np.maximum(seed, (grown * 255).astype(np.uint8))
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.6)
    return alpha


def mask_stay_soft_bg(rgb: np.ndarray, subject: np.ndarray) -> np.ndarray:
    """Mostly-opaque navy studio wall around the trio, feathered edges."""
    hard = (subject > 20).astype(np.uint8)
    # dilate to include a generous ring of the textured wall
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (161, 161))
    halo = cv2.dilate(hard, k)
    # also keep a rounded-rect covering the main frame so side skulls sit on wall
    H, W = subject.shape
    x0, y0, x1, y1 = bbox_of(subject, thr=20, pad=40)
    rr = np.zeros((H, W), np.uint8)
    # inset slightly from image edges so the wall doesn't go edge-to-edge
    pad_x, pad_y = 36, 28
    cv2.rectangle(rr, (max(pad_x, x0), max(pad_y, y0)), (min(W - pad_x, x1), min(H - pad_y, y1)), 255, -1)
    # rounded by blur later
    base = np.maximum(halo * 255, rr)
    # feather
    feather = cv2.GaussianBlur(base, (0, 0), 36)
    # keep subject fully opaque
    out = np.maximum(feather, np.where(subject > 40, 255, 0).astype(np.uint8))
    return out


def mask_xeyes(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    alpha = soft_from_max(rgb, lo=11, hi=30)
    alpha[alpha < 8] = 0
    H, W, _ = rgb.shape
    # known badge box from the jfif tight crop, padded; drips end above this
    box = (650, 2470, W, 2730)
    bmask = badge_erase_mask(rgb, band_frac=0.84, dilate_px=12, box=box)
    # do not erase yellow drips that merely pass near the box: subtract tall thin yellow
    r, g, b = rgb[:, :, 0].astype(np.int16), rgb[:, :, 1].astype(np.int16), rgb[:, :, 2].astype(np.int16)
    yellow_drip = (r > 120) & (g > 70) & (b < 80) & (r > b + 50)
    # only protect drips that extend from above the badge (connected upward)
    protect = np.zeros((H, W), np.uint8)
    protect[:2470][yellow_drip[:2470]] = 255
    protect = cv2.dilate(protect, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    # grow protect a little downward into yellow so drip tips survive
    for _ in range(8):
        dil = cv2.dilate(protect, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        add = (dil > 0) & yellow_drip & (protect == 0)
        if int(add.sum()) == 0:
            break
        protect = np.where(add, 255, protect).astype(np.uint8)
    bmask = bmask.copy()
    bmask[protect > 0] = 0
    alpha = alpha.copy()
    alpha[bmask > 0] = 0
    return alpha, bmask


def scale_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return np.array(Image.fromarray(mask).resize(size, Image.Resampling.LANCZOS))


def rgba_from(rgb: np.ndarray, alpha: np.ndarray, decontam: bool = True) -> np.ndarray:
    if alpha.shape[:2] != rgb.shape[:2]:
        alpha = scale_mask(alpha, (rgb.shape[1], rgb.shape[0]))
    rgba = np.dstack([rgb, alpha])
    if decontam:
        rgba = unpremultiply(rgba, floor=0.14)
    return rgba


def build_logo_asset() -> Image.Image:
    # Graphic logo: Lanczos from the clean keyed crop beats ESRGAN (which added a glow fringe).
    src = Image.open(WORK / "logo-alpha-v2.png").convert("RGBA")
    scale = 4
    up = src.resize((src.width * scale, src.height * scale), Image.Resampling.LANCZOS)
    arr = np.asarray(up)
    rgb, a = arr[:, :, :3], arr[:, :, 3].astype(np.float32)
    # tighten outer fringe, keep antialiased edge
    a = np.clip((a - 14) * 255.0 / 230.0, 0, 255)
    rgba = unpremultiply(np.dstack([rgb, a.round().astype(np.uint8)]), floor=0.10)
    # very light unsharp on RGB only
    tmp = Image.fromarray(rgba, "RGBA")
    rgb_s = tmp.convert("RGB").filter(ImageFilter.UnsharpMask(radius=1.2, percent=70, threshold=2))
    rgba = np.dstack([np.asarray(rgb_s), rgba[:, :, 3]])
    # trim
    x0, y0, x1, y1 = bbox_of(rgba[:, :, 3], thr=8, pad=8)
    logo = Image.fromarray(rgba[y0:y1, x0:x1], "RGBA")
    dest = ASSETS / "mr-toasty-logo.png"
    logo.save(dest, "PNG", dpi=(DPI, DPI), icc_profile=ICC)
    print(f"  logo asset {dest} {logo.size} {dest.stat().st_size/1e3:.0f}KB", flush=True)
    for name, bg in (("gray", (140, 140, 140)), ("white", (255, 255, 255)), ("black", (0, 0, 0))):
        save_preview_rgba(logo, WORK / f"logo-final-{name}.jpg", bg=bg, max_side=1200)
    return logo


def compose_canvas(art_rgba: np.ndarray, logo: Image.Image, soft_keep_full: bool = False) -> Image.Image:
    """Center art in the top box (contain, top-anchored), logo fixed bottom-center."""
    canvas = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    lw = LOGO_WIDTH
    lh = int(round(logo.height * (lw / logo.width)))
    logo_r = logo.resize((lw, lh), Image.Resampling.LANCZOS)
    # slightly sharpen logo after downscale
    logo_r = logo_r.filter(ImageFilter.UnsharpMask(radius=1.0, percent=60, threshold=2))
    logo_x = (CANVAS_W - lw) // 2
    logo_y = CANVAS_H - LOGO_BOTTOM - lh
    canvas.alpha_composite(logo_r, (logo_x, logo_y))

    art_box_w = CANVAS_W - 2 * SIDE_MARGIN
    art_box_h = logo_y - ART_LOGO_GAP - TOP_MARGIN
    art = art_rgba
    if not soft_keep_full:
        art = crop_to_bbox(art, pad=10)
    ah, aw = art.shape[0], art.shape[1]
    scale = min(art_box_w / aw, art_box_h / ah)
    nw, nh = int(round(aw * scale)), int(round(ah * scale))
    art_im = Image.fromarray(art, "RGBA").resize((nw, nh), Image.Resampling.LANCZOS)
    art_im = art_im.filter(ImageFilter.UnsharpMask(radius=1.1, percent=70, threshold=2))
    ax = SIDE_MARGIN + (art_box_w - nw) // 2
    ay = TOP_MARGIN  # top-anchored
    canvas.alpha_composite(art_im, (ax, ay))
    print(f"    art {aw}x{ah} -> {nw}x{nh} at ({ax},{ay}); logo {lw}x{lh} at ({logo_x},{logo_y}); scale={scale:.3f}", flush=True)
    return canvas


def load_upscaled(stem: str, scale_name: str) -> np.ndarray:
    p = WORK / f"{stem}_{scale_name}.png"
    if not p.exists():
        raise FileNotFoundError(p)
    return np.asarray(Image.open(p).convert("RGB"))


def make_white_tee(tee: np.ndarray, shirt: np.ndarray) -> np.ndarray:
    lum = tee.mean(axis=2).astype(np.float32)
    slum = lum[shirt > 0]
    mid = np.percentile(slum, 70)
    shade = lum / max(mid, 1.0)
    # blur kills sensor/jpeg grain but keeps large folds
    shade = cv2.GaussianBlur(shade, (0, 0), 2.2)
    shade = np.clip(shade, 0.72, 1.12)
    # compress contrast so folds stay subtle on white fabric
    shade = 0.82 + 0.18 * ((shade - 0.72) / (1.12 - 0.72))
    white = np.clip(246.0 * shade, 0, 255)
    out = tee.copy().astype(np.float32)
    m = (shirt > 0)
    for c in range(3):
        out[:, :, c][m] = white[m]
    return np.clip(out, 0, 255).astype(np.uint8)


def shirt_mask(tee: np.ndarray) -> np.ndarray:
    lum = tee.mean(axis=2)
    # works for the black tee on mid-gray; for white tee we'll reuse the black mask
    m = (lum < 90).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # largest CC
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (lab == i).astype(np.uint8)
    return m


def chest_box(tee_w: int, tee_h: int, scale: float) -> tuple[int, int, int, int]:
    """Print area on the upscaled blank tee (full 15x18 layout, aspect 5:6)."""
    # Measured on the 1024 original: body center ~510, print top ~268, width ~428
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
    # only draw on the shirt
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
    # uniform height
    h = 1100
    scaled = []
    for im, lab in zip(imgs, labels):
        w = int(round(im.width * (h / im.height)))
        im = im.resize((w, h), Image.Resampling.LANCZOS)
        # caption bar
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


def main() -> None:
    print("== logo asset ==", flush=True)
    logo = build_logo_asset()

    pieces = []

    # ----- #1 Hooded yellow Skullz -----
    print("== #1 hooded-yellow-skullz ==", flush=True)
    stem = "TherapyToaster_2121565655690334426_hooded-yellow-skullz"
    src = np.asarray(Image.open(CAND / f"{stem}.jpg").convert("RGB"))
    a1 = mask_hooded(src)
    Image.fromarray(a1).save(MASKS / "hooded-alpha.png")
    rgb1 = load_upscaled(stem, "x2")
    rgba1 = crop_to_bbox(rgba_from(rgb1, a1), pad=8)
    Image.fromarray(rgba1).save(MASKS / "hooded-cutout.png")
    save_preview_rgba(Image.fromarray(rgba1), MASKS / "hooded-cutout.jpg", bg=(90, 90, 90))
    p1 = compose_canvas(rgba1, logo)
    save_print_png(p1, PRINT / "hooded-yellow-skullz_4500x5400.png")
    save_preview_rgba(p1, MASKS / "print-hooded-gray.jpg", bg=(128, 128, 128), max_side=1000)
    save_preview_rgba(p1, MASKS / "print-hooded-black.jpg", bg=(0, 0, 0), max_side=1000)
    pieces.append(("hooded-yellow-skullz", p1, "Hooded yellow Skullz"))

    # ----- #2 Toasty-cap Skullz -----
    print("== #2 toasty-cap-skullz ==", flush=True)
    stem = "TherapyToaster_2121524344245342423_toasty-cap-skullz"
    src = np.asarray(Image.open(CAND / f"{stem}.jpg").convert("RGB"))
    a2, b2 = mask_toasty_cap(src)
    Image.fromarray(a2).save(MASKS / "toasty-cap-alpha.png")
    Image.fromarray(b2).save(MASKS / "toasty-cap-badge-erase.png")
    # debug badge overlay
    ov = src.copy()
    ov[b2 > 0] = (ov[b2 > 0] * 0.3 + np.array([255, 0, 255]) * 0.7).astype(np.uint8)
    Image.fromarray(ov).crop((900, 2000, src.shape[1], src.shape[0])).save(MASKS / "toasty-cap-badge-overlay.jpg", quality=92)
    rgb2 = load_upscaled(stem, "x2")
    rgba2 = crop_to_bbox(rgba_from(rgb2, a2), pad=8)
    save_preview_rgba(Image.fromarray(rgba2), MASKS / "toasty-cap-cutout.jpg", bg=(90, 90, 90))
    p2 = compose_canvas(rgba2, logo)
    save_print_png(p2, PRINT / "toasty-cap-skullz_4500x5400.png")
    save_preview_rgba(p2, MASKS / "print-toasty-cap-gray.jpg", bg=(128, 128, 128), max_side=1000)
    save_preview_rgba(p2, MASKS / "print-toasty-cap-black.jpg", bg=(0, 0, 0), max_side=1000)
    pieces.append(("toasty-cap-skullz", p2, "Toasty-cap Skullz"))

    # ----- #3 Stay Toasty three Skullz -----
    print("== #3 stay-toasty-three-skullz ==", flush=True)
    stem = "TherapyToaster_2120005552075878618_stay-toasty-three-skullz"
    src = np.asarray(Image.open(CAND / f"{stem}.jpg").convert("RGB"))
    a3 = mask_stay_toasty(src)
    Image.fromarray(a3).save(MASKS / "stay-toasty-alpha.png")
    # prefer 4x (already ~4x the 1408 source)
    rgb3 = load_upscaled(stem, "x4")
    rgba3 = crop_to_bbox(rgba_from(rgb3, a3, decontam=True), pad=8)
    save_preview_rgba(Image.fromarray(rgba3), MASKS / "stay-toasty-cutout.jpg", bg=(90, 90, 90))
    p3 = compose_canvas(rgba3, logo)
    save_print_png(p3, PRINT / "stay-toasty-three-skullz_4500x5400.png")
    save_preview_rgba(p3, MASKS / "print-stay-gray.jpg", bg=(128, 128, 128), max_side=1000)
    save_preview_rgba(p3, MASKS / "print-stay-black.jpg", bg=(0, 0, 0), max_side=1000)

    a3s = mask_stay_soft_bg(src, a3)
    Image.fromarray(a3s).save(MASKS / "stay-toasty-soft-alpha.png")
    # for soft-bg, include the navy wall (don't decontam, wall isn't over black)
    rgba3s = rgba_from(rgb3, a3s, decontam=False)
    # keep full (or light crop of feather)
    rgba3s = crop_to_bbox(rgba3s, pad=2)
    save_preview_rgba(Image.fromarray(rgba3s), MASKS / "stay-toasty-soft-cutout.jpg", bg=(90, 90, 90))
    p3s = compose_canvas(rgba3s, logo, soft_keep_full=True)
    save_print_png(p3s, PRINT / "stay-toasty-three-skullz_soft-bg_4500x5400.png")
    save_preview_rgba(p3s, MASKS / "print-stay-soft-gray.jpg", bg=(128, 128, 128), max_side=1000)
    save_preview_rgba(p3s, MASKS / "print-stay-soft-black.jpg", bg=(0, 0, 0), max_side=1000)
    pieces.append(("stay-toasty-three-skullz", p3s, "Stay Toasty (soft bg)"))

    # ----- #4 X-eyes skull -----
    print("== #4 x-eyes-skull ==", flush=True)
    stem = "TherapyToaster_2121852316487659765_x-eyes-skull"
    src = np.asarray(Image.open(CAND / f"{stem}.jpg").convert("RGB"))
    a4, b4 = mask_xeyes(src)
    Image.fromarray(a4).save(MASKS / "x-eyes-alpha.png")
    Image.fromarray(b4).save(MASKS / "x-eyes-badge-erase.png")
    ov = src.copy()
    ov[b4 > 0] = (ov[b4 > 0] * 0.3 + np.array([255, 0, 255]) * 0.7).astype(np.uint8)
    Image.fromarray(ov).crop((600, 2400, src.shape[1], src.shape[0])).save(MASKS / "x-eyes-badge-overlay.jpg", quality=92)
    rgb4 = load_upscaled(stem, "x2")
    rgba4 = crop_to_bbox(rgba_from(rgb4, a4), pad=8)
    save_preview_rgba(Image.fromarray(rgba4), MASKS / "x-eyes-cutout.jpg", bg=(90, 90, 90))
    p4 = compose_canvas(rgba4, logo)
    save_print_png(p4, PRINT / "x-eyes-skull_4500x5400.png")
    save_preview_rgba(p4, MASKS / "print-xeyes-gray.jpg", bg=(128, 128, 128), max_side=1000)
    save_preview_rgba(p4, MASKS / "print-xeyes-black.jpg", bg=(0, 0, 0), max_side=1000)
    pieces.append(("x-eyes-skull", p4, "X-eyes skull"))

    # also keep transparent #3 for white mockup
    pieces_white_special = {"stay-toasty-three-skullz": p3}

    # ----- mockups -----
    print("== mockups ==", flush=True)
    tee0 = np.asarray(Image.open("/workspace/ashley/mens-ideas/blank-tee.jpg").convert("RGB"))
    scale = 2.5
    tw, th = int(tee0.shape[1] * scale), int(tee0.shape[0] * scale)
    tee_black = np.asarray(Image.fromarray(tee0).resize((tw, th), Image.Resampling.LANCZOS))
    shirt0 = shirt_mask(tee0)
    shirt = cv2.resize(shirt0, (tw, th), interpolation=cv2.INTER_NEAREST)
    tee_white = make_white_tee(tee_black, shirt)
    Image.fromarray(tee_white).save(WORK / "blank-tee-white.jpg", quality=92)
    box = chest_box(tw, th, scale)
    print(f"  tee {tw}x{th} chest box {box}", flush=True)

    black_paths = []
    labels = []
    for slug, print_im, label in pieces:
        mb = composite_mockup(tee_black, shirt, print_im, box)
        bp = MOCK / f"{slug}_black.jpg"
        mb.save(bp, "JPEG", quality=92, subsampling=0)
        print(f"  {bp.name} {mb.size}", flush=True)
        black_paths.append(bp)
        labels.append(label)
        # white: use transparent cutout for #3
        p_white = pieces_white_special.get(slug, print_im)
        mw = composite_mockup(tee_white, shirt, p_white, box)
        wp = MOCK / f"{slug}_white.jpg"
        mw.save(wp, "JPEG", quality=92, subsampling=0)
        print(f"  {wp.name} {mw.size}", flush=True)

    picks_preview(black_paths, labels, MOCK / "picks-preview.jpg")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
