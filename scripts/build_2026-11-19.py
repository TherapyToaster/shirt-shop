#!/usr/bin/env python3
"""Build print files and mockups for the 4 tees picked 2026-11-19.

Local files only — no Shopify/Printful writes.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import (
    Image,
    ImageCms,
    ImageDraw,
    ImageEnhance,
    ImageFilter,
    ImageFont,
)

sys.path.insert(0, "/workspace/shirt-shop/work")
import build_v2_logo as v2ref

ROOT = Path("/workspace/shirt-shop")
CAND = ROOT / "candidates"
WORK = ROOT / "work" / "2026-11-19"
PREV = WORK / "preview"
UPS = WORK / "upscale"
PRINT = ROOT / "print" / "2026-11-19"
MOCK = ROOT / "mockups"
ASSETS = ROOT / "assets"
ONNX = Path("/workspace/ashley/mens-skull-tees/work/esrgan.onnx")

CANVAS_W, CANVAS_H = 4500, 5400
DPI = 300
LOGO_W, LOGO_H = 1500, 434
LOGO_X = 2720
HEM_MARGIN = 40
Y_MAX = CANVAS_H - LOGO_H - HEM_MARGIN  # 4926
GAP_PREF, GAP_MIN, GAP_MAX = 60, 40, 80
SIDE_MARGIN = 240
TOP_MARGIN = 260

ICC = v2ref.srgb_icc()

SRCS = {
    "care-for-a-smoke-tee": {
        "src": CAND / "2026-11-15-2122109659087589847.jpg",
        "label": "Care for a Smoke",
        "url": "https://x.com/TherapyToaster/status/2122109659087589847",
    },
    "halo-prayer-skull-tee": {
        "src": CAND / "2026-11-15-2122174789930344511.jpg",
        "label": "Halo Prayer Skull",
        "url": "https://x.com/TherapyToaster/status/2122174789930344511",
    },
    "cosmic-cloud-skull-tee": {
        "src": CAND / "2026-11-15-2122190680759972010.jpg",
        "label": "Cosmic Cloud Skull",
        "url": "https://x.com/TherapyToaster/status/2122190680759972010",
    },
    "summer-i-hate-that-word-tee": {
        "src": CAND / "2026-11-15-2122028219343790282.jpg",
        "label": "Summer? I Hate That Word",
        "url": "https://x.com/TherapyToaster/status/2122028219343790282",
    },
}


def font(size: int) -> ImageFont.ImageFont:
    p = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    return ImageFont.truetype(p, size=size) if Path(p).exists() else ImageFont.load_default()


def save_jpg(im: Image.Image, path: Path, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im.convert("RGB").save(path, "JPEG", quality=quality, subsampling=0)


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, color=(255, 0, 255), opacity=0.55) -> Image.Image:
    out = rgb.astype(np.float32)
    m = (mask.astype(np.float32) / 255.0)[:, :, None]
    col = np.array(color, dtype=np.float32)
    out = out * (1 - m * opacity) + col * (m * opacity)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def rgba_on_bg(rgba: np.ndarray, bg) -> Image.Image:
    if isinstance(bg, tuple) and len(bg) == 3:
        canvas = Image.new("RGBA", (rgba.shape[1], rgba.shape[0]), bg + (255,))
    else:
        canvas = Image.new("RGBA", (rgba.shape[1], rgba.shape[0]), (0, 0, 0, 0))
    canvas.alpha_composite(Image.fromarray(rgba, "RGBA"))
    return canvas.convert("RGB")


def checker_bg(w: int, h: int, cell: int = 24) -> Image.Image:
    img = Image.new("RGB", (w, h), (180, 180, 180))
    d = ImageDraw.Draw(img)
    for y in range(0, h, cell):
        for x in range(0, w, cell):
            if ((x // cell) + (y // cell)) % 2 == 0:
                d.rectangle([x, y, x + cell - 1, y + cell - 1], fill=(140, 140, 140))
    return img


def rgba_on_checker(rgba: np.ndarray, cell: int = 24) -> Image.Image:
    bg = checker_bg(rgba.shape[1], rgba.shape[0], cell)
    bg = bg.convert("RGBA")
    bg.alpha_composite(Image.fromarray(rgba, "RGBA"))
    return bg.convert("RGB")


def alpha_boost(rgba: np.ndarray, gain: float = 6.0) -> Image.Image:
    """Brighten faint residual alpha so ghost badges show up."""
    rgb = rgba[:, :, :3].astype(np.float32)
    a = rgba[:, :, 3].astype(np.float32) / 255.0
    vis = np.clip(rgb * np.clip(a * gain, 0, 1)[:, :, None] + 16, 0, 255).astype(np.uint8)
    # also show alpha as a red tint where very faint
    faint = (rgba[:, :, 3] > 0) & (rgba[:, :, 3] < 40)
    vis = vis.copy()
    vis[faint] = (vis[faint] * 0.4 + np.array([255, 40, 40]) * 0.6).astype(np.uint8)
    return Image.fromarray(vis)


def thumb(im: Image.Image, max_side: int = 1100) -> Image.Image:
    out = im.copy()
    out.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return out


def soft_ramp(val: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((val.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1e-6), 0, 255).astype(np.uint8)


def unpremultiply_over(rgb: np.ndarray, alpha: np.ndarray, bg, floor: float = 0.12) -> np.ndarray:
    a = alpha.astype(np.float32) / 255.0
    out = rgb.astype(np.float32)
    bg = np.array(bg, dtype=np.float32)
    sel = (a > floor) & (a < 0.999)
    if sel.any():
        rec = (out[sel] - bg * (1.0 - a[sel, None])) / np.maximum(a[sel, None], 1e-3)
        out[sel] = rec
    opaque = a >= 0.999
    out[opaque] = rgb[opaque]
    return np.dstack([np.clip(out, 0, 255).astype(np.uint8), alpha])


def bbox_of(alpha: np.ndarray, thr: int = 12, pad: int = 0) -> tuple[int, int, int, int]:
    ys, xs = np.where(alpha > thr)
    if len(xs) == 0:
        h, w = alpha.shape
        return 0, 0, w, h
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    h, w = alpha.shape
    return max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)


def crop_to_bbox(rgba: np.ndarray, pad: int = 8) -> np.ndarray:
    x0, y0, x1, y1 = bbox_of(rgba[:, :, 3], pad=pad)
    return rgba[y0:y1, x0:x1]


def flood_from_border(seed: np.ndarray) -> np.ndarray:
    """Flood-fill True-seed pixels that touch the image border."""
    h, w = seed.shape
    s = (seed > 0).astype(np.uint8)
    # pixels that are NOT seed become barriers (1); seed is 0 so flood can travel
    ff = np.where(s > 0, 0, 1).astype(np.uint8)
    mask = np.zeros((h + 2, w + 2), np.uint8)
    # flood from every border seed pixel (use a virtual approach: set a 1-px
    # padded ring of seed around the image if the border has seed)
    # Easier: walk border and floodFill each seed pixel.
    border = []
    for x in range(w):
        if s[0, x]:
            border.append((x, 0))
        if s[h - 1, x]:
            border.append((x, h - 1))
    for y in range(h):
        if s[y, 0]:
            border.append((0, y))
        if s[y, w - 1]:
            border.append((w - 1, y))
    # unique-ish subsample for speed: floodFill will fill the connected component
    visited = np.zeros((h, w), np.uint8)
    out = np.zeros((h, w), np.uint8)
    for x, y in border:
        if visited[y, x]:
            continue
        # flood on copy of ff; 0-regions connected to (x,y)
        tmp = ff.copy()
        m = mask.copy()
        cv2.floodFill(tmp, m, (x, y), 2)
        comp = tmp == 2
        visited[comp] = 1
        out[comp] = 255
    return out


# ---------------------------------------------------------------------------
# Care for a Smoke
# ---------------------------------------------------------------------------
CARE_BADGE = (690, 2370, 1505, 2650)  # padded around tight 714,2398,1470,2621


def process_care(rgb: np.ndarray) -> dict:
    H, W, _ = rgb.shape
    r, g, b = rgb[:, :, 0].astype(np.int16), rgb[:, :, 1].astype(np.int16), rgb[:, :, 2].astype(np.int16)
    chroma = ((r + g) / 2.0 - b).astype(np.float32)
    mx = rgb.max(axis=2).astype(np.float32)

    # Grain in empty areas: chroma ~ -4.5, max p95 ~ 48. Smoke/art is yellow.
    a_chroma = soft_ramp(chroma, lo=1.0, hi=16.0)
    a_lum = soft_ramp(mx, lo=58.0, hi=95.0)  # only fairly bright; chroma catches wisps
    alpha = np.maximum(a_chroma, a_lum)

    # Kill residual grain: if chroma is at/under 0 and max is modest, zero.
    grain = (chroma < 1.0) & (mx < 62)
    alpha = alpha.copy()
    alpha[grain] = 0

    # Badge: force-clear a padded box (it's isolated on black — no inpaint needed)
    x0, y0, x1, y1 = CARE_BADGE
    badge_mask = np.zeros((H, W), np.uint8)
    badge_mask[y0:y1, x0:x1] = (alpha[y0:y1, x0:x1] > 8).astype(np.uint8) * 255
    # dilate to catch chalk halo
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    badge_mask[y0:y1, x0:x1] = cv2.dilate((alpha[y0:y1, x0:x1] > 8).astype(np.uint8) * 255, k)
    # also clear anything yellow in a slightly larger bottom-right band under the skull
    # (but never above y=2280, well below the drips)
    band = np.zeros((H, W), np.uint8)
    band[2280:, 640:] = (alpha[2280:, 640:] > 8).astype(np.uint8) * 255
    band = cv2.dilate(band, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    badge_mask = np.maximum(badge_mask, band)
    alpha[badge_mask > 0] = 0

    # Light blur of alpha for anti-aliased edges; re-zero grain
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.6)
    alpha[grain] = 0
    alpha[badge_mask > 0] = 0
    # Drop isolated faint grain far from the art
    near = cv2.dilate((alpha > 25).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    alpha[(alpha < 12) & (near == 0)] = 0

    bg = (31, 31, 35)
    rgba = unpremultiply_over(rgb, alpha, bg, floor=0.10)
    # After un-premultiply, zero rgb where alpha==0
    rgba[rgba[:, :, 3] == 0] = 0

    info = {
        "approach": (
            "Keyed the near-black charcoal background using yellow chroma plus a "
            "hard grain floor, so smoke wisps stay as partial alpha without a muddy haze. "
            "Erased the painted Mr. Toasty badge (isolated on black; no inpaint). "
            "Eye sockets and nasal cavity are left transparent so the black tee shows through."
        ),
        "badge_box": list(CARE_BADGE),
        "bg": list(bg),
    }
    return {"rgba": rgba, "badge_mask": badge_mask, "alpha": alpha, "info": info}


# ---------------------------------------------------------------------------
# Halo Prayer Skull / Cosmic Cloud Skull — painted-in badges
# ---------------------------------------------------------------------------

def match_logo_mask(rgb: np.ndarray, search_box: tuple[int, int, int, int],
                    scales: list[float], name: str) -> tuple[np.ndarray, dict]:
    """Template-match the official logo and return a dilated erase mask."""
    logo = np.asarray(Image.open(ASSETS / "mr-toasty-logo.png").convert("RGBA"))
    x0, y0, x1, y1 = search_box
    roi = rgb[y0:y1, x0:x1]
    roi_g = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    best = {"score": -1.0}
    for sc in scales:
        tw = max(32, int(round(logo.shape[1] * sc)))
        th = max(16, int(round(logo.shape[0] * sc)))
        if th >= roi_g.shape[0] or tw >= roi_g.shape[1]:
            continue
        tmpl = cv2.resize(logo, (tw, th), interpolation=cv2.INTER_AREA)
        tmpl_rgb = tmpl[:, :, :3]
        tmpl_a = tmpl[:, :, 3]
        tmpl_g = cv2.cvtColor(tmpl_rgb, cv2.COLOR_RGB2GRAY)
        # mask the template so transparent margins don't hurt the score
        res = cv2.matchTemplate(roi_g, tmpl_g, cv2.TM_CCOEFF_NORMED, mask=tmpl_a)
        minv, maxv, minl, maxl = cv2.minMaxLoc(res)
        if maxv > best["score"]:
            best = {
                "score": float(maxv),
                "xy": (x0 + int(maxl[0]), y0 + int(maxl[1])),
                "wh": (tw, th),
                "scale": sc,
                "tmpl": tmpl,
            }
    H, W, _ = rgb.shape
    mask = np.zeros((H, W), np.uint8)
    info = {"score": best.get("score", -1.0), "search_box": list(search_box)}
    if best["score"] < 0:
        return mask, info
    lx, ly = best["xy"]
    tw, th = best["wh"]
    tmpl = best["tmpl"]
    a = tmpl[:, :, 3]
    # dilate the logo alpha to cover painted glow / thick strokes
    core = cv2.dilate((a > 20).astype(np.uint8) * 255,
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)))
    # also a slightly tighter extra on the theater-mask side (right 30%)
    extra = cv2.dilate((a > 8).astype(np.uint8) * 255,
                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    use = np.maximum(core, extra)
    # paste into full mask
    y1e, x1e = min(H, ly + th), min(W, lx + tw)
    mh, mw = y1e - ly, x1e - lx
    if mh > 0 and mw > 0 and ly >= 0 and lx >= 0:
        mask[ly:y1e, lx:x1e] = np.maximum(mask[ly:y1e, lx:x1e], use[:mh, :mw])
    info.update({"xy": [lx, ly], "wh": [tw, th], "scale": best["scale"], "score": best["score"]})
    print(f"    logo match {name}: score={best['score']:.3f} xy=({lx},{ly}) {tw}x{th} scale={best['scale']:.3f}", flush=True)
    return mask, info


def color_expand_badge(rgb: np.ndarray, seed_mask: np.ndarray, box: tuple[int, int, int, int],
                       rounds: int = 8) -> np.ndarray:
    """Grow the badge mask into nearby logo-colored paint, staying inside box."""
    x0, y0, x1, y1 = box
    r, g, b = rgb[:, :, 0].astype(np.int16), rgb[:, :, 1].astype(np.int16), rgb[:, :, 2].astype(np.int16)
    # gold / yellow letter edges, purple ring, white letter fill, blue / flesh masks
    gold = (r > 140) & (g > 90) & (r > b + 20) & (g > b)
    purple = (r > 70) & (b > 90) & (np.abs(r - b) < 80) & (r + b > g + 40)
    white = (r > 180) & (g > 180) & (b > 170) & (np.abs(r.astype(int) - g) < 30)
    blue = (b > 120) & (b > r + 20) & (b > g - 10)
    flesh = (r > 130) & (g > 80) & (b > 60) & (r > g) & (r > b + 10) & (g > b - 20)
    allow = (gold | purple | white | blue | flesh).astype(np.uint8)
    allow_box = np.zeros(allow.shape, np.uint8)
    allow_box[y0:y1, x0:x1] = allow[y0:y1, x0:x1]
    seed = seed_mask.copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    for _ in range(rounds):
        dil = cv2.dilate(seed, k)
        add = (dil > 0) & (allow_box > 0) & (seed == 0)
        if int(add.sum()) == 0:
            break
        seed = np.where(add, 255, seed).astype(np.uint8)
    # close small holes inside letters
    seed = cv2.morphologyEx(seed, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    return seed


def badge_hull_from_match(rgb: np.ndarray, match_info: dict, dilate: int = 25, cap_top: int = 0) -> np.ndarray:
    """Fat hull around the matched official logo so the painted badge is fully covered."""
    H, W, _ = rgb.shape
    logo = np.asarray(Image.open(ASSETS / "mr-toasty-logo.png").convert("RGBA"))
    lx, ly = match_info["xy"]
    tw, th = match_info["wh"]
    tmpl = cv2.resize(logo, (tw, th), interpolation=cv2.INTER_AREA)
    core = cv2.dilate((tmpl[:, :, 3] > 12).astype(np.uint8) * 255,
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate)))
    m = np.zeros((H, W), np.uint8)
    y1, x1 = min(H, ly + th), min(W, lx + tw)
    if y1 > ly and x1 > lx and ly >= 0 and lx >= 0:
        m[ly:y1, lx:x1] = core[: y1 - ly, : x1 - lx]
    if cap_top:
        m[:cap_top] = 0
    hull = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35)))
    hull = cv2.morphologyEx(hull, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    return hull


def seamless_from_above(rgb: np.ndarray, mask: np.ndarray, dy: int) -> np.ndarray:
    """Clone texture from `dy` pixels above and Poisson-blend it into the badge hole."""
    H, W, _ = rgb.shape
    ys, xs = np.indices((H, W))
    sy = np.clip(ys - dy, 0, H - 1)
    src = rgb[sy, xs]
    m = (mask > 0).astype(np.uint8) * 255
    ys2, xs2 = np.where(m > 0)
    x0 = max(0, int(xs2.min()) - 8)
    y0 = max(0, int(ys2.min()) - 8)
    x1 = min(W, int(xs2.max()) + 9)
    y1 = min(H, int(ys2.max()) + 9)
    mc = m[y0:y1, x0:x1].copy()
    mc[:3, :] = 0
    mc[-3:, :] = 0
    mc[:, :3] = 0
    mc[:, -3:] = 0
    center = (int((x1 - x0) / 2), int((y1 - y0) / 2))
    try:
        mixed = cv2.seamlessClone(src[y0:y1, x0:x1], rgb[y0:y1, x0:x1], mc, center, cv2.NORMAL_CLONE)
        out = rgb.copy()
        out[y0:y1, x0:x1] = mixed
        return out
    except cv2.error as e:
        print(f"    seamlessClone failed ({e}); falling back to copy+Telea", flush=True)
        out = rgb.copy()
        out[m > 0] = src[m > 0]
        leftover = (m > 0)
        # if source landed inside the mask, Telea the leftovers
        src_in_mask = leftover & (mask[sy, xs] > 0)
        if src_in_mask.any():
            bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
            out = cv2.cvtColor(cv2.inpaint(bgr, src_in_mask.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA),
                               cv2.COLOR_BGR2RGB)
        return out


def inpaint_rgb(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Deprecated leftover; kept so older helpers don't break."""
    m = cv2.dilate((mask > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return cv2.cvtColor(cv2.inpaint(bgr, m, 5, cv2.INPAINT_TELEA), cv2.COLOR_BGR2RGB)


def process_halo(rgb: np.ndarray) -> dict:
    H, W, _ = rgb.shape
    # Search window around the painted badge (from the grid)
    search = (900, 1840, W, min(H, 2260))
    scales = [s / 2443.0 for s in range(700, 1050, 20)]  # target widths
    seed, match_info = match_logo_mask(rgb, search, scales, "halo")
    if match_info.get("score", 0) < 0.35:
        print("    WARNING: weak halo logo match, using fallback box", flush=True)
        seed[1900:2220, 960:] = 255
        badge = color_expand_badge(rgb, seed, (920, 1860, W, 2260), rounds=10)
        badge[:1860] = 0
        badge = cv2.morphologyEx(badge, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    else:
        badge = badge_hull_from_match(rgb, match_info, dilate=25, cap_top=1860)
    cleaned = seamless_from_above(rgb, badge, dy=260)

    # Paper / canvas margins: low-chroma near-white connected to the border.
    # Protect the yellow halo ring (high chroma).
    mx = cleaned.max(axis=2)
    mn = cleaned.min(axis=2)
    chroma = mx.astype(np.int16) - mn.astype(np.int16)
    paper_seed = ((mn > 190) & (chroma < 28)).astype(np.uint8)
    paper = flood_from_border(paper_seed)
    # grow a few px into off-white speckles along the ragged edge
    offwhite = ((mn > 170) & (chroma < 36)).astype(np.uint8)
    paper = cv2.dilate(paper, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    paper = np.where((paper > 0) | ((cv2.dilate((paper > 0).astype(np.uint8),
                     cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0) & (offwhite > 0)),
                     255, 0).astype(np.uint8)
    paper = flood_from_border(((paper > 0) | (paper_seed > 0)).astype(np.uint8) * 255)

    alpha = np.full((H, W), 255, np.uint8)
    alpha[paper > 0] = 0
    # tidy / slightly feather the ragged paper edge
    alpha = cv2.GaussianBlur(alpha, (0, 0), 1.2)
    alpha[paper > 0] = np.minimum(alpha[paper > 0], 0)
    # re-feather: blur then force paper to 0, keep a soft fringe just inside the paint
    edge = cv2.dilate((paper > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    feather = cv2.GaussianBlur(((edge == 0) | (paper == 0)).astype(np.uint8) * 255, (0, 0), 1.4)
    # simpler tidy feather:
    alpha = np.where(paper > 0, 0, 255).astype(np.uint8)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 1.3)

    rgba = np.dstack([cleaned, alpha])
    rgba[rgba[:, :, 3] == 0] = 0
    info = {
        "approach": (
            "Kept the full painted scene as a panel (not a subject cutout) and removed "
            "the white paper margins with a border flood, leaving the natural brush edges "
            "slightly feathered. Inpainted the painted Mr. Toasty badge before placing "
            "the standard logo below the panel."
        ),
        "match": {k: match_info[k] for k in match_info if k != "tmpl"},
    }
    return {"rgba": rgba, "badge_mask": badge, "cleaned_rgb": cleaned, "paper": paper,
            "alpha": alpha, "info": info, "seed": seed}


def process_cosmic(rgb: np.ndarray) -> dict:
    H, W, _ = rgb.shape
    search = (600, 2380, W, H)
    scales = [s / 2443.0 for s in range(700, 1100, 20)]
    seed, match_info = match_logo_mask(rgb, search, scales, "cosmic")
    if match_info.get("score", 0) < 0.35:
        print("    WARNING: weak cosmic logo match, using fallback box", flush=True)
        seed[2440:2710, 640:] = 255
        badge = color_expand_badge(rgb, seed, (620, 2400, W, H), rounds=10)
        badge[:2400] = 0
        badge = cv2.morphologyEx(badge, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    else:
        badge = badge_hull_from_match(rgb, match_info, dilate=25, cap_top=2400)
    cleaned = seamless_from_above(rgb, badge, dy=200)

    # Full-bleed painting: keep a clean rectangular panel with a short feathered edge.
    alpha = np.full((H, W), 255, np.uint8)
    # 10 px feather inward from each edge
    feather_px = 10
    for i in range(feather_px):
        v = int(round(255.0 * (i + 1) / feather_px))
        alpha[i, :] = np.minimum(alpha[i, :], v)
        alpha[H - 1 - i, :] = np.minimum(alpha[H - 1 - i, :], v)
        alpha[:, i] = np.minimum(alpha[:, i], v)
        alpha[:, W - 1 - i] = np.minimum(alpha[:, W - 1 - i], v)
    # slight additional blur so the 10px ramp isn't stepped
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.8)

    rgba = np.dstack([cleaned, alpha])
    info = {
        "approach": (
            "Kept the full-bleed painted scene as a clean rectangular panel with a short "
            "feathered edge (not a skull cutout — the clouds and starfield are the piece). "
            "Inpainted the painted Mr. Toasty badge in the clouds/starfield before placing "
            "the standard logo below the panel."
        ),
        "match": {k: match_info[k] for k in match_info if k != "tmpl"},
    }
    return {"rgba": rgba, "badge_mask": badge, "cleaned_rgb": cleaned,
            "alpha": alpha, "info": info, "seed": seed}


# ---------------------------------------------------------------------------
# Summer? I Hate That Word
# ---------------------------------------------------------------------------

def process_summer(rgb: np.ndarray) -> dict:
    H, W, _ = rgb.shape
    r, g, b = rgb[:, :, 0].astype(np.int16), rgb[:, :, 1].astype(np.int16), rgb[:, :, 2].astype(np.int16)
    mx = rgb.max(axis=2).astype(np.int16)
    mn = rgb.min(axis=2).astype(np.int16)
    chroma = mx - mn
    lum = (0.2126 * r + 0.7152 * g + 0.0722 * b)

    # Near-white / watermark-gray paper (low chroma, high luma)
    paper_seed = ((lum > 228) & (chroma < 22)).astype(np.uint8) * 255
    # slightly looser seed for the faint SURE watermark (gray ~210-240, almost no chroma)
    wm_seed = ((lum > 200) & (chroma < 16)).astype(np.uint8) * 255
    seed = np.maximum(paper_seed, wm_seed)
    paper = flood_from_border(seed)

    # Grow into adjacent watermark-gray / off-white, but never into colorful spray or dark ink
    allow = ((lum > 190) & (chroma < 22)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    grown = paper.copy()
    for _ in range(14):
        dil = cv2.dilate(grown, k)
        add = (dil > 0) & (allow > 0) & (grown == 0)
        if int(add.sum()) == 0:
            break
        grown = np.where(add, 255, grown).astype(np.uint8)
    paper = grown

    # Interior whites (the skull, bubble letters) are NOT paper — they are not
    # connected to the border flood — so they must stay fully opaque.
    content = np.where(paper > 0, 0, 255).astype(np.uint8)
    alpha = content.copy()
    # Soften only the spray/paper boundary; keep paper fully transparent so the
    # watermark cannot creep back in.
    alpha = cv2.GaussianBlur(alpha, (0, 0), 1.2)
    alpha[paper > 0] = 0

    rgba = unpremultiply_over(rgb, alpha, (246, 246, 246), floor=0.12)
    rgba[rgba[:, :, 3] == 0] = 0
    info = {
        "approach": (
            "Removed the white paper background and the faint repeating 'SURE' watermark "
            "by flood-filling near-white / low-chroma gray from the borders, keeping the "
            "cyan and yellow spray overflow and all interior whites (skull, lettering). "
            "No painted Mr. Toasty badge in this piece."
        ),
        "has_painted_badge": False,
    }
    return {"rgba": rgba, "paper": paper, "content": content, "alpha": alpha, "info": info}


# ---------------------------------------------------------------------------
# Previews
# ---------------------------------------------------------------------------

def save_cutout_previews(slug: str, rgba: np.ndarray, extras: dict) -> None:
    d = PREV / slug
    d.mkdir(parents=True, exist_ok=True)
    cropped = crop_to_bbox(rgba, pad=12)
    for name, bg in (("black", (0, 0, 0)), ("gray", (128, 128, 128)), ("white", (255, 255, 255))):
        save_jpg(thumb(rgba_on_bg(cropped, bg), 1200), d / f"cutout-{name}.jpg")
    save_jpg(thumb(rgba_on_checker(cropped), 1200), d / f"cutout-checker.jpg")
    # alpha view
    a = cropped[:, :, 3]
    save_jpg(thumb(Image.fromarray(a).convert("RGB"), 1200), d / "alpha.jpg")
    # full (uncropped) alpha-boost to hunt ghosts
    save_jpg(thumb(alpha_boost(rgba, 8.0), 1400), d / "alpha-boost.jpg")
    if "badge_mask" in extras and extras["badge_mask"] is not None:
        src = extras.get("src_rgb")
        if src is not None:
            save_jpg(thumb(overlay_mask(src, extras["badge_mask"]), 1400), d / "badge-mask.jpg")
            # tight badge crop
            ys, xs = np.where(extras["badge_mask"] > 0)
            if len(xs):
                x0, y0, x1, y1 = max(0, xs.min() - 30), max(0, ys.min() - 30), min(src.shape[1], xs.max() + 30), min(src.shape[0], ys.max() + 30)
                before = Image.fromarray(src[y0:y1, x0:x1])
                after_rgb = extras.get("cleaned_rgb", rgba[:, :, :3])
                after = Image.fromarray(after_rgb[y0:y1, x0:x1])
                # side by side
                gap = 8
                w, h = before.size
                sheet = Image.new("RGB", (w * 2 + gap, h), (20, 20, 20))
                sheet.paste(before, (0, 0))
                sheet.paste(after, (w + gap, 0))
                save_jpg(sheet, d / "badge-before-after.jpg", 95)
                # alpha-boost of the AFTER region (for halo/cosmic this is RGB-only;
                # also boost a residual vs blur to catch ghosts)
                zoom = after_rgb[y0:y1, x0:x1].astype(np.float32)
                blur = cv2.GaussianBlur(after_rgb[y0:y1, x0:x1], (0, 0), 6).astype(np.float32)
                resid = np.clip(np.abs(zoom - blur) * 3.0, 0, 255).astype(np.uint8)
                save_jpg(Image.fromarray(resid), d / "badge-after-residual.jpg", 95)
                # contrast-boosted after
                im = Image.fromarray(after_rgb[y0:y1, x0:x1])
                im = ImageEnhance.Contrast(im).enhance(1.8)
                im = ImageEnhance.Sharpness(im).enhance(1.6)
                save_jpg(im, d / "badge-after-boost.jpg", 95)
    if "paper" in extras and extras["paper"] is not None and extras.get("src_rgb") is not None:
        save_jpg(thumb(overlay_mask(extras["src_rgb"], extras["paper"], (255, 0, 255), 0.6), 1200),
                 d / "paper-mask.jpg")
    print(f"  previews {d}", flush=True)


def stage_cutouts() -> dict:
    results = {}
    processors = {
        "care-for-a-smoke-tee": process_care,
        "halo-prayer-skull-tee": process_halo,
        "cosmic-cloud-skull-tee": process_cosmic,
        "summer-i-hate-that-word-tee": process_summer,
    }
    for slug, proc in processors.items():
        print(f"== cutout {slug} ==", flush=True)
        src = np.asarray(Image.open(SRCS[slug]["src"]).convert("RGB"))
        t0 = time.time()
        out = proc(src)
        print(f"  done in {time.time()-t0:.1f}s  rgba={out['rgba'].shape} "
              f"alpha>8={(out['rgba'][:,:,3]>8).mean()*100:.1f}%", flush=True)
        extras = dict(out)
        extras["src_rgb"] = src
        save_cutout_previews(slug, out["rgba"], extras)
        # persist cutout for later stages (original-res RGBA)
        dest = WORK / f"{slug}_cutout.png"
        Image.fromarray(out["rgba"], "RGBA").save(dest, "PNG", optimize=False)
        print(f"  saved {dest} {dest.stat().st_size/1e6:.1f}MB", flush=True)
        results[slug] = {"info": out["info"], "cutout": str(dest), "shape": list(out["rgba"].shape)}
        # free
        del src, out, extras
        gc.collect()
    (WORK / "stage-cutouts.json").write_text(json.dumps(results, indent=2, default=str))
    return results



# ---------------------------------------------------------------------------
# Upscale (4x Real-ESRGAN ONNX on CPU) then compose prints + mockups
# ---------------------------------------------------------------------------

def upscale_rgb_esrgan(rgb: np.ndarray, dest: Path, tile: int = 256, pad: int = 16,
                       scale: int = 4, threads: int = 8) -> np.ndarray:
    import onnxruntime as ort

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        im = Image.open(dest).convert("RGB")
        print(f"    loading existing {dest.name} {im.size}", flush=True)
        return np.asarray(im)
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(ONNX), so, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    a = rgb.astype(np.float32) / 255.0
    H, W, _ = a.shape
    out = np.zeros((H * scale, W * scale, 3), np.float32)
    tiles_y = (H + tile - 1) // tile
    tiles_x = (W + tile - 1) // tile
    ntiles = tiles_y * tiles_x
    print(f"    ESRGAN 4x {W}x{H} -> {W*scale}x{H*scale}  tiles={ntiles} T={tile}", flush=True)
    t0 = time.time()
    k = 0
    for y in range(0, H, tile):
        for x in range(0, W, tile):
            y0, x0 = max(y - pad, 0), max(x - pad, 0)
            y1, x1 = min(y + tile + pad, H), min(x + tile + pad, W)
            tile_in = a[y0:y1, x0:x1].transpose(2, 0, 1)[None]
            r = sess.run(None, {iname: tile_in})[0][0].transpose(1, 2, 0)
            oy, ox = (y - y0) * scale, (x - x0) * scale
            h, w = min(tile, H - y) * scale, min(tile, W - x) * scale
            out[y * scale:y * scale + h, x * scale:x * scale + w] = r[oy:oy + h, ox:ox + w]
            k += 1
            elapsed = time.time() - t0
            eta = elapsed / k * (ntiles - k)
            print(f"      tile {k}/{ntiles}  {elapsed:.0f}s  eta {eta:.0f}s", flush=True)
            del tile_in, r
    arr = np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)
    del out, a, sess
    gc.collect()
    Image.fromarray(arr).save(dest, "PNG", optimize=False)
    print(f"    saved {dest.name} {arr.shape[1]}x{arr.shape[0]}  "
          f"{dest.stat().st_size/1e6:.1f}MB  {time.time()-t0:.1f}s", flush=True)
    return arr


def upscale_cutout(rgba: np.ndarray, slug: str) -> tuple[np.ndarray, int]:
    """Crop to content, 4x ESRGAN the RGB, Lanczos the alpha, then crop again."""
    cropped = crop_to_bbox(rgba, pad=16)
    # Composite on a neutral-dark bg so ESRGAN doesn't ring against magenta-zero
    rgb = cropped[:, :, :3].copy()
    a = cropped[:, :, 3].astype(np.float32) / 255.0
    # fill fully transparent pixels with local edge color (black-ish) so the
    # network doesn't hallucinate from hard (0,0,0) vs art seams too badly.
    bg = np.array([0, 0, 0], dtype=np.float32)
    filled = (rgb.astype(np.float32) * a[:, :, None] + bg * (1.0 - a[:, :, None])).astype(np.uint8)
    dest = UPS / f"{slug}_x4.png"
    up_rgb = upscale_rgb_esrgan(filled, dest)
    up_a = np.array(
        Image.fromarray(cropped[:, :, 3]).resize((up_rgb.shape[1], up_rgb.shape[0]), Image.Resampling.LANCZOS)
    )
    up = np.dstack([up_rgb, up_a])
    # restore transparency; un-fill
    up[up[:, :, 3] == 0] = 0
    up = crop_to_bbox(up, pad=8)
    return up, 4


def dense_art_bottom(alpha: np.ndarray, min_component: int = 250, thr: int = 12) -> int:
    m = (alpha > thr).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_component:
            keep[lab == i] = 1
    ys, _ = np.where(keep > 0)
    return int(ys.max()) if len(ys) else 0


def place_logo_xy(art_bottom: int) -> tuple[int, int, int]:
    """x=2720, 40-80px below art (prefer 60), hem >= 40. Returns x,y,gap."""
    gap = GAP_PREF
    y = art_bottom + gap
    if y > Y_MAX:
        gap = Y_MAX - art_bottom
        if gap < GAP_MIN:
            gap = GAP_MIN
        y = art_bottom + gap
        if y > Y_MAX:
            y = Y_MAX
            gap = y - art_bottom
    if gap > GAP_MAX:
        gap = GAP_MAX
        y = art_bottom + gap
    return LOGO_X, y, gap


def compose_print(art_rgba: np.ndarray, logo: Image.Image) -> tuple[Image.Image, dict]:
    canvas = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    art_box_w = CANVAS_W - 2 * SIDE_MARGIN
    art_box_h = Y_MAX - GAP_PREF - TOP_MARGIN  # 4606
    ah, aw = art_rgba.shape[0], art_rgba.shape[1]
    scale = min(art_box_w / aw, art_box_h / ah)
    nw, nh = int(round(aw * scale)), int(round(ah * scale))
    art_im = Image.fromarray(art_rgba, "RGBA").resize((nw, nh), Image.Resampling.LANCZOS)
    art_im = art_im.filter(ImageFilter.UnsharpMask(radius=1.1, percent=55, threshold=2))
    ax = SIDE_MARGIN + (art_box_w - nw) // 2
    ay = TOP_MARGIN
    canvas.alpha_composite(art_im, (ax, ay))

    arr = np.asarray(canvas)
    art_bot = dense_art_bottom(arr[:, :, 3])
    lx, ly, gap = place_logo_xy(art_bot)
    # If the preferred placement would overlap ink, try a slightly larger gap (down)
    logo_a = np.asarray(logo)[:, :, 3] > 20
    def overlap_at(x, y):
        roi = arr[y:y + LOGO_H, x:x + LOGO_W, 3] > 12
        aa = logo_a[: roi.shape[0], : roi.shape[1]]
        return int((roi & aa).sum())

    ov = overlap_at(lx, ly)
    if ov > 50:
        for g in range(gap + 5, GAP_MAX + 1, 5):
            ytry = art_bot + g
            if ytry + LOGO_H + HEM_MARGIN > CANVAS_H:
                break
            o2 = overlap_at(lx, ytry)
            if o2 < ov:
                ov, ly, gap = o2, ytry, g
            if o2 == 0:
                break

    canvas.alpha_composite(logo, (lx, ly))
    info = {
        "art_box": [ax, ay, ax + nw, ay + nh],
        "art_size": [nw, nh],
        "art_scale_from_upscaled": scale,
        "art_bottom": art_bot,
        "logo_xy": [lx, ly],
        "logo_gap": gap,
        "logo_hem": CANVAS_H - (ly + LOGO_H),
        "logo_right_margin": CANVAS_W - (lx + LOGO_W),
        "overlap_px": ov,
    }
    print(f"    art {aw}x{ah} -> {nw}x{nh} at ({ax},{ay}) scale={scale:.4f}; "
          f"art_bottom={art_bot}; logo ({lx},{ly}) gap={gap} hem={info['logo_hem']} overlap={ov}",
          flush=True)
    return canvas, info


def save_print_png(im: Image.Image, path: Path) -> None:
    assert im.size == (CANVAS_W, CANVAS_H) and im.mode == "RGBA"
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, "PNG", dpi=(DPI, DPI), icc_profile=ICC, optimize=False)
    print(f"    saved print {path} {path.stat().st_size/1e6:.1f}MB", flush=True)


def stage_upscale_and_compose() -> dict:
    logo = v2ref.make_logo()
    assert logo.size == (LOGO_W, LOGO_H), logo.size
    report = {}
    PRINT.mkdir(parents=True, exist_ok=True)
    UPS.mkdir(parents=True, exist_ok=True)
    prints = []
    for slug, meta in SRCS.items():
        print(f"== upscale+compose {slug} ==", flush=True)
        cut = np.asarray(Image.open(WORK / f"{slug}_cutout.png").convert("RGBA"))
        # record original cropped size for the scale factor report
        cropped0 = crop_to_bbox(cut, pad=16)
        src_wh = (cropped0.shape[1], cropped0.shape[0])
        t0 = time.time()
        up, esrgan_x = upscale_cutout(cut, slug)
        print(f"  upscaled in {time.time()-t0:.1f}s  {up.shape[1]}x{up.shape[0]}", flush=True)
        canvas, info = compose_print(up, logo)
        dest = PRINT / f"{slug}_print.png"
        save_print_png(canvas, dest)
        chk = Image.open(dest)
        info.update({
            "src_wh": list(src_wh),
            "esrgan": esrgan_x,
            "upscaled_wh": [up.shape[1], up.shape[0]],
            "final_place_scale": info["art_scale_from_upscaled"],
            "effective_scale_from_source": info["art_size"][0] / src_wh[0],
            "verify": {
                "size": list(chk.size),
                "mode": chk.mode,
                "dpi": chk.info.get("dpi"),
                "icc": "icc_profile" in chk.info,
            },
            "approach": json.loads((WORK / "stage-cutouts.json").read_text())[slug]["info"]["approach"],
            "label": meta["label"],
            "url": meta["url"],
        })
        # preview of the print on black / gray / checker
        d = PREV / slug
        arr = np.asarray(canvas)
        for name, bg in (("black", (0, 0, 0)), ("gray", (128, 128, 128))):
            save_jpg(thumb(rgba_on_bg(arr, bg), 1200), d / f"print-{name}.jpg")
        # logo zoom (alpha-boosted) to confirm placement and no ghost
        lx, ly = info["logo_xy"]
        pad = 40
        x0, y0 = max(0, lx - pad), max(0, ly - 80)
        x1, y1 = min(CANVAS_W, lx + LOGO_W + pad), min(CANVAS_H, ly + LOGO_H + pad)
        zoom = arr[y0:y1, x0:x1]
        save_jpg(rgba_on_bg(zoom, (0, 0, 0)), d / "logo-zoom-black.jpg", 94)
        save_jpg(alpha_boost(zoom, 8.0), d / "logo-zoom-boost.jpg", 94)
        report[slug] = info
        prints.append((slug, canvas, meta["label"]))
        del cut, cropped0, up, canvas, arr, chk
        gc.collect()

    # Mockups
    print("== mockups ==", flush=True)
    tee0 = np.asarray(Image.open("/workspace/ashley/mens-ideas/blank-tee.jpg").convert("RGB"))
    tee_scale = 2.5
    tw, th = int(tee0.shape[1] * tee_scale), int(tee0.shape[0] * tee_scale)
    tee_black = np.asarray(Image.fromarray(tee0).resize((tw, th), Image.Resampling.LANCZOS))
    shirt0 = v2ref.shirt_mask(tee0)
    shirt = cv2.resize(shirt0, (tw, th), interpolation=cv2.INTER_NEAREST)
    box = v2ref.chest_box(tw, th, tee_scale)
    print(f"  tee {tw}x{th} chest box {box}", flush=True)
    mock_paths, labels = [], []
    for slug, print_im, label in prints:
        mb = v2ref.composite_mockup(tee_black, shirt, print_im, box)
        bp = PRINT / f"{slug}_mock.jpg"
        mb.save(bp, "JPEG", quality=92, subsampling=0)
        print(f"  mock {bp.name} {mb.size}", flush=True)
        mock_paths.append(bp)
        labels.append(label)
        report[slug]["mock"] = str(bp)
    MOCK.mkdir(parents=True, exist_ok=True)
    v2ref.picks_preview(mock_paths, labels, MOCK / "picks-2026-11-19.jpg")
    (WORK / "stage-compose.json").write_text(json.dumps(report, indent=2, default=str))
    print("COMPOSE DONE", flush=True)
    return report


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "cutouts"
    PREV.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    UPS.mkdir(parents=True, exist_ok=True)
    PRINT.mkdir(parents=True, exist_ok=True)
    if stage == "cutouts":
        stage_cutouts()
        print("CUTOUTS DONE", flush=True)
    elif stage == "compose":
        stage_upscale_and_compose()
    elif stage == "all":
        stage_cutouts()
        stage_upscale_and_compose()
    else:
        raise SystemExit(f"unknown stage {stage}")
