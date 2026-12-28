"""Computer-vision detection for Chunithm 16-key luminous touch slider and game judgment line."""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any

import cv2
import numpy as np


@dataclass
class SliderDetection:
    """Detected 16-key luminous touch slider in raw camera pixel coordinates."""
    # 4 corners ordered: top-left, top-right, bottom-right, bottom-left
    tl: tuple[float, float]
    tr: tuple[float, float]
    br: tuple[float, float]
    bl: tuple[float, float]
    angle_deg: float          # Positive = clockwise tilt in image (+Y down)
    width_px: float           # Length along slider axis (top/mid average)
    height_px: float          # Height perpendicular to slider axis
    aspect_ratio: float       # width_px / height_px
    confidence: float         # 0.0 .. 1.0
    image_width: int
    image_height: int
    method: str
    hands_bridged: bool = False
    bezel_trimmed: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tl"] = [round(self.tl[0], 2), round(self.tl[1], 2)]
        d["tr"] = [round(self.tr[0], 2), round(self.tr[1], 2)]
        d["br"] = [round(self.br[0], 2), round(self.br[1], 2)]
        d["bl"] = [round(self.bl[0], 2), round(self.bl[1], 2)]
        d["angle_deg"] = round(self.angle_deg, 3)
        d["width_px"] = round(self.width_px, 2)
        d["height_px"] = round(self.height_px, 2)
        d["aspect_ratio"] = round(self.aspect_ratio, 3)
        d["confidence"] = round(self.confidence, 3)
        return d

    @classmethod
    def from_corners(
        cls,
        tl: tuple[float, float],
        tr: tuple[float, float],
        br: tuple[float, float],
        bl: tuple[float, float],
        image_width: int,
        image_height: int,
        method: str = "manual",
        confidence: float = 1.0,
    ) -> "SliderDetection":
        top_dx, top_dy = tr[0] - tl[0], tr[1] - tl[1]
        bot_dx, bot_dy = br[0] - bl[0], br[1] - bl[1]
        ang_top = math.degrees(math.atan2(top_dy, top_dx))
        ang_bot = math.degrees(math.atan2(bot_dy, bot_dx))
        angle_deg = 0.65 * ang_top + 0.35 * ang_bot
        w_top = math.hypot(top_dx, top_dy)
        w_bot = math.hypot(bot_dx, bot_dy)
        h_left = math.hypot(bl[0] - tl[0], bl[1] - tl[1])
        h_right = math.hypot(br[0] - tr[0], br[1] - tr[1])
        width_px = 0.5 * (w_top + w_bot)
        height_px = max(1.0, 0.5 * (h_left + h_right))
        return cls(
            tl=tl,
            tr=tr,
            br=br,
            bl=bl,
            angle_deg=angle_deg,
            width_px=width_px,
            height_px=height_px,
            aspect_ratio=width_px / height_px,
            confidence=confidence,
            image_width=image_width,
            image_height=image_height,
            method=method,
        )


def fuse_frames_remove_hands(frames: list[np.ndarray]) -> np.ndarray:
    """Fuse multiple camera frames to erase dark gloved hands over the bright slider.

    Because the touch slider is brightly illuminated and hands/gloves are dark,
    taking a high-percentile (or max) across frames in pixel brightness removes
    moving hands cleanly while preserving the crisp slider geometry.
    """
    if not frames:
        raise ValueError("No frames provided")
    if len(frames) == 1:
        return frames[0]
    stack = np.stack(frames, axis=0)  # (N, H, W, 3)
    # Pick pixel from the frame with maximum luminance at each (y, x)
    lum = (
        0.114 * stack[..., 0].astype(np.float32)
        + 0.587 * stack[..., 1].astype(np.float32)
        + 0.299 * stack[..., 2].astype(np.float32)
    )
    if len(frames) >= 4:
        # Use second-brightest pixel to reject single-frame specular noise
        order = np.argsort(lum, axis=0)
        best_idx = order[-2]
    else:
        best_idx = np.argmax(lum, axis=0)
    h, w = frames[0].shape[:2]
    yy, xx = np.indices((h, w))
    return stack[best_idx, yy, xx]


def _rotate_image_and_matrix(
    img: np.ndarray, angle_deg: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate image counter-clockwise by angle_deg (to level a clockwise-tilted slider)."""
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    # OpenCV positive angle = counter-clockwise; if slider tilts clockwise (+angle_deg),
    # rotating by +angle_deg levels it to horizontal.
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    M_inv = cv2.invertAffineTransform(M)
    return rotated, M, M_inv


def _transform_point(M: np.ndarray, x: float, y: float) -> tuple[float, float]:
    nx = float(M[0, 0] * x + M[0, 1] * y + M[0, 2])
    ny = float(M[1, 0] * x + M[1, 1] * y + M[1, 2])
    return (nx, ny)


def _normalize_rect_angle(rect: tuple) -> tuple[float, float, float]:
    """Return (angle_deg_cw, long_side, short_side) from cv2.minAreaRect."""
    (_, _), (rw, rh), ang = rect
    if rw < rh:
        long_s, short_s = rh, rw
        ang = ang + 90.0
    else:
        long_s, short_s = rw, rh
    # Normalize angle to [-90, 90)
    while ang >= 90.0:
        ang -= 180.0
    while ang < -90.0:
        ang += 180.0
    return ang, long_s, short_s


def _build_bright_mask(bgr: np.ndarray, manual_thresh: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Build a binary mask highlighting the luminous touch slider."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    val = hsv[:, :, 2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Slider LEDs are bright in at least one channel (Value), even if pure red/pink/blue
    lum = np.maximum(val, gray)
    blur = cv2.GaussianBlur(lum, (5, 5), 0)

    if manual_thresh and manual_thresh > 0:
        t = int(np.clip(manual_thresh, 40, 250))
        mask = (blur >= t).astype(np.uint8) * 255
        return mask, lum

    # Automatic thresholding: combine Otsu with high-percentile floor so dark frames don't explode
    otsu_t, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    p75 = float(np.percentile(blur, 75))
    # Ensure threshold sits clearly above the dark controller housing
    thresh = max(float(otsu_t), min(155.0, max(95.0, p75 * 0.92)))
    mask = (blur >= thresh).astype(np.uint8) * 255
    return mask, lum


def _estimate_initial_angle(mask: np.ndarray) -> tuple[float, bool]:
    """Estimate coarse rotation angle of the slider from bright contours & edge lines."""
    h, w = mask.shape[:2]
    # Clean small speckles
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)

    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0, False

    min_area = h * w * 0.004
    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        rect = cv2.minAreaRect(cnt)
        ang, long_s, short_s = _normalize_rect_angle(rect)
        if short_s < 12 or long_s < w * 0.08:
            continue
        # Reject extreme nearly-vertical clutter unless nothing else exists
        aspect = long_s / max(1.0, short_s)
        # Prefer wide elongated regions near horizontal (|ang| < 35 deg)
        horiz_bonus = 2.0 if abs(ang) <= 35.0 else 0.4
        aspect_bonus = min(aspect, 7.0) / 3.0
        score = area * horiz_bonus * aspect_bonus
        candidates.append((score, ang, area, cnt, rect))

    if not candidates:
        # Fallback to largest contour
        cnt = max(contours, key=cv2.contourArea)
        ang, _, _ = _normalize_rect_angle(cv2.minAreaRect(cnt))
        return ang, False

    candidates.sort(key=lambda x: x[0], reverse=True)
    # Weighted angle of top candidate(s) with similar angle (handles hand splitting slider into 2 parts)
    best_ang = candidates[0][1]
    angles = [best_ang]
    weights = [candidates[0][0]]
    hands_bridged = False
    for sc, ang, area, _, _ in candidates[1:5]:
        if abs(ang - best_ang) < 8.0 and area > candidates[0][2] * 0.12:
            angles.append(ang)
            weights.append(sc)
            hands_bridged = True

    coarse_ang = float(np.average(angles, weights=weights))
    return coarse_ang, hands_bridged


def _find_horizontal_slider_band(
    rot_mask: np.ndarray, rot_bgr: np.ndarray
) -> tuple[int, int, int, int, bool]:
    """In the coarsely leveled image, find the slider's y_top, y_bot, x_left, x_right.

    First searches the unbridged mask for an intact 16-key luminous bar (avoids bridging
    onto nearby stickers or air sensors when hands are off the slider!). Only applies
    horizontal hand-bridging if no intact bar is found.
    """
    h, w = rot_mask.shape[:2]
    gray = cv2.cvtColor(rot_bgr, cv2.COLOR_BGR2GRAY)

    def _score_contours(bin_img: np.ndarray, require_intact: bool) -> tuple[tuple[int, int, int, int] | None, float]:
        contours, _ = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_sc = -1.0
        best_b = None
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < w * 0.22 or bh < max(16, h * 0.04):
                continue
            aspect = bw / max(1.0, bh)
            if require_intact:
                if not (4.0 <= aspect <= 7.0):
                    continue
            else:
                if aspect < 1.8 or aspect > 11.0:
                    continue
            roi_raw = rot_mask[y : y + bh, x : x + bw]
            fill_ratio = float(np.count_nonzero(roi_raw)) / max(1.0, bw * bh)
            if require_intact and fill_ratio < 0.72:
                continue
            if not require_intact and fill_ratio < 0.22:
                continue

            # Ideal Chunithm 16-key slider aspect ratio is ~5.4 .. 6.0
            aspect_fit = math.exp(-((aspect - 5.65) ** 2) / (2.0 * 1.4 ** 2))
            pad_y = max(6, int(bh * 0.18))
            above_y0 = max(0, y - pad_y)
            below_y1 = min(h, y + bh + pad_y)
            above_lum = float(np.mean(gray[above_y0:y, x : x + bw])) if y > above_y0 else 128.0
            below_lum = float(np.mean(gray[y + bh : below_y1, x : x + bw])) if below_y1 > y + bh else 128.0
            dark_surround = 1.0 + max(0.0, (120.0 - 0.5 * (above_lum + below_lum)) / 120.0)

            sc = (bw * bh) * fill_ratio * (0.25 + 0.75 * aspect_fit) * dark_surround
            if sc > best_sc:
                best_sc = sc
                best_b = (x, y, bw, bh)
        return best_b, best_sc

    # Pass 1: Try intact unbridged slider first (removes small speckles only)
    k_clean = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    clean_mask = cv2.morphologyEx(rot_mask, cv2.MORPH_OPEN, k_clean)
    intact_box, _ = _score_contours(clean_mask, require_intact=True)

    hands_detected = False
    if intact_box is not None:
        best_box = intact_box
    else:
        # Pass 2: Hands may be splitting the slider — bridge horizontally across dark hands
        bridge_w = max(25, int(w * 0.20))
        k_horiz = cv2.getStructuringElement(cv2.MORPH_RECT, (bridge_w, 5))
        bridged = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, k_horiz)
        k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        bridged = cv2.morphologyEx(bridged, cv2.MORPH_OPEN, k_open)
        best_box, _ = _score_contours(bridged, require_intact=False)
        if best_box is None:
            contours, _ = cv2.findContours(bridged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                raise ValueError("未能在画面中检测到发光的手台触摸区域，请确认手台已亮灯且在摄像头视野内。")
            cnt = max(contours, key=cv2.contourArea)
            best_box = cv2.boundingRect(cnt)

    x, y, bw, bh = best_box
    raw_roi = rot_mask[y : y + bh, x : x + bw]
    col_bright = np.mean(raw_roi > 0, axis=0)
    hands_detected = bool(np.any(col_bright[int(bw * 0.1) : int(bw * 0.9)] < 0.15))

    # Refine y_top and y_bot using the longest contiguous bright row run
    row_frac = np.mean(raw_roi > 0, axis=1)
    peak_frac = float(np.max(row_frac)) if len(row_frac) else 0.5
    active = row_frac >= max(0.18, peak_frac * 0.35)
    best_run = (0, len(active) - 1)
    rs = None
    best_len = 0
    for i_r, fl in enumerate(active):
        if fl and rs is None:
            rs = i_r
        elif not fl and rs is not None:
            if i_r - rs > best_len:
                best_len = i_r - rs
                best_run = (rs, i_r - 1)
            rs = None
    if rs is not None and len(active) - rs > best_len:
        best_run = (rs, len(active) - 1)

    if best_run[1] - best_run[0] >= 8:
        y_top = y + best_run[0]
        y_bot = y + best_run[1]
    else:
        y_top, y_bot = y, y + bh

    return x, y_top, x + bw, y_bot, hands_detected


def _refine_angle_from_edges(
    rot_mask: np.ndarray, x0: int, y0: int, x1: int, y1: int
) -> tuple[float, float, float]:
    """Refine tilt angle using robust Huber line fit on the crisp top & bottom bright edges.

    Returns (delta_angle_deg, refined_y_top_center, refined_y_bot_center).
    """
    h, w = rot_mask.shape[:2]
    band_h = max(10, y1 - y0)
    pad = max(12, int(band_h * 0.35))
    sy0 = max(0, y0 - pad)
    sy1 = min(h, y1 + pad)

    # Avoid extreme left/right 8% where chevron bezels taper
    margin_x = max(8, int((x1 - x0) * 0.08))
    xs_range = range(max(0, x0 + margin_x), min(w, x1 - margin_x), 2)

    top_pts = []
    bot_pts = []
    for x in xs_range:
        col = rot_mask[sy0:sy1, x]
        nz = np.where(col > 0)[0]
        if len(nz) < band_h * 0.35:
            continue
        ty = sy0 + int(nz[0])
        by = sy0 + int(nz[-1])
        # Keep points near expected top/bottom (rejects hands pushing top down or bottom up)
        if abs(ty - y0) <= band_h * 0.22:
            top_pts.append((float(x), float(ty)))
        if abs(by - y1) <= band_h * 0.22:
            bot_pts.append((float(x), float(by)))

    cx = 0.5 * (x0 + x1)
    top_ang = None
    bot_ang = None
    y_top_c = float(y0)
    y_bot_c = float(y1)

    if len(top_pts) >= 20:
        pts_arr = np.array(top_pts, dtype=np.float32)
        vx, vy, px, py = cv2.fitLine(pts_arr, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
        if abs(vx) > 1e-5:
            slope = float(vy / vx)
            top_ang = math.degrees(math.atan(slope))
            y_top_c = float(py + slope * (cx - px))

    if len(bot_pts) >= 20:
        pts_arr = np.array(bot_pts, dtype=np.float32)
        vx, vy, px, py = cv2.fitLine(pts_arr, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
        if abs(vx) > 1e-5:
            slope = float(vy / vx)
            bot_ang = math.degrees(math.atan(slope))
            y_bot_c = float(py + slope * (cx - px))

    if top_ang is not None and bot_ang is not None:
        # Top edge is usually much less occluded by hands than bottom edge
        delta = 0.7 * top_ang + 0.3 * bot_ang
    elif top_ang is not None:
        delta = top_ang
    elif bot_ang is not None:
        delta = bot_ang
    else:
        delta = 0.0

    # Clamp tiny refinement to sane range
    delta = float(np.clip(delta, -15.0, 15.0))
    return delta, y_top_c, y_bot_c


def _refine_lr_edges_exclude_bezel(
    rot_bgr: np.ndarray,
    rot_mask: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    exclude_bezel: bool = True,
) -> tuple[float, float, float, float, bool]:
    """Refine exact left/right edges of the 16-key luminous touch zone.

    Separates the rectangular 16-key LED panel from reflective angled chevron side
    bezels (common on TASOLLER / Chunithm arcade-style controllers) by checking:
      1. Full vertical fill in the upper-to-mid strip (angled chevron tapers vertically)
      2. Color/chroma match against the core illuminated keys (bezel is neutral grey)
      3. Sharp vertical edge gradient at the bezel/key seam
      4. Physical 16-key aspect ratio prior (~5.3 .. 6.2)
    """
    h, w = rot_bgr.shape[:2]
    band_h = max(12, y1 - y0)

    # First refine exact y_top and y_bot on the leveled image using inner 70% columns
    ix0 = max(0, x0 + int((x1 - x0) * 0.15))
    ix1 = min(w, x1 - int((x1 - x0) * 0.15))
    pad_y = max(8, int(band_h * 0.25))
    sy0 = max(0, y0 - pad_y)
    sy1 = min(h, y1 + pad_y)

    # Use top 75th percentile row luminance across columns (resistant to black hands!)
    strip_v = cv2.cvtColor(rot_bgr[sy0:sy1, ix0:ix1], cv2.COLOR_BGR2HSV)[:, :, 2]
    row_p75 = np.percentile(strip_v, 75, axis=1)
    max_v = float(np.max(row_p75)) if len(row_p75) else 200.0
    min_v = float(np.min(row_p75)) if len(row_p75) else 20.0
    mid_v = min_v + 0.50 * (max_v - min_v)
    is_bright_row = row_p75 >= mid_v

    # Pick the longest contiguous vertical run of bright rows (ignores thin top-bezel LED reflections!)
    best_run = (0, 0)
    run_start = None
    for idx_r, flag in enumerate(is_bright_row):
        if flag and run_start is None:
            run_start = idx_r
        elif not flag and run_start is not None:
            if idx_r - run_start > best_run[1] - best_run[0]:
                best_run = (run_start, idx_r - 1)
            run_start = None
    if run_start is not None and len(is_bright_row) - run_start > best_run[1] - best_run[0]:
        best_run = (run_start, len(is_bright_row) - 1)

    if best_run[1] - best_run[0] >= 10:
        ry0 = float(sy0 + best_run[0])
        ry1 = float(sy0 + best_run[1])
    else:
        ry0, ry1 = float(y0), float(y1)

    refined_h = max(12.0, ry1 - ry0)

    # Detect thin parallel LED bezel reflection strip right outside the main luminous keys
    # (on TASOLLER controllers, this thin bright strip marks the true upper housing edge of the touch zone).
    ext_pad = int(round(refined_h * 0.30))
    ey0 = max(0, int(round(ry0)) - ext_pad)
    ey1 = min(h, int(round(ry1)) + ext_pad)
    ext_v = cv2.cvtColor(rot_bgr[ey0:ey1, ix0:ix1], cv2.COLOR_BGR2HSV)[:, :, 2]
    ext_row = np.percentile(ext_v, 75, axis=1)
    strip_thresh = min_v + 0.30 * (max_v - min_v)

    ry0_ext, ry1_ext = ry0, ry1
    # Check above ry0 (upright camera)
    rel_top_end = int(round(ry0)) - ey0
    if rel_top_end > 6:
        above_hits = np.where(ext_row[: max(0, rel_top_end - 3)] >= strip_thresh)[0]
        if len(above_hits) >= 2:
            cand_top = float(ey0 + above_hits[0])
            if 4.0 <= (ry0 - cand_top) <= refined_h * 0.28:
                ry0_ext = cand_top
    # Check below ry1 (180-deg inverted camera)
    rel_bot_start = int(round(ry1)) - ey0
    if rel_bot_start + 6 < len(ext_row):
        below_hits = np.where(ext_row[rel_bot_start + 3 :] >= strip_thresh)[0]
        if len(below_hits) >= 2:
            cand_bot = float(ey0 + rel_bot_start + 3 + below_hits[-1])
            if 4.0 <= (cand_bot - ry1) <= refined_h * 0.28:
                ry1_ext = cand_bot

    # Inspect horizontal profile across the slider band (pad x slightly outward)
    pad_x = max(10, int((x1 - x0) * 0.05))
    sx0 = max(0, x0 - pad_x)
    sx1 = min(w, x1 + pad_x)

    # Sample top-half interior (12%..55% of height) and lower-mid (55%..85% of height)
    # Using upper strip avoids fingers at the bottom while checking full-height presence!
    ty0 = int(round(ry0 + refined_h * 0.10))
    ty1 = int(round(ry0 + refined_h * 0.88))
    ty0 = max(0, min(h - 2, ty0))
    ty1 = max(ty0 + 2, min(h, ty1))

    top_strip_y0 = int(round(ry0 + refined_h * 0.08))
    top_strip_y1 = int(round(ry0 + refined_h * 0.48))
    top_strip_y0 = max(0, min(h - 2, top_strip_y0))
    top_strip_y1 = max(top_strip_y0 + 2, min(h, top_strip_y1))

    band_bgr = rot_bgr[ty0:ty1, sx0:sx1]
    band_lab = cv2.cvtColor(band_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    band_hsv = cv2.cvtColor(band_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    band_mask = rot_mask[ty0:ty1, sx0:sx1] > 0

    top_bgr = rot_bgr[top_strip_y0:top_strip_y1, sx0:sx1]
    top_lab = cv2.cvtColor(top_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    top_hsv = cv2.cvtColor(top_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)

    # Core LED color statistics from bright pixels in center 50%
    cw = sx1 - sx0
    core_slice = slice(int(cw * 0.25), int(cw * 0.75))
    core_v = band_hsv[:, core_slice, 2]
    core_bright = core_v >= np.percentile(core_v, 65)
    if np.count_nonzero(core_bright) > 50:
        core_lab_med = np.median(band_lab[:, core_slice][core_bright], axis=0)
        core_sat_med = float(np.median(band_hsv[:, core_slice, 1][core_bright]))
        core_val_med = float(np.median(band_hsv[:, core_slice, 2][core_bright]))
    else:
        core_lab_med = np.array([210.0, 128.0, 145.0], dtype=np.float32)
        core_sat_med = 60.0
        core_val_med = 210.0

    # Per-column bright fraction in upper strip (less occluded by hands, also tapers at chevron!)
    top_v_col = np.percentile(top_hsv[:, :, 2], 70, axis=0)
    full_v_col = np.percentile(band_hsv[:, :, 2], 75, axis=0)
    # Full vertical coverage check: near top 12%..22% AND bottom 78%..88%
    near_top_v = np.percentile(band_hsv[: max(2, band_hsv.shape[0] // 5), :, 2], 65, axis=0)
    near_bot_v = np.percentile(band_hsv[-max(2, band_hsv.shape[0] // 5) :, :, 2], 65, axis=0)

    # Raw bright span (columns where brightness is at least 55% of core)
    v_cut = max(90.0, core_val_med * 0.58)
    valid_cols = np.where((full_v_col >= v_cut) & (top_v_col >= v_cut * 0.85))[0]
    if len(valid_cols) < 20:
        return float(x0), float(x1), ry0, ry1, False

    raw_left = int(valid_cols[0])
    raw_right = int(valid_cols[-1])
    bezel_trimmed = False

    if exclude_bezel:
        # Compute per-column LED similarity score (chroma + saturation + top/bot fullness)
        # On reflective chevron bezels (like clip3), saturation is low (~5-20) while
        # illuminated yellow/pink/cyan keys have higher saturation (or distinct chroma ab)
        # AND there is a distinct vertical step/notch at the bezel-to-key boundary!
        col_lab_top = np.median(top_lab, axis=0)  # (cw, 3)
        col_sat_top = np.percentile(top_hsv[:, :, 1], 70, axis=0)
        col_val_top = np.percentile(top_hsv[:, :, 2], 70, axis=0)

        # Chroma distance (a, b channels in Lab) from core illuminated keys
        ab_dist = np.hypot(
            col_lab_top[:, 1] - core_lab_med[1],
            col_lab_top[:, 2] - core_lab_med[2],
        )

        # Check if core LEDs actually have noticeable color/chroma (e.g. yellow, pink, cyan)
        # Note: if LEDs are pure white (core_sat_med < 25), chroma can't separate grey bezel,
        # so rely on top/bottom vertical taper + edge gradient instead!
        has_chroma = core_sat_med >= 28.0

        def _is_key_col(idx: int) -> bool:
            if col_val_top[idx] < v_cut * 0.85:
                return False
            # Angled chevron bezel tapers sharply at top/bottom corners
            if near_top_v[idx] < v_cut * 0.72:
                return False
            if has_chroma:
                # Never trim strongly colored LED keys (e.g. rainbow idle lighting!)
                if col_sat_top[idx] >= 48.0:
                    return True
                # Reflective grey/silver chevron bezel has low saturation & neutral chroma
                if col_sat_top[idx] < min(34.0, max(16.0, core_sat_med * 0.42)) and ab_dist[idx] > 7.5:
                    return False
            return True

        # Scan inward from raw_left and raw_right (up to 12% of width max so we never eat real keys!)
        max_trim = int((raw_right - raw_left) * 0.12)
        new_left = raw_left
        while new_left < raw_left + max_trim and not _is_key_col(new_left):
            new_left += 1
        # Require a solid run of key columns (avoid noise)
        while new_left < raw_left + max_trim:
            window = [_is_key_col(k) for k in range(new_left, min(raw_right, new_left + 8))]
            if sum(window) >= 6:
                break
            new_left += 1

        new_right = raw_right
        while new_right > raw_right - max_trim and not _is_key_col(new_right):
            new_right -= 1
        while new_right > raw_right - max_trim:
            window = [_is_key_col(k) for k in range(max(raw_left, new_right - 7), new_right + 1)]
            if sum(window) >= 6:
                break
            new_right -= 1

        if new_left > raw_left + 3 or new_right < raw_right - 3:
            # Verify trimmed aspect ratio is still physically valid (4.2 .. 7.2)
            trimmed_ar = (new_right - new_left) / refined_h
            if 4.2 <= trimmed_ar <= 7.2:
                raw_left, raw_right = new_left, new_right
                bezel_trimmed = True

    return float(sx0 + raw_left), float(sx0 + raw_right), ry0_ext, ry1_ext, bezel_trimmed


def detect_slider(
    bgr: np.ndarray,
    *,
    brightness_threshold: int = 0,
    exclude_chevron_bezel: bool = True,
    allow_flip_180: bool = False,
) -> SliderDetection:
    """Detect the 16-key Chunithm touch slider in a raw camera BGR frame."""
    if bgr is None or bgr.size == 0:
        raise ValueError("空图像，无法检测手台区域。")
    h, w = bgr.shape[:2]

    # Step 1: Bright mask & coarse angle
    mask, _ = _build_bright_mask(bgr, manual_thresh=brightness_threshold)
    coarse_angle, hands_bridged_1 = _estimate_initial_angle(mask)

    # Step 2: Rotate coarsely to horizontal & locate the slider band (bridging hands)
    rot_bgr_1, M1, _ = _rotate_image_and_matrix(bgr, coarse_angle)
    rot_mask_1, _, _ = _rotate_image_and_matrix(mask, coarse_angle)
    rot_mask_1 = (rot_mask_1 > 127).astype(np.uint8) * 255

    x0, y0, x1, y1, hands_bridged_2 = _find_horizontal_slider_band(rot_mask_1, rot_bgr_1)

    # Step 3: Fine angle refinement from top & bottom edge Huber line fitting
    delta_ang, _, _ = _refine_angle_from_edges(rot_mask_1, x0, y0, x1, y1)
    total_angle = coarse_angle + delta_ang

    if not allow_flip_180:
        while total_angle > 90.0:
            total_angle -= 180.0
        while total_angle < -90.0:
            total_angle += 180.0

    # Step 4: Re-rotate original image cleanly by total_angle & refine exact 16-key box
    rot_bgr, M_final, M_inv = _rotate_image_and_matrix(bgr, total_angle)
    rot_mask, _, _ = _rotate_image_and_matrix(mask, total_angle)
    rot_mask = (rot_mask > 127).astype(np.uint8) * 255

    # Map coarse box center into final rotated frame (or re-find band cleanly)
    fx0, fy0, fx1, fy1, hands_bridged_3 = _find_horizontal_slider_band(rot_mask, rot_bgr)
    rx0, rx1, ry0, ry1, bezel_trimmed = _refine_lr_edges_exclude_bezel(
        rot_bgr,
        rot_mask,
        fx0,
        fy0,
        fx1,
        fy1,
        exclude_bezel=exclude_chevron_bezel,
    )

    # Step 5: Map 4 refined corners back to raw camera pixel coordinates
    tl = _transform_point(M_inv, rx0, ry0)
    tr = _transform_point(M_inv, rx1, ry0)
    br = _transform_point(M_inv, rx1, ry1)
    bl = _transform_point(M_inv, rx0, ry1)

    width_px = rx1 - rx0
    height_px = max(1.0, ry1 - ry0)
    aspect_ratio = width_px / height_px

    # Confidence estimation based on physical aspect ratio (~4.5..5.9 including optional bezel strip), fill, and size
    ar_score = math.exp(-((aspect_ratio - 5.1) ** 2) / (2.0 * 1.6 ** 2))
    size_score = min(1.0, width_px / (w * 0.35))
    roi_final = rot_mask[int(ry0) : int(ry1), int(rx0) : int(rx1)]
    fill_score = min(1.0, float(np.mean(roi_final > 0)) / 0.50) if roi_final.size else 0.0
    confidence = float(np.clip(0.45 * ar_score + 0.25 * size_score + 0.30 * fill_score, 0.05, 0.99))

    notes_parts = []
    if hands_bridged_1 or hands_bridged_2 or hands_bridged_3:
        notes_parts.append("已自动桥接手部遮挡")
    if bezel_trimmed:
        notes_parts.append("已自动剔除两侧金属反光边框")
    if aspect_ratio < 4.0 or aspect_ratio > 7.5:
        notes_parts.append(f"宽高比({aspect_ratio:.2f})略偏离标准16键比例(约5.7)，建议微调或手动拖拽四角")

    return SliderDetection(
        tl=tl,
        tr=tr,
        br=br,
        bl=bl,
        angle_deg=total_angle,
        width_px=width_px,
        height_px=height_px,
        aspect_ratio=aspect_ratio,
        confidence=confidence,
        image_width=w,
        image_height=h,
        method="auto_cv",
        hands_bridged=(hands_bridged_1 or hands_bridged_2 or hands_bridged_3),
        bezel_trimmed=bezel_trimmed,
        notes="；".join(notes_parts),
    )


def detect_game_judgment_line(game_bgr: np.ndarray) -> dict[str, Any] | None:
    """Optionally detect the golden judgment line directly from a gameplay frame.

    Returns normalized coordinates {norm_left, norm_right, norm_y, track_bottom_left, track_bottom_right}
    if a gameplay judgment line is clearly visible, otherwise None.
    """
    if game_bgr is None or game_bgr.size == 0:
        return None
    h, w = game_bgr.shape[:2]
    # Chunithm judgment line sits around y = 90%..95% of game height
    y_start = int(h * 0.87)
    y_end = int(h * 0.97)
    roi = game_bgr[y_start:y_end, :]
    b, g, r = cv2.split(roi)
    # Golden glowing judgment line: high R, high G, noticeably warmer than blue sky
    gold = (r.astype(np.int16) > 195) & (g.astype(np.int16) > 145) & (r.astype(np.int16) - b.astype(np.int16) > 40)
    # Restrict horizontal scan to central 70% to avoid avatar on left
    cx0, cx1 = int(w * 0.16), int(w * 0.84)
    row_counts = np.sum(gold[:, cx0:cx1], axis=1)
    best_rel_y = int(np.argmax(row_counts))
    if row_counts[best_rel_y] < w * 0.42:
        return None

    j_y = y_start + best_rel_y
    # Find left & right span of the continuous bright horizontal line around j_y
    strip = gold[max(0, best_rel_y - 2) : min(roi.shape[0], best_rel_y + 3), :]
    col_hit = np.any(strip, axis=0)
    hits = np.where(col_hit[cx0:cx1])[0] + cx0
    if len(hits) < w * 0.45:
        return None

    j_left = float(hits[0]) / w
    j_right = float(hits[-1]) / w
    # Sanity check: judgment line in Chunithm is ~0.55..0.66 of game width and centered
    width_norm = j_right - j_left
    center_norm = 0.5 * (j_left + j_right)
    if not (0.52 <= width_norm <= 0.68 and 0.45 <= center_norm <= 0.55):
        return None

    # Perspective widening from judgment line (~0.925) down to bottom edge (1.000):
    # Measured factor from Chunithm 3D track geometry: widens by ~0.021 on each side.
    expand = 0.021
    return {
        "norm_left": round(j_left, 4),
        "norm_right": round(j_right, 4),
        "norm_y": round(j_y / h, 4),
        "track_bottom_left": round(max(0.0, j_left - expand), 4),
        "track_bottom_right": round(min(1.0, j_right + expand), 4),
    }


def render_detection_overlay(bgr: np.ndarray, det: SliderDetection) -> np.ndarray:
    """Draw detected 4 corners, 16-key grid dividers, and angle annotation onto a copy of bgr."""
    vis = bgr.copy()
    pts = np.array([det.tl, det.tr, det.br, det.bl], dtype=np.float32)

    # Translucent highlight polygon
    overlay = vis.copy()
    cv2.fillPoly(overlay, [pts.astype(np.int32)], (0, 230, 140))
    cv2.addWeighted(overlay, 0.14, vis, 0.86, 0, vis)

    # Outer bounding polygon
    cv2.polylines(vis, [pts.astype(np.int32)], True, (0, 255, 160), 2, cv2.LINE_AA)

    # Draw 16 key lane dividers (15 internal lines)
    for k in range(1, 16):
        t = k / 16.0
        px_top = (
            int(round(det.tl[0] + t * (det.tr[0] - det.tl[0]))),
            int(round(det.tl[1] + t * (det.tr[1] - det.tl[1]))),
        )
        px_bot = (
            int(round(det.bl[0] + t * (det.br[0] - det.bl[0]))),
            int(round(det.bl[1] + t * (det.br[1] - det.bl[1]))),
        )
        color = (0, 220, 255) if k == 8 else (0, 255, 160)
        thickness = 2 if k == 8 else 1
        cv2.line(vis, px_top, px_bot, color, thickness, cv2.LINE_AA)

    # Corner markers
    labels = [("TL", det.tl), ("TR", det.tr), ("BR", det.br), ("BL", det.bl)]
    for lbl, (x, y) in labels:
        cv2.circle(vis, (int(round(x)), int(round(y))), 6, (0, 140, 255), -1, cv2.LINE_AA)
        cv2.circle(vis, (int(round(x)), int(round(y))), 6, (255, 255, 255), 2, cv2.LINE_AA)

    return vis
