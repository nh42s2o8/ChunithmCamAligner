"""Exact OBS SceneItemTransform math and live composite preview renderer."""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any

import cv2
import numpy as np

from .detector import SliderDetection


# OBS alignment bitmask constants
OBS_ALIGN_CENTER = 0
OBS_ALIGN_LEFT = 1 << 0    # 1
OBS_ALIGN_RIGHT = 1 << 1   # 2
OBS_ALIGN_TOP = 1 << 2     # 4
OBS_ALIGN_BOTTOM = 1 << 3  # 8
OBS_ALIGN_TOP_LEFT = OBS_ALIGN_TOP | OBS_ALIGN_LEFT  # 5


@dataclass
class TargetAlignment:
    """Target slider alignment geometry on the OBS canvas."""
    game_x: float
    game_y: float
    game_w: float
    game_h: float
    target_left: float
    target_right: float
    target_top: float
    target_width: float
    target_center_x: float

    def to_dict(self) -> dict[str, Any]:
        return {k: round(v, 2) for k, v in asdict(self).items()}


def get_item_canvas_rect(transform: dict[str, Any]) -> tuple[float, float, float, float]:
    """Compute (left, top, width, height) of an OBS scene item on the canvas.

    Supports all OBS alignment modes and bounds types (assuming rotation ≈ 0 for game source).
    Raises ValueError if the source currently has zero rendered size (e.g. closed window).
    """
    pos_x = float(transform.get("positionX", 0.0))
    pos_y = float(transform.get("positionY", 0.0))
    width = float(transform.get("width", 0.0))
    height = float(transform.get("height", 0.0))
    if width <= 0:
        sw = float(transform.get("sourceWidth", 0.0))
        if sw > 0:
            cw = sw - float(transform.get("cropLeft", 0)) - float(transform.get("cropRight", 0))
            width = cw * float(transform.get("scaleX", 1.0))
    if height <= 0:
        sh = float(transform.get("sourceHeight", 0.0))
        if sh > 0:
            ch = sh - float(transform.get("cropTop", 0)) - float(transform.get("cropBottom", 0))
            height = ch * float(transform.get("scaleY", 1.0))

    if width < 50.0 or height < 50.0:
        raise ValueError(
            "所选的「游戏画面源」当前在 OBS 中的尺寸为 0×0（窗口未开启或来源已隐藏）。"
            "请改选常驻的「显示器采集」，或开启游戏/参考视频源后再对齐！"
        )

    align = int(transform.get("alignment", OBS_ALIGN_TOP_LEFT))
    if align & OBS_ALIGN_LEFT:
        left = pos_x
    elif align & OBS_ALIGN_RIGHT:
        left = pos_x - width
    else:
        left = pos_x - width * 0.5

    if align & OBS_ALIGN_TOP:
        top = pos_y
    elif align & OBS_ALIGN_BOTTOM:
        top = pos_y - height
    else:
        top = pos_y - height * 0.5

    return left, top, width, height


def compute_target_alignment(
    game_transform: dict[str, Any],
    align_cfg: dict[str, Any],
) -> TargetAlignment:
    """Calculate the exact canvas coordinates where the 16-key slider should align."""
    gx, gy, gw, gh = get_item_canvas_rect(game_transform)

    norm_left = float(align_cfg.get("norm_left", 0.1743))
    norm_right = float(align_cfg.get("norm_right", 0.8272))
    norm_y_gap = float(align_cfg.get("norm_y_gap", 0.028))
    offset_x = float(align_cfg.get("offset_x_px", 0.0))
    offset_y = float(align_cfg.get("offset_y_px", 0.0))
    width_scale_pct = float(align_cfg.get("width_scale_pct", 100.0))

    base_left = gx + gw * norm_left
    base_right = gx + gw * norm_right
    base_center = 0.5 * (base_left + base_right) + offset_x
    base_width = max(10.0, (base_right - base_left) * (width_scale_pct / 100.0))

    target_left = base_center - 0.5 * base_width
    target_right = base_center + 0.5 * base_width
    target_top = gy + gh + gh * norm_y_gap + offset_y

    return TargetAlignment(
        game_x=gx,
        game_y=gy,
        game_w=gw,
        game_h=gh,
        target_left=target_left,
        target_right=target_right,
        target_top=target_top,
        target_width=base_width,
        target_center_x=base_center,
    )


def compute_obs_camera_transform(
    det: SliderDetection,
    target: TargetAlignment,
    cam_source_w: float,
    cam_source_h: float,
    align_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact OBS SetSceneItemTransform payload to align the detected slider.

    Math verification (OBS Studio obs-scene.c, boundsType=OBS_BOUNDS_NONE, alignment=5 Top-Left):
        For any native source pixel (u, v):
            [X]   [positionX]   [cos(phi)  -sin(phi)] [(u - cropLeft) * scaleX]
            [Y] = [positionY] + [sin(phi)   cos(phi)] [(v - cropTop)  * scaleY]
        where phi = rotation (in radians, clockwise in +Y-down screen coords).
    """
    # Scale detection coordinates into native OBS source pixel space if screenshot resolution differed
    rx = cam_source_w / max(1.0, float(det.image_width))
    ry = cam_source_h / max(1.0, float(det.image_height))

    tl = (det.tl[0] * rx, det.tl[1] * ry)
    tr = (det.tr[0] * rx, det.tr[1] * ry)
    br = (det.br[0] * rx, det.br[1] * ry)
    bl = (det.bl[0] * rx, det.bl[1] * ry)

    flip_180 = bool(align_cfg.get("flip_180", False))
    if flip_180:
        # Camera is mounted upside down: viewer's top-left is raw br, top-right is raw bl!
        v_tl, v_tr, v_br, v_bl = br, bl, tl, tr
    else:
        v_tl, v_tr, v_br, v_bl = tl, tr, br, bl

    # Viewer-oriented top edge vector & bottom edge vector in native source coordinates
    top_dx, top_dy = v_tr[0] - v_tl[0], v_tr[1] - v_tl[1]
    bot_dx, bot_dy = v_br[0] - v_bl[0], v_br[1] - v_bl[1]
    top_len = max(1.0, math.hypot(top_dx, top_dy))
    bot_len = max(1.0, math.hypot(bot_dx, bot_dy))

    anchor_mode = str(align_cfg.get("anchor_mode", "top"))
    if anchor_mode == "center":
        slider_len = 0.5 * (top_len + bot_len)
        ang_top = math.atan2(top_dy, top_dx)
        ang_bot = math.atan2(bot_dy, bot_dx)
        # Careful angle mean around pi/-pi
        theta = math.atan2(math.sin(ang_top) + math.sin(ang_bot), math.cos(ang_top) + math.cos(ang_bot))
        u_anchor = 0.25 * (v_tl[0] + v_tr[0] + v_bl[0] + v_br[0])
        v_anchor = 0.5 * (v_tl[1] + v_tr[1])
    else:
        slider_len = top_len
        theta = math.atan2(top_dy, top_dx)
        u_anchor = 0.5 * (v_tl[0] + v_tr[0])
        v_anchor = 0.5 * (v_tl[1] + v_tr[1])

    # OBS rotation (degrees clockwise) to align vector (v_tr - v_tl) horizontally rightward (+X)
    phi = -theta
    rotation_deg = math.degrees(phi)
    # Normalize to [0, 360) when flipped ~180 or (-180, 180] normally
    while rotation_deg > 180.0:
        rotation_deg -= 360.0
    while rotation_deg <= -180.0:
        rotation_deg += 360.0
    if flip_180 and rotation_deg < 0:
        rotation_deg += 360.0  # e.g. 181.1° instead of -178.9° for cleaner readability in OBS

    # Compute uniform scale (or optional vertical height tweak)
    scale_x = target.target_width / slider_len
    lock_ar = bool(align_cfg.get("lock_aspect_ratio", True))
    height_scale_pct = float(align_cfg.get("height_scale_pct", 100.0))
    scale_y = scale_x if lock_ar else scale_x * (height_scale_pct / 100.0)

    # Auto-crop around the controller cleanly (in native source coordinates)
    auto_crop = bool(align_cfg.get("auto_crop", True))
    if auto_crop:
        xs = [tl[0], tr[0], br[0], bl[0]]
        ys = [tl[1], tr[1], br[1], bl[1]]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        sw = max(1.0, max_x - min_x)
        sh = max(1.0, max_y - min_y)

        p_left = sw * (float(align_cfg.get("crop_pad_left_pct", 14.0)) / 100.0)
        p_right = sw * (float(align_cfg.get("crop_pad_right_pct", 13.0)) / 100.0)
        p_top = sh * (float(align_cfg.get("crop_pad_top_pct", 18.0)) / 100.0)
        p_bot = sh * (float(align_cfg.get("crop_pad_bottom_pct", 55.0)) / 100.0)

        if flip_180:
            # In raw upside-down coordinates: viewer left=raw right, viewer top=raw bottom!
            pad_l, pad_r, pad_t, pad_b = p_right, p_left, p_bot, p_top
        else:
            pad_l, pad_r, pad_t, pad_b = p_left, p_right, p_top, p_bot

        crop_left = int(round(max(0.0, min(cam_source_w - 10, min_x - pad_l))))
        crop_right = int(round(max(0.0, min(cam_source_w - crop_left - 10, cam_source_w - (max_x + pad_r)))))
        crop_top = int(round(max(0.0, min(cam_source_h - 10, min_y - pad_t))))
        crop_bottom = int(round(max(0.0, min(cam_source_h - crop_top - 10, cam_source_h - (max_y + pad_b)))))
    else:
        crop_left = crop_right = crop_top = crop_bottom = 0

    # Solve exact (positionX, positionY) so (u_anchor, v_anchor) maps to (target_center_x, target_top)
    lx = (u_anchor - crop_left) * scale_x
    ly = (v_anchor - crop_top) * scale_y
    c, s = math.cos(phi), math.sin(phi)
    rot_x = c * lx - s * ly
    rot_y = s * lx + c * ly

    pos_x = target.target_center_x - rot_x
    pos_y = target.target_top - rot_y

    return {
        "alignment": OBS_ALIGN_TOP_LEFT,
        "boundsType": "OBS_BOUNDS_NONE",
        "cropLeft": crop_left,
        "cropRight": crop_right,
        "cropTop": crop_top,
        "cropBottom": crop_bottom,
        "positionX": round(pos_x, 2),
        "positionY": round(pos_y, 2),
        "rotation": round(rotation_deg, 3),
        "scaleX": round(scale_x, 5),
        "scaleY": round(scale_y, 5),
    }


def map_source_point_to_canvas(
    u: float, v: float, obs_transform: dict[str, Any]
) -> tuple[float, float]:
    """Forward-project a native camera pixel (u, v) onto OBS canvas coordinates."""
    c_l = float(obs_transform.get("cropLeft", 0))
    c_t = float(obs_transform.get("cropTop", 0))
    sx = float(obs_transform.get("scaleX", 1.0))
    sy = float(obs_transform.get("scaleY", 1.0))
    px = float(obs_transform.get("positionX", 0.0))
    py = float(obs_transform.get("positionY", 0.0))
    phi = math.radians(float(obs_transform.get("rotation", 0.0)))

    lx = (u - c_l) * sx
    ly = (v - c_t) * sy
    c, s = math.cos(phi), math.sin(phi)
    return (px + c * lx - s * ly, py + s * lx + c * ly)


def render_alignment_preview(
    cam_bgr: np.ndarray,
    det: SliderDetection,
    obs_transform: dict[str, Any],
    target: TargetAlignment,
    game_bgr: np.ndarray | None = None,
    canvas_w: int = 1920,
    canvas_h: int = 1080,
) -> np.ndarray:
    """Render a zoomed composite preview showing the aligned camera directly below the game track."""
    # Build full canvas composite (game + transformed camera) then crop to the alignment zone!
    canvas = np.full((canvas_h, canvas_w, 3), (24, 24, 30), dtype=np.uint8)

    # 1. Warp cropped camera into canvas using exact OBS transform
    ch, cw = cam_bgr.shape[:2]
    c_l = int(obs_transform["cropLeft"])
    c_r = int(obs_transform["cropRight"])
    c_t = int(obs_transform["cropTop"])
    c_b = int(obs_transform["cropBottom"])
    x1 = max(c_l + 1, cw - c_r)
    y1 = max(c_t + 1, ch - c_b)
    cropped = cam_bgr[c_t:y1, c_l:x1]

    sx = float(obs_transform["scaleX"])
    sy = float(obs_transform["scaleY"])
    px = float(obs_transform["positionX"])
    py = float(obs_transform["positionY"])
    phi = math.radians(float(obs_transform["rotation"]))
    c, s = math.cos(phi), math.sin(phi)

    # Affine matrix mapping cropped camera pixel (x', y') -> canvas (X, Y)
    M = np.array(
        [
            [c * sx, -s * sy, px],
            [s * sx, c * sy, py],
        ],
        dtype=np.float32,
    )
    warped_cam = cv2.warpAffine(cropped, M, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR)
    mask_cam = cv2.warpAffine(
        np.full(cropped.shape[:2], 255, dtype=np.uint8),
        M,
        (canvas_w, canvas_h),
        flags=cv2.INTER_NEAREST,
    )
    canvas[mask_cam > 0] = warped_cam[mask_cam > 0]

    # 2. Place game capture on top (matches OBS layer order where game sits above camera top edge)
    gx, gy = int(round(target.game_x)), int(round(target.game_y))
    gw, gh = int(round(target.game_w)), int(round(target.game_h))
    if game_bgr is not None and game_bgr.size > 0 and gw > 10 and gh > 10:
        resized_game = cv2.resize(game_bgr, (gw, gh), interpolation=cv2.INTER_AREA)
        x0_c = max(0, gx)
        y0_c = max(0, gy)
        x1_c = min(canvas_w, gx + gw)
        y1_c = min(canvas_h, gy + gh)
        if x1_c > x0_c and y1_c > y0_c:
            canvas[y0_c:y1_c, x0_c:x1_c] = resized_game[
                y0_c - gy : y1_c - gy, x0_c - gx : x1_c - gx
            ]
    else:
        # Draw stylized game frame & judgment line placeholder when no game screenshot available
        cv2.rectangle(canvas, (gx, gy), (gx + gw, gy + gh), (45, 50, 70), -1)
        j_y = int(round(gy + gh * 0.925))
        cv2.line(
            canvas,
            (int(round(target.target_left)), j_y),
            (int(round(target.target_right)), j_y),
            (60, 210, 255),
            4,
        )

    # 3. Draw virtual judgment line reference bar (helpful when calibrating on menu/song-select screen!)
    j_y = int(round(gy + gh * 0.928))
    j_l = int(round(gx + gw * 0.195))
    j_r = int(round(gx + gw * 0.805))
    overlay_line = canvas.copy()
    cv2.line(overlay_line, (j_l, j_y), (j_r, j_y), (40, 210, 255), 3, cv2.LINE_AA)
    cv2.addWeighted(overlay_line, 0.55, canvas, 0.45, 0, canvas)

    # 4. Draw 16 vertical alignment guide lines from game judgment zone down across the physical keys
    guide_top = int(round(max(0, gy + gh * 0.80)))
    guide_bot = int(round(min(canvas_h - 1, target.target_top + det.height_px * sy + 30)))
    for k in range(17):
        t = k / 16.0
        x_line = int(round(target.target_left + t * target.target_width))
        if k in (0, 16):
            color, thick = (0, 255, 160), 2
        elif k == 8:
            color, thick = (0, 215, 255), 2
        else:
            color, thick = (120, 255, 200), 1
        cv2.line(canvas, (x_line, guide_top), (x_line, guide_bot), color, thick, cv2.LINE_AA)

    # Horizontal line at target_top
    cv2.line(
        canvas,
        (int(round(target.target_left - 25)), int(round(target.target_top))),
        (int(round(target.target_right + 25)), int(round(target.target_top))),
        (0, 255, 160),
        1,
        cv2.LINE_AA,
    )

    # Crop around the alignment region (bottom 30% of game + camera slider) for crisp inspection
    crop_x0 = max(0, int(round(target.game_x - 20)))
    crop_x1 = min(canvas_w, int(round(target.game_x + target.game_w + 20)))
    crop_y0 = max(0, int(round(target.game_y + target.game_h * 0.72)))
    crop_y1 = min(canvas_h, int(round(min(canvas_h, target.target_top + det.height_px * sy + 110))))
    if crop_x1 - crop_x0 < 200 or crop_y1 - crop_y0 < 120:
        return canvas
    return canvas[crop_y0:crop_y1, crop_x0:crop_x1]
