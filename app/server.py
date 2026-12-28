"""Local HTTP API & Web UI server for Chunithm Handcam Auto-Aligner (OBS Browser Dock ready)."""
from __future__ import annotations

import base64
import json
import mimetypes
import sys
import threading
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import cv2
import numpy as np

from .aligner import (
    compute_obs_camera_transform,
    compute_target_alignment,
    render_alignment_preview,
)
from .config import ALIGNMENT_PRESETS, load_config, save_config
from .detector import (
    SliderDetection,
    detect_game_judgment_line,
    detect_slider,
    fuse_frames_remove_hands,
    render_detection_overlay,
)
from .obs_client import OBSClient, OBSWebSocketError

if getattr(sys, "frozen", False):
    STATIC_DIR = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent)) / "app" / "static"
else:
    STATIC_DIR = Path(__file__).resolve().parent / "static"


def _encode_jpg_data_url(bgr: np.ndarray, quality: int = 88) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG 编码失败")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def guess_source_names(items: list[dict[str, Any]]) -> tuple[str, str]:
    """Heuristically guess the Chunithm game source and handcam camera source.

    Skips disabled or 0x0 sources so closed window captures are never chosen over active monitor/game captures.
    """
    cam_guess = ""
    game_candidates: list[tuple[int, str]] = []

    for it in items:
        if it.get("isGroup"):
            continue
        name = (it.get("sourceName") or "").lower()
        kind = (it.get("inputKind") or "").lower()
        tf = it.get("transform") or {}
        w = float(tf.get("width") or 0)
        h = float(tf.get("height") or 0)
        enabled = bool(it.get("enabled", True))

        if not cam_guess and (
            "dshow" in kind
            or "video" in kind
            or "camera" in name
            or "cam" in name
            or "手台" in name
            or "手元" in name
            or "摄像" in name
            or "相机" in name
        ):
            cam_guess = it["sourceName"]

        # Score game source candidates: strongly prefer enabled & non-zero rendered size!
        is_game_kind = any(k in kind for k in ("game_capture", "monitor_capture", "window_capture"))
        is_game_name = any(k in name for k in ("chuni", "中二", "游戏", "game", "显示器"))
        if is_game_kind or is_game_name:
            score = 0
            if enabled:
                score += 100
            if w >= 200 and h >= 200:
                score += 100
            if "game_capture" in kind:
                score += 30
            elif "monitor_capture" in kind:
                score += 20
            elif "window_capture" in kind:
                score += 10
            if any(k in name for k in ("chuni", "中二", "游戏", "game")):
                score += 15
            game_candidates.append((score, it["sourceName"]))

    game_candidates.sort(key=lambda x: x[0], reverse=True)
    game_guess = game_candidates[0][1] if game_candidates else ""
    return game_guess, cam_guess


def sanitize_obs_transform_for_set(tf: dict[str, Any]) -> dict[str, Any]:
    """Keep only valid writable fields for OBS WebSocket SetSceneItemTransform."""
    allowed = (
        "alignment",
        "boundsAlignment",
        "boundsType",
        "cropBottom",
        "cropLeft",
        "cropRight",
        "cropTop",
        "positionX",
        "positionY",
        "rotation",
        "scaleX",
        "scaleY",
    )
    out = {k: tf[k] for k in allowed if k in tf}
    if out.get("boundsType") and out["boundsType"] != "OBS_BOUNDS_NONE":
        if float(tf.get("boundsWidth", 0)) >= 1.0:
            out["boundsWidth"] = float(tf["boundsWidth"])
        if float(tf.get("boundsHeight", 0)) >= 1.0:
            out["boundsHeight"] = float(tf["boundsHeight"])
    return out


class AppState:
    """Thread-safe shared state for cached frames and undo history."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.config: dict[str, Any] = load_config()
        self.last_cam_bgr: np.ndarray | None = None
        self.last_game_bgr: np.ndarray | None = None
        self.last_detection: SliderDetection | None = None
        self.last_cam_item: dict[str, Any] | None = None
        self.last_game_item: dict[str, Any] | None = None
        self.last_canvas_size: tuple[int, int] = (1920, 1080)
        self.last_computed_transform: dict[str, Any] | None = None
        self.undo_stack: list[dict[str, Any]] = []

    def make_obs_client(self, obs_override: dict[str, Any] | None = None) -> OBSClient:
        obs_cfg = dict(self.config.get("obs", {}))
        if obs_override:
            obs_cfg.update(obs_override)
        return OBSClient(
            host=str(obs_cfg.get("host", "127.0.0.1")),
            port=int(obs_cfg.get("port", 4455)),
            password=str(obs_cfg.get("password", "")),
        )

    def _find_scene_item(
        self, client: OBSClient, scene_name: str, source_name: str
    ) -> dict[str, Any]:
        items = client.get_scene_items(scene_name)
        for it in items:
            if it["sourceName"] == source_name and not it.get("isGroup"):
                return it
        raise OBSWebSocketError(f"在场景「{scene_name}」中找不到来源「{source_name}」。")

    def detect_from_obs(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        with self.lock:
            if payload:
                self._merge_partial_config(payload)
            cfg = self.config
            obs_cfg = cfg["obs"]
            det_cfg = cfg["detection"]
            align_cfg = dict(cfg["alignment"])

        scene_name = obs_cfg.get("scene_name", "").strip()
        game_src = obs_cfg.get("game_source", "").strip()
        cam_src = obs_cfg.get("camera_source", "").strip()
        if not scene_name or not game_src or not cam_src:
            raise OBSWebSocketError("请先连接 OBS 并选择「当前场景」、「游戏画面源」和「手台摄像头源」。")

        client = self.make_obs_client()
        status = client.get_status_and_scenes()
        canvas_w = int(status.get("baseWidth", 1920))
        canvas_h = int(status.get("baseHeight", 1080))

        game_item = self._find_scene_item(client, scene_name, game_src)
        cam_item = self._find_scene_item(client, scene_name, cam_src)

        n_frames = int(det_cfg.get("capture_frames", 3))
        interval_ms = int(det_cfg.get("capture_interval_ms", 90))
        cam_frames = client.capture_source_frames(
            cam_src, count=n_frames, interval_ms=interval_ms
        )
        fused_cam = fuse_frames_remove_hands(cam_frames)

        game_bgr = None
        try:
            g_frames = client.capture_source_frames(game_src, count=1, interval_ms=0)
            game_bgr = g_frames[0]
        except Exception:
            game_bgr = None

        game_line_info = None
        if det_cfg.get("auto_detect_game_line") and game_bgr is not None:
            game_line_info = detect_game_judgment_line(game_bgr)
            if game_line_info:
                if align_cfg.get("preset") == "judgment_line":
                    align_cfg["norm_left"] = game_line_info["norm_left"]
                    align_cfg["norm_right"] = game_line_info["norm_right"]
                else:
                    align_cfg["norm_left"] = game_line_info["track_bottom_left"]
                    align_cfg["norm_right"] = game_line_info["track_bottom_right"]

        det = detect_slider(
            fused_cam,
            brightness_threshold=int(det_cfg.get("brightness_threshold", 0)),
            exclude_chevron_bezel=bool(det_cfg.get("exclude_chevron_bezel", True)),
            allow_flip_180=False,
        )

        with self.lock:
            self.last_cam_bgr = fused_cam
            self.last_game_bgr = game_bgr
            self.last_detection = det
            self.last_cam_item = cam_item
            self.last_game_item = game_item
            self.last_canvas_size = (canvas_w, canvas_h)

        return self._build_alignment_response(
            fused_cam, game_bgr, det, cam_item, game_item, align_cfg, canvas_w, canvas_h, game_line_info
        )

    def recalculate(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Recompute OBS transform & preview from cached frames after manual corner edit or slider tweak."""
        with self.lock:
            if self.last_cam_bgr is None or self.last_cam_item is None or self.last_game_item is None:
                raise RuntimeError("还没有捕获过画面，请先点击「识别并预览」或「一键自动对齐」。")
            self._merge_partial_config(payload)
            cam_bgr = self.last_cam_bgr
            game_bgr = self.last_game_bgr
            cam_item = self.last_cam_item
            game_item = self.last_game_item
            canvas_w, canvas_h = self.last_canvas_size
            align_cfg = dict(self.config["alignment"])

            corners = payload.get("corners")
            if corners and all(k in corners for k in ("tl", "tr", "br", "bl")):
                det = SliderDetection.from_corners(
                    tl=(float(corners["tl"][0]), float(corners["tl"][1])),
                    tr=(float(corners["tr"][0]), float(corners["tr"][1])),
                    br=(float(corners["br"][0]), float(corners["br"][1])),
                    bl=(float(corners["bl"][0]), float(corners["bl"][1])),
                    image_width=cam_bgr.shape[1],
                    image_height=cam_bgr.shape[0],
                    method="manual_adjusted",
                    confidence=1.0,
                )
                self.last_detection = det
            else:
                if self.last_detection is None:
                    raise RuntimeError("没有可用的检测结果。")
                det = self.last_detection

        return self._build_alignment_response(
            cam_bgr, game_bgr, det, cam_item, game_item, align_cfg, canvas_w, canvas_h, None
        )

    def _build_alignment_response(
        self,
        cam_bgr: np.ndarray,
        game_bgr: np.ndarray | None,
        det: SliderDetection,
        cam_item: dict[str, Any],
        game_item: dict[str, Any],
        align_cfg: dict[str, Any],
        canvas_w: int,
        canvas_h: int,
        game_line_info: dict[str, Any] | None,
    ) -> dict[str, Any]:
        cam_tf = cam_item.get("transform", {})
        cam_src_w = float(cam_tf.get("sourceWidth") or cam_bgr.shape[1])
        cam_src_h = float(cam_tf.get("sourceHeight") or cam_bgr.shape[0])

        target = compute_target_alignment(game_item.get("transform", {}), align_cfg)
        obs_tf = compute_obs_camera_transform(det, target, cam_src_w, cam_src_h, align_cfg)

        with self.lock:
            self.last_computed_transform = obs_tf

        preview = render_alignment_preview(
            cam_bgr=cam_bgr,
            det=det,
            obs_transform=obs_tf,
            target=target,
            game_bgr=game_bgr,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
        )
        overlay = render_detection_overlay(cam_bgr, det)

        tilt_hint = ""
        if abs(det.angle_deg) > 6.0:
            tilt_hint = f"摄像头物理倾角较大 ({det.angle_deg:+.1f}°)，已在 OBS 中自动旋转矫正；如需外框更方正，也可稍微扶正支架后再次点击对齐。"

        return {
            "ok": True,
            "detection": det.to_dict(),
            "target": target.to_dict(),
            "transform": obs_tf,
            "tilt_hint": tilt_hint,
            "game_line_detected": game_line_info,
            "raw_image": _encode_jpg_data_url(cam_bgr, quality=85),
            "overlay_image": _encode_jpg_data_url(overlay, quality=85),
            "preview_image": _encode_jpg_data_url(preview, quality=88),
            "can_undo": len(self.undo_stack) > 0,
        }

    def apply_to_obs(self) -> dict[str, Any]:
        with self.lock:
            if self.last_computed_transform is None or self.last_cam_item is None:
                raise RuntimeError("没有可应用的对齐参数，请先执行识别。")
            tf = dict(self.last_computed_transform)
            scene_name = self.last_cam_item["sceneName"]
            item_id = int(self.last_cam_item["sceneItemId"])
            source_name = self.last_cam_item["sourceName"]
            game_item = self.last_game_item
            keep_below = bool(self.config.get("alignment", {}).get("keep_camera_below_game", True))

        client = self.make_obs_client()
        prev_tf = client.get_scene_item_transform(scene_name, item_id)

        undo_entry = {
            "sceneName": scene_name,
            "sceneItemId": item_id,
            "sourceName": source_name,
            "transform": sanitize_obs_transform_for_set(prev_tf),
        }

        client.set_scene_item_transform(scene_name, item_id, tf)

        # Ensure camera layer sits below the game layer in the same scene so it never covers the game
        if keep_below and game_item and game_item.get("sceneName") == scene_name:
            try:
                cam_idx = client.call(
                    "GetSceneItemIndex", {"sceneName": scene_name, "sceneItemId": item_id}
                ).get("sceneItemIndex")
                game_idx = client.call(
                    "GetSceneItemIndex",
                    {"sceneName": scene_name, "sceneItemId": int(game_item["sceneItemId"])},
                ).get("sceneItemIndex")
                if cam_idx is not None and game_idx is not None and cam_idx > game_idx:
                    # Moving an item above game_idx down to game_idx places it directly below game_idx
                    client.call(
                        "SetSceneItemIndex",
                        {"sceneName": scene_name, "sceneItemId": item_id, "sceneItemIndex": int(game_idx)},
                    )
            except Exception:
                pass

        with self.lock:
            self.undo_stack.append(undo_entry)
            if len(self.undo_stack) > 15:
                self.undo_stack.pop(0)

        return {
            "ok": True,
            "applied_transform": tf,
            "sceneName": scene_name,
            "sourceName": source_name,
            "can_undo": True,
            "message": f"已成功将「{source_name}」自动对齐到游戏判定线！",
        }

    def undo_last(self) -> dict[str, Any]:
        with self.lock:
            if not self.undo_stack:
                raise RuntimeError("没有可撤销的历史记录。")
            entry = self.undo_stack.pop()
            remaining = len(self.undo_stack)

        client = self.make_obs_client()
        client.set_scene_item_transform(entry["sceneName"], entry["sceneItemId"], entry["transform"])
        return {
            "ok": True,
            "restored_source": entry["sourceName"],
            "can_undo": remaining > 0,
            "message": f"已恢复「{entry['sourceName']}」调整前的位置与大小。",
        }

    def _merge_partial_config(self, payload: dict[str, Any]) -> None:
        changed = False
        for section in ("obs", "alignment", "detection"):
            if section in payload and isinstance(payload[section], dict):
                self.config[section].update(payload[section])
                changed = True
        if changed:
            save_config(self.config)


def create_handler(state: AppState):
    class RequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _send_json(self, data: Any, status: int = 200) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/config":
                with state.lock:
                    self._send_json({
                        "ok": True,
                        "config": state.config,
                        "presets": ALIGNMENT_PRESETS,
                        "can_undo": len(state.undo_stack) > 0,
                    })
                return

            rel = "index.html" if path in ("/", "") else path.lstrip("/")
            file_path = (STATIC_DIR / rel).resolve()
            if not str(file_path).startswith(str(STATIC_DIR.resolve())) or not file_path.is_file():
                self._send_json({"ok": False, "error": "Not found"}, status=404)
                return

            ctype, _ = mimetypes.guess_type(str(file_path))
            data = file_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", f"{ctype or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json()

                if path == "/api/config":
                    with state.lock:
                        state._merge_partial_config(body)
                        cfg = state.config
                    self._send_json({"ok": True, "config": cfg})
                    return

                if path == "/api/obs/connect":
                    obs_override = body.get("obs") if isinstance(body, dict) else None
                    if obs_override:
                        with state.lock:
                            state._merge_partial_config({"obs": obs_override})
                    client = state.make_obs_client()
                    info = client.get_status_and_scenes()
                    scene = state.config["obs"].get("scene_name") or info["currentScene"]
                    if scene not in info["scenes"] and info["scenes"]:
                        scene = info["currentScene"] or info["scenes"][0]
                    items = client.get_scene_items(scene) if scene else []
                    g_guess, c_guess = guess_source_names(items)
                    with state.lock:
                        if not state.config["obs"].get("scene_name"):
                            state.config["obs"]["scene_name"] = scene
                        if not state.config["obs"].get("game_source") and g_guess:
                            state.config["obs"]["game_source"] = g_guess
                        if not state.config["obs"].get("camera_source") and c_guess:
                            state.config["obs"]["camera_source"] = c_guess
                        save_config(state.config)
                        cfg = state.config
                    self._send_json({
                        "ok": True,
                        "obs": info,
                        "scene_name": scene,
                        "items": items,
                        "guessed": {"game_source": g_guess, "camera_source": c_guess},
                        "config": cfg,
                    })
                    return

                if path == "/api/obs/scene-items":
                    scene = str(body.get("scene_name", "")).strip()
                    client = state.make_obs_client()
                    items = client.get_scene_items(scene)
                    g_guess, c_guess = guess_source_names(items)
                    self._send_json({
                        "ok": True,
                        "scene_name": scene,
                        "items": items,
                        "guessed": {"game_source": g_guess, "camera_source": c_guess},
                    })
                    return

                if path == "/api/detect":
                    res = state.detect_from_obs(body)
                    self._send_json(res)
                    return

                if path == "/api/recalculate":
                    res = state.recalculate(body)
                    if body.get("apply_immediately"):
                        apply_res = state.apply_to_obs()
                        res["applied"] = True
                        res["message"] = apply_res["message"]
                    self._send_json(res)
                    return

                if path == "/api/apply":
                    res = state.apply_to_obs()
                    self._send_json(res)
                    return

                if path == "/api/auto-align":
                    det_res = state.detect_from_obs(body)
                    apply_res = state.apply_to_obs()
                    det_res["applied"] = True
                    det_res["message"] = apply_res["message"]
                    self._send_json(det_res)
                    return

                if path == "/api/undo":
                    res = state.undo_last()
                    self._send_json(res)
                    return

                self._send_json({"ok": False, "error": f"Unknown endpoint: {path}"}, status=404)

            except OBSWebSocketError as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            except Exception as exc:
                traceback.print_exc()
                self._send_json({"ok": False, "error": str(exc)}, status=500)

    return RequestHandler


def run_server(open_browser: bool = True) -> None:
    state = AppState()
    host = state.config.get("server", {}).get("host", "127.0.0.1")
    port = int(state.config.get("server", {}).get("port", 18765))
    server = ThreadingHTTPServer((host, port), create_handler(state))
    url = f"http://{host}:{port}"
    print("=" * 60)
    print("  中二节奏手台摄像头 OBS 自动对齐工具 已启动")
    print(f"  控制面板地址: {url}")
    print("  提示: 可在 OBS「停靠窗口 -> 自定义浏览器停靠窗口」中嵌入此地址！")
    print("  按 Ctrl+C 退出程序")
    print("=" * 60)

    if open_browser:
        import webbrowser

        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在退出...")
    finally:
        server.server_close()


if __name__ == "__main__":
    import sys

    no_browser = "--no-browser" in sys.argv
    run_server(open_browser=not no_browser)
