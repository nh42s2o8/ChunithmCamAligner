"""Headless one-shot CLI for instant pre-stream handcam alignment in OBS."""
from __future__ import annotations

import sys

from .server import AppState, guess_source_names


def main() -> int:
    state = AppState()
    obs_cfg = state.config["obs"]

    print("[1/3] 正在连接 OBS Studio WebSocket...")
    client = state.make_obs_client()
    info = client.get_status_and_scenes()
    print(f"      已连接 OBS {info['obsVersion']} (画布 {info['baseWidth']}x{info['baseHeight']})")

    # Auto-fill scene/sources if not yet saved
    scene = obs_cfg.get("scene_name") or info["currentScene"]
    items = client.get_scene_items(scene)
    g_guess, c_guess = guess_source_names(items)
    game_src = obs_cfg.get("game_source") or g_guess
    cam_src = obs_cfg.get("camera_source") or c_guess

    if not scene or not game_src or not cam_src:
        print("[错误] 尚未配置场景或来源名称！请先运行「启动对齐面板.bat」选择一次游戏源和摄像头源。")
        return 1

    state._merge_partial_config({
        "obs": {"scene_name": scene, "game_source": game_src, "camera_source": cam_src}
    })
    print(f"      场景: {scene} | 游戏源: {game_src} | 摄像头源: {cam_src}")

    print("[2/3] 正在抓取摄像头画面并识别 16 键手台触摸区域...")
    res = state.detect_from_obs()
    det = res["detection"]
    tf = res["transform"]
    print(
        f"      识别成功! 置信度 {det['confidence']*100:.0f}% | "
        f"倾角 {det['angle_deg']:+.2f}° | 触摸区 {det['width_px']:.0f}x{det['height_px']:.0f}px"
    )
    if det.get("notes"):
        print(f"      说明: {det['notes']}")
    if res.get("tilt_hint"):
        print(f"      提示: {res['tilt_hint']}")

    print("[3/3] 正在应用变换到 OBS...")
    apply_res = state.apply_to_obs()
    print(
        f"      完成! 旋转={tf['rotation']:+.2f}°, 缩放={tf['scaleX']:.4f}x, "
        f"位置=({tf['positionX']}, {tf['positionY']}), "
        f"裁剪=(L:{tf['cropLeft']} T:{tf['cropTop']} R:{tf['cropRight']} B:{tf['cropBottom']})"
    )
    print(f"      {apply_res['message']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\n[对齐失败] {exc}")
        raise SystemExit(1)
