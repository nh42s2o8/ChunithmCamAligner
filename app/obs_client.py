"""Lightweight OBS WebSocket v5 client (zero extra OBS SDK dependencies)."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import uuid
from typing import Any

import cv2
import numpy as np
import websockets


class OBSWebSocketError(RuntimeError):
    """Raised when OBS WebSocket returns an error or connection fails."""


class OBSClient:
    """Synchronous facade over OBS WebSocket v5 protocol."""

    def __init__(self, host: str = "127.0.0.1", port: int = 4455, password: str = "", timeout: float = 6.0):
        self.host = host.strip() or "127.0.0.1"
        self.port = int(port)
        self.password = password or ""
        self.timeout = timeout

    def _run(self, coro):
        return asyncio.run(coro)

    async def _connect_and_auth(self):
        uri = f"ws://{self.host}:{self.port}"
        try:
            ws = await asyncio.wait_for(
                websockets.connect(uri, max_size=32 * 1024 * 1024, proxy=None),
                timeout=self.timeout,
            )
        except Exception as exc:
            raise OBSWebSocketError(
                f"无法连接到 OBS WebSocket ({uri})。请确认 OBS 已启动，并在「工具 -> WebSocket 服务器设置」中开启了 WebSocket 服务器。详细错误: {exc}"
            ) from exc

        try:
            hello_raw = await asyncio.wait_for(ws.recv(), timeout=self.timeout)
            hello = json.loads(hello_raw)
            if hello.get("op") != 0:
                raise OBSWebSocketError(f"非预期的 OBS Hello 响应: {hello}")

            d = hello.get("d", {})
            identify_data: dict[str, Any] = {
                "rpcVersion": d.get("rpcVersion", 1),
                "eventSubscriptions": 0,  # We don't need event floods
            }

            auth_info = d.get("authentication")
            if auth_info:
                if not self.password:
                    raise OBSWebSocketError("OBS WebSocket 已开启密码验证，请在配置中填写正确的服务器密码。")
                secret_hash = hashlib.sha256((self.password + auth_info["salt"]).encode("utf-8")).digest()
                secret_b64 = base64.b64encode(secret_hash).decode("ascii")
                auth_hash = hashlib.sha256((secret_b64 + auth_info["challenge"]).encode("utf-8")).digest()
                identify_data["authentication"] = base64.b64encode(auth_hash).decode("ascii")

            await ws.send(json.dumps({"op": 1, "d": identify_data}))
            ident_raw = await asyncio.wait_for(ws.recv(), timeout=self.timeout)
            ident = json.loads(ident_raw)
            if ident.get("op") != 2:
                raise OBSWebSocketError(f"OBS WebSocket 认证失败，请检查密码是否正确: {ident}")
            return ws
        except Exception:
            await ws.close()
            raise

    async def _request_on_ws(
        self, ws, request_type: str, request_data: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        req_id = str(uuid.uuid4())
        payload: dict[str, Any] = {
            "op": 6,
            "d": {
                "requestType": request_type,
                "requestId": req_id,
            },
        }
        if request_data is not None:
            payload["d"]["requestData"] = request_data

        await ws.send(json.dumps(payload))
        while True:
            raw = await asyncio.wait_for(ws.recv(), timeout=self.timeout)
            msg = json.loads(raw)
            if msg.get("op") == 7 and msg.get("d", {}).get("requestId") == req_id:
                d = msg["d"]
                status = d.get("requestStatus", {})
                if not status.get("result"):
                    code = status.get("code")
                    comment = status.get("comment", "")
                    raise OBSWebSocketError(f"OBS 请求 {request_type} 失败 (code={code}): {comment}")
                return d.get("responseData") or {}

    async def _call_single(self, request_type: str, request_data: dict[str, Any] | None = None) -> dict[str, Any]:
        ws = await self._connect_and_auth()
        try:
            return await self._request_on_ws(ws, request_type, request_data)
        finally:
            await ws.close()

    def call(self, request_type: str, request_data: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._run(self._call_single(request_type, request_data))

    def get_status_and_scenes(self) -> dict[str, Any]:
        async def _work():
            ws = await self._connect_and_auth()
            try:
                ver = await self._request_on_ws(ws, "GetVersion")
                video = await self._request_on_ws(ws, "GetVideoSettings")
                scenes_resp = await self._request_on_ws(ws, "GetSceneList")
                current_scene = scenes_resp.get("currentProgramSceneName", "")
                scenes = [s["sceneName"] for s in reversed(scenes_resp.get("scenes", []))]
                return {
                    "connected": True,
                    "obsVersion": ver.get("obsVersion", ""),
                    "obsWebSocketVersion": ver.get("obsWebSocketVersion", ""),
                    "baseWidth": video.get("baseWidth", 1920),
                    "baseHeight": video.get("baseHeight", 1080),
                    "currentScene": current_scene,
                    "scenes": scenes,
                }
            finally:
                await ws.close()

        return self._run(_work())

    def get_scene_items(self, scene_name: str) -> list[dict[str, Any]]:
        """List all scene items (flattening top-level groups if present)."""
        async def _work():
            ws = await self._connect_and_auth()
            try:
                resp = await self._request_on_ws(ws, "GetSceneItemList", {"sceneName": scene_name})
                items = resp.get("sceneItems", [])
                result = []
                for it in reversed(items):
                    entry = {
                        "sceneName": scene_name,
                        "sceneItemId": it["sceneItemId"],
                        "sourceName": it["sourceName"],
                        "inputKind": it.get("inputKind") or it.get("sourceType") or "",
                        "enabled": bool(it.get("sceneItemEnabled", True)),
                        "isGroup": bool(it.get("isGroup", False)),
                        "transform": it.get("sceneItemTransform", {}),
                    }
                    result.append(entry)
                    if it.get("isGroup"):
                        try:
                            g_resp = await self._request_on_ws(
                                ws, "GetGroupSceneItemList", {"sceneName": it["sourceName"]}
                            )
                            for git in reversed(g_resp.get("sceneItems", [])):
                                result.append({
                                    "sceneName": it["sourceName"],
                                    "parentGroup": it["sourceName"],
                                    "sceneItemId": git["sceneItemId"],
                                    "sourceName": git["sourceName"],
                                    "inputKind": git.get("inputKind") or git.get("sourceType") or "",
                                    "enabled": bool(git.get("sceneItemEnabled", True)),
                                    "isGroup": False,
                                    "transform": git.get("sceneItemTransform", {}),
                                })
                        except Exception:
                            pass
                return result
            finally:
                await ws.close()

        return self._run(_work())

    def get_scene_item_transform(self, scene_name: str, scene_item_id: int) -> dict[str, Any]:
        resp = self.call(
            "GetSceneItemTransform",
            {"sceneName": scene_name, "sceneItemId": int(scene_item_id)},
        )
        return resp.get("sceneItemTransform", {})

    def set_scene_item_transform(
        self, scene_name: str, scene_item_id: int, transform: dict[str, Any]
    ) -> None:
        self.call(
            "SetSceneItemTransform",
            {
                "sceneName": scene_name,
                "sceneItemId": int(scene_item_id),
                "sceneItemTransform": transform,
            },
        )

    @staticmethod
    def _decode_screenshot(data_url: str) -> np.ndarray:
        if "," in data_url:
            _, b64 = data_url.split(",", 1)
        else:
            b64 = data_url
        raw = base64.b64decode(b64)
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise OBSWebSocketError("无法解码 OBS 返回的截图数据。")
        return img

    def capture_source_frames(
        self,
        source_name: str,
        count: int = 1,
        interval_ms: int = 120,
        image_format: str = "jpg",
        quality: int = 95,
    ) -> list[np.ndarray]:
        """Capture 1..N live frames directly from an OBS source without locking the webcam."""
        count = max(1, min(12, int(count)))

        async def _work():
            ws = await self._connect_and_auth()
            frames: list[np.ndarray] = []
            try:
                for i in range(count):
                    req = {
                        "sourceName": source_name,
                        "imageFormat": image_format,
                        "imageCompressionQuality": quality,
                    }
                    resp = await self._request_on_ws(ws, "GetSourceScreenshot", req)
                    img = self._decode_screenshot(resp["imageData"])
                    frames.append(img)
                    if i + 1 < count and interval_ms > 0:
                        await asyncio.sleep(interval_ms / 1000.0)
                return frames
            finally:
                await ws.close()

        return self._run(_work())
