# -*- coding: utf-8 -*-
"""
agent_workflow/local_ai_inpaint.py
==================================
可选 Stage 7：局部掩膜 AI 语义精修模块（Mask-Guided Local Semantic Inpainting）。

核心设计原则（严格保真、绝不整图重绘）：
  1. 默认关闭，不替代前 6 阶段纯传统数字图像处理流水线；
  2. 仅聚焦于“多线划痕交叉高损核心区”或“用户手动画笔圈选的局部区域”（通常仅占全图 1%~8%），
     裁剪带充足上下文的正方形局部窗口送入图像编辑 API；
  3. 通用 OpenAI 兼容图像编辑接口（`/v1/images/edits`），同时内置阿里百炼/通义万相、
     SiliconFlow（Flux-Fill）与自定义中转站模板；
  4. 回贴原图时执行【外环 Lab 色彩对齐 + OpenCV 泊松无缝克隆/软羽化掩膜融合 + 非掩膜区硬锁定】，
     确保 92%~99% 未受损区域 100% 沿用纯传统算法像素，零全局幻觉。
"""

from __future__ import annotations

import base64
import io
import json
import ssl
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from agent_workflow.llm_client import AgentApiConfig, DeepSeekAgentClient
from core_algorithms.base import ToolResult, append_execution_log, ensure_uint8
from core_algorithms.inpainting import detect_high_damage_rois


INPAINT_PROVIDER_PRESETS: Dict[str, Dict[str, str]] = {
    "openai_compat": {
        "label": "OpenAI / 通用兼容中转站",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-image-1",
    },
    "siliconflow": {
        "label": "SiliconFlow 硅基流动 (Flux-Fill)",
        "base_url": "https://api.siliconflow.cn/v1",
        "model": "black-forest-labs/FLUX.1-Fill-dev",
    },
    "dashscope": {
        "label": "阿里云百炼 / 通义万相 2.1",
        "base_url": "https://dashscope.aliyuncs.com/api/v1/services/aigc/image2image/image-synthesis",
        "model": "wanx2.1-imageedit",
    },
    "custom": {
        "label": "自定义兼容接口",
        "base_url": "",
        "model": "",
    },
}


def _rgb_to_png_bytes(img_rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(ensure_uint8(img_rgb), mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _build_openai_rgba_mask_bytes(roi_rgb: np.ndarray, roi_mask_u8: np.ndarray) -> bytes:
    """
    生成符合 OpenAI `/v1/images/edits` 规范的 RGBA 掩膜 PNG：
      - alpha = 0   （全透明）表示需要模型重绘的局部破损像素；
      - alpha = 255 （不透明）表示锁定的完好参考像素。
    """
    h, w = roi_rgb.shape[:2]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = ensure_uint8(roi_rgb)
    rgba[:, :, 3] = np.where(roi_mask_u8 > 0, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def _build_bw_mask_bytes(roi_mask_u8: np.ndarray) -> bytes:
    """生成黑白二值掩膜 PNG（白色 255 = 重绘区，黑色 0 = 保留区，供 Flux-Fill / 万相等接口使用）。"""
    m = np.where(roi_mask_u8 > 0, 255, 0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(m, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def _decode_image_bytes_to_rgb(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("无法解码视觉模型返回的图像数据")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _color_align_to_ring(orig_roi: np.ndarray, gen_roi: np.ndarray, roi_mask_u8: np.ndarray) -> np.ndarray:
    """以掩膜外环 8px 完好像素为基准，对齐生成局部的 Lab 亮度/色度统计分布，消除接缝色差。"""
    m = (roi_mask_u8 > 0).astype(np.uint8)
    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    ring = (cv2.dilate(m, k_ring, iterations=1) > 0) & (m == 0)
    if int(np.sum(ring)) < 30:
        return gen_roi

    orig_lab = cv2.cvtColor(orig_roi, cv2.COLOR_RGB2LAB).astype(np.float32)
    gen_lab = cv2.cvtColor(gen_roi, cv2.COLOR_RGB2LAB).astype(np.float32)
    aligned = gen_lab.copy()
    for ch in range(3):
        o_vals = orig_lab[:, :, ch][ring]
        g_vals = gen_lab[:, :, ch][ring]
        o_mean, o_std = float(np.mean(o_vals)), float(np.std(o_vals)) + 1e-4
        g_mean, g_std = float(np.mean(g_vals)), float(np.std(g_vals)) + 1e-4
        scale = float(np.clip(o_std / g_std, 0.72, 1.35))
        aligned[:, :, ch] = np.clip((gen_lab[:, :, ch] - g_mean) * scale + o_mean, 0.0, 255.0)
    return cv2.cvtColor(aligned.astype(np.uint8), cv2.COLOR_LAB2RGB)


def _seamless_composite_roi(orig_roi: np.ndarray, gen_roi: np.ndarray, roi_mask_u8: np.ndarray) -> np.ndarray:
    """
    将局部生成结果无缝回贴至原 ROI：
      1. 外环色彩统计对齐；
      2. 在安全边界内尝试 OpenCV 泊松无缝克隆（NORMAL_CLONE）以自动统一局部光照；
      3. 使用软羽化掩膜融合并严格硬锁定非掩膜像素，确保未破损区零篡改。
    """
    h, w = orig_roi.shape[:2]
    if gen_roi.shape[:2] != (h, w):
        gen_roi = cv2.resize(gen_roi, (w, h), interpolation=cv2.INTER_LANCZOS4)

    gen_aligned = _color_align_to_ring(orig_roi, gen_roi, roi_mask_u8)

    # 仅在掩膜边界留出 2px 过渡，其余非掩膜区严格硬保留原图
    m_bin = (roi_mask_u8 > 0).astype(np.uint8)
    k_soft = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m_dil = cv2.dilate(m_bin, k_soft, iterations=1)
    blended_src = gen_aligned

    # 泊松克隆要求掩膜不紧贴图像最外圈 2px
    ys, xs = np.nonzero(m_dil)
    if len(ys) > 20 and ys.min() > 2 and ys.max() < h - 3 and xs.min() > 2 and xs.max() < w - 3:
        try:
            cx = int((xs.min() + xs.max()) // 2)
            cy = int((ys.min() + ys.max()) // 2)
            cloned_bgr = cv2.seamlessClone(
                cv2.cvtColor(gen_aligned, cv2.COLOR_RGB2BGR),
                cv2.cvtColor(orig_roi, cv2.COLOR_RGB2BGR),
                (m_dil * 255).astype(np.uint8),
                (cx, cy),
                cv2.NORMAL_CLONE,
            )
            cloned_rgb = cv2.cvtColor(cloned_bgr, cv2.COLOR_BGR2RGB)
            # 泊松与对齐直贴按 0.55:0.45 混合，兼得光照平滑与五官色彩真实不发灰
            blended_src = ensure_uint8(0.55 * cloned_rgb.astype(np.float32) + 0.45 * gen_aligned.astype(np.float32))
        except Exception:
            blended_src = gen_aligned

    # 色度漂移守卫：抑制生图模型在局部注入突兀的红唇/粉舌等异常高饱和偏色
    orig_lab = cv2.cvtColor(orig_roi, cv2.COLOR_RGB2LAB).astype(np.float32)
    src_lab = cv2.cvtColor(blended_src, cv2.COLOR_RGB2LAB).astype(np.float32)
    for ch in (1, 2):
        delta = np.clip(src_lab[:, :, ch] - orig_lab[:, :, ch], -11.0, 11.0)
        src_lab[:, :, ch] = np.clip(orig_lab[:, :, ch] + delta, 0.0, 255.0)
    blended_src = cv2.cvtColor(src_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)

    # 软羽化掩膜融合 + 非掩膜区硬保护（仅在掩膜极近邻 2px 过渡，外围 100% 锁死纯传统像素）
    alpha = cv2.GaussianBlur(m_dil.astype(np.float32), (5, 5), 1.2)
    alpha = np.where(m_bin > 0, np.maximum(alpha, 0.90), alpha * 0.35)
    alpha = np.clip(alpha, 0.0, 1.0)[:, :, None]
    out = orig_roi.astype(np.float32) * (1.0 - alpha) + blended_src.astype(np.float32) * alpha
    return ensure_uint8(out)


def _extract_crossing_hub_mask(roi_mask_u8: np.ndarray) -> np.ndarray:
    """
    自动模式精准收紧重绘掩膜：
    只保留多线划痕交叉导致的宽缺损核心区（传统插值确实糊掉的极小区域），
    剔除已经由纯传统算法修好的细划痕枝干（避免把完好的嘴角、眼睛等卷入 AI 重绘）。
    """
    m_bin = (roi_mask_u8 > 0).astype(np.uint8)
    if not np.any(m_bin):
        return roi_mask_u8
    dist = cv2.distanceTransform(m_bin, cv2.DIST_L2, 5)
    nz = dist[m_bin > 0]
    th = max(2.9, float(np.percentile(nz, 90)))
    seed = (dist >= th).astype(np.uint8)
    if not np.any(seed):
        seed = (dist >= float(np.percentile(nz, 95))).astype(np.uint8)
    # 仅保留最大主交叉核心周围 10px 内的划痕像素，彻底隔离邻近完好五官
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(seed, connectivity=8)
    if num_l > 1:
        best_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        seed = (labels == best_lbl).astype(np.uint8)
    k_vicinity = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    tight_core = cv2.dilate(seed, k_vicinity, iterations=1) & m_bin
    if int(np.sum(tight_core)) < 25:
        return roi_mask_u8
    return (tight_core * 255).astype(np.uint8)


def _craft_vision_grounded_prompt(api_cfg: AgentApiConfig, roi_rgb: np.ndarray,
                                  roi_mask_u8: np.ndarray, user_hint: str,
                                  prefer_chinese: bool = True) -> Tuple[str, Optional[str]]:
    """
    优先使用多模态视觉模型（VLM）亲眼观察标红掩膜的局部 ROI，生成严格贴合原图表情与光影的局部修复提示词；
    彻底消除“盲猜提示词”导致的五官跑偏或突兀红唇。
    """
    vlm_observation: Optional[str] = None
    hint = (user_hint or "").strip()

    # 1. 若具备 VLM 视觉能力（含自动复用百炼 qwen-vl-plus），先看图写精准局部修复指令
    if api_cfg.has_vlm():
        vis_roi = roi_rgb.copy()
        m = roi_mask_u8 > 0
        vis_roi[m] = np.clip(0.45 * vis_roi[m].astype(np.float32) + 0.55 * np.array([239, 68, 68], dtype=np.float32), 0, 255).astype(np.uint8)
        client = DeepSeekAgentClient(api_cfg)
        vlm_q = (
            "请仔细观察这张照片的局部区域，其中红色半透明覆盖的小块是待修补的受损位置。"
            "请仅用一句简短、写实、保守的中文修复指令描述红色区域原本应该自然呈现的细节（严格贴合周围肤色、光影、质感与人物自然神态），"
            "严禁凭空添加浓妆、红唇、舌头、多余牙齿或改变未标红区域的任何五官。只输出修复指令本身，不超过45字。"
        )
        if hint:
            vlm_q += f"（用户补充要求：{hint}）"
        desc = client.describe_image_with_vlm(vis_roi, vlm_q, max_side=512)
        if desc:
            vlm_observation = desc.strip().strip('"').strip("'")
            if prefer_chinese:
                return f"{vlm_observation}，严格保持周围未受损区域原貌与自然色调不变。", vlm_observation
            return (
                f"Conservatively restore ONLY the masked tiny region: {vlm_observation}. "
                "Match surrounding skin tone, lighting, and vintage grain naturally. Do NOT alter unmasked areas or exaggerate colors."
            ), vlm_observation

    # 2. 无 VLM 时的极度保守兜底提示词（不泛泛诱导画红唇/五官）
    if prefer_chinese:
        base_cn = "仅极轻微且写实地修补掩膜内受损区域的自然过渡与细微质感，严格贴合周边肤色、光影和原图神态，严禁重画浓艳嘴唇或改动未掩膜区域。"
        return (f"{base_cn} {hint}".strip() if hint else base_cn), None

    base_en = (
        "Conservatively and seamlessly restore ONLY the tiny masked damaged patch to match the exact surrounding "
        "skin tone, lighting, subtle natural texture, and film grain. Do NOT alter any unmasked facial features or add vivid colors."
    )
    return (f"{base_en} {hint}".strip() if hint else base_en), None


def _verify_s7_with_vlm(api_cfg: AgentApiConfig, before_roi: np.ndarray, after_roi: np.ndarray) -> Tuple[bool, Optional[str]]:
    """可选：若 VLM 在线，对比精修前后局部图核验是否存在五官畸变或严重偏离原貌。"""
    if not api_cfg.has_vlm():
        return True, None
    try:
        from agent_workflow.llm_client import extract_json_object
        client = DeepSeekAgentClient(api_cfg)
        reply = client.compare_images_with_vlm(
            before_roi, after_roi,
            "左图是局部精修前，右图是局部精修后。请判断右图是否自然修复了破损且忠实于左图原貌？"
            "如果右图出现了明显的五官畸变、突兀红唇/舌头、表情被篡改或严重偏色，请判定 faithful=false。"
            "仅返回 JSON: {\"faithful\": true/false, \"reason\": \"一句话原因\"}",
        )
        if not reply:
            return True, None
        parsed = extract_json_object(reply)
        return bool(parsed.get("faithful", True)), str(parsed.get("reason", ""))
    except Exception:
        return True, None


def _http_call(method: str, url: str, headers: Optional[Dict[str, str]] = None,
               json_body: Optional[Dict[str, Any]] = None, timeout: float = 60.0) -> Tuple[int, bytes]:
    """基于 Python 标准库 urllib.request 的轻量 HTTP 客户端（零第三方依赖，打包 100% 稳定）。"""
    req_headers = dict(headers or {})
    data: Optional[bytes] = None
    if json_body is not None:
        data = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method.upper())
    ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            return int(resp.getcode() or 200), resp.read()
    except urllib.error.HTTPError as e:
        body = b""
        try:
            body = e.read()
        except Exception:
            pass
        return int(e.code), body


def _call_openai_compat_edit(api_cfg: AgentApiConfig, roi_rgb: np.ndarray,
                             roi_mask_u8: np.ndarray, prompt: str) -> np.ndarray:
    """调用通用 OpenAI 兼容 `/v1/images/edits` 接口（兼容 OpenAI / 中转站 / OneAPI / NewAPI）。"""
    from openai import OpenAI

    key = api_cfg.resolved_inpaint_key()
    base_url = api_cfg.inpaint_base_url.strip() or "https://api.openai.com/v1"
    model = api_cfg.inpaint_model.strip() or "gpt-image-1"

    # 统一缩放至标准编辑分辨率（gpt-image-1 默认 1024x1024，dall-e-2 支持 512x512）
    target_side = 1024 if ("gpt-image" in model.lower() or "flux" in model.lower()) else 512
    roi_sq = cv2.resize(roi_rgb, (target_side, target_side), interpolation=cv2.INTER_LANCZOS4)
    mask_sq = cv2.resize(roi_mask_u8, (target_side, target_side), interpolation=cv2.INTER_NEAREST)

    img_bytes = _rgb_to_png_bytes(roi_sq)
    mask_bytes = _build_openai_rgba_mask_bytes(roi_sq, mask_sq)

    client = OpenAI(api_key=key, base_url=base_url, timeout=90.0)
    size_str = f"{target_side}x{target_side}"

    last_err: Optional[Exception] = None
    for try_size in (size_str, "1024x1024", "512x512"):
        try:
            kwargs: Dict[str, Any] = {
                "model": model,
                "image": ("roi.png", img_bytes, "image/png"),
                "mask": ("mask.png", mask_bytes, "image/png"),
                "prompt": prompt,
                "size": try_size,
            }
            if "gpt-image" not in model.lower():
                kwargs["response_format"] = "b64_json"
            resp = client.images.edit(**kwargs)
            item = resp.data[0]
            if getattr(item, "b64_json", None):
                return _decode_image_bytes_to_rgb(base64.b64decode(item.b64_json))
            if getattr(item, "url", None):
                code, raw = _http_call("GET", item.url, timeout=60.0)
                if code >= 400:
                    raise RuntimeError(f"下载生成结果失败 (HTTP {code})")
                return _decode_image_bytes_to_rgb(raw)
            raise RuntimeError("接口返回中既无 b64_json 也无图像 URL")
        except Exception as exc:
            last_err = exc
            if "size" not in str(exc).lower() and "response_format" not in str(exc).lower():
                break
    raise RuntimeError(f"OpenAI 兼容局部重绘调用失败: {last_err}")


def _call_siliconflow_inpaint(api_cfg: AgentApiConfig, roi_rgb: np.ndarray,
                              roi_mask_u8: np.ndarray, prompt: str) -> np.ndarray:
    """调用 SiliconFlow 硅基流动图像局部重绘接口（支持 Flux-Fill base64 JSON 协议，自动回退 edits）。"""
    key = api_cfg.resolved_inpaint_key()
    base = (api_cfg.inpaint_base_url.strip() or "https://api.siliconflow.cn/v1").rstrip("/")
    model = api_cfg.inpaint_model.strip() or "black-forest-labs/FLUX.1-Fill-dev"

    roi_sq = cv2.resize(roi_rgb, (512, 512), interpolation=cv2.INTER_LANCZOS4)
    mask_sq = cv2.resize(roi_mask_u8, (512, 512), interpolation=cv2.INTER_NEAREST)
    img_b64 = "data:image/png;base64," + base64.b64encode(_rgb_to_png_bytes(roi_sq)).decode("ascii")
    mask_b64 = "data:image/png;base64," + base64.b64encode(_build_bw_mask_bytes(mask_sq)).decode("ascii")

    url = f"{base}/images/generations"
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "prompt": prompt,
        "image": img_b64,
        "mask": mask_b64,
        "image_size": "512x512",
        "num_inference_steps": 24,
    }
    code, raw = _http_call("POST", url, headers=headers, json_body=payload, timeout=90.0)
    if code >= 400:
        return _call_openai_compat_edit(api_cfg, roi_rgb, roi_mask_u8, prompt)

    data = json.loads(raw.decode("utf-8", errors="replace"))
    imgs = data.get("images") or data.get("data") or []
    if not imgs:
        raise RuntimeError(f"SiliconFlow 返回为空: {str(data)[:200]}")
    first = imgs[0]
    if isinstance(first, dict) and first.get("b64_json"):
        return _decode_image_bytes_to_rgb(base64.b64decode(first["b64_json"]))
    if isinstance(first, dict) and first.get("url"):
        c2, r2 = _http_call("GET", first["url"], timeout=60.0)
        if c2 >= 400:
            raise RuntimeError(f"下载图像失败 (HTTP {c2})")
        return _decode_image_bytes_to_rgb(r2)
    raise RuntimeError("无法解析 SiliconFlow 返回的图像结果")


def _call_dashscope_inpaint(api_cfg: AgentApiConfig, roi_rgb: np.ndarray,
                            roi_mask_u8: np.ndarray, prompt: str) -> np.ndarray:
    """调用阿里云百炼 DashScope 局部重绘（若用户填兼容地址则自动走 OpenAI 兼容协议）。"""
    base = api_cfg.inpaint_base_url.strip()
    if "compatible-mode" in base:
        return _call_openai_compat_edit(api_cfg, roi_rgb, roi_mask_u8, prompt)

    key = api_cfg.resolved_inpaint_key()
    url = base or "https://dashscope.aliyuncs.com/api/v1/services/aigc/image2image/image-synthesis"
    raw_model = (api_cfg.inpaint_model or "").strip()
    # 自动避开即将下线且无法开通的旧版 wanx-x-painting，零手动修改即可无缝升级到 wanx2.1-imageedit
    candidate_models: List[str] = []
    if raw_model and raw_model.lower() != "wanx-x-painting":
        candidate_models.append(raw_model)
    if "wanx2.1-imageedit" not in candidate_models:
        candidate_models.append("wanx2.1-imageedit")

    roi_sq = cv2.resize(roi_rgb, (512, 512), interpolation=cv2.INTER_LANCZOS4)
    mask_sq = cv2.resize(roi_mask_u8, (512, 512), interpolation=cv2.INTER_NEAREST)
    img_b64 = "data:image/png;base64," + base64.b64encode(_rgb_to_png_bytes(roi_sq)).decode("ascii")
    mask_b64 = "data:image/png;base64," + base64.b64encode(_build_bw_mask_bytes(mask_sq)).decode("ascii")

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "X-DashScope-Async": "enable",
    }

    task_id = None
    last_err_msg = ""
    for model in candidate_models:
        is_v2_edit = "imageedit" in model.lower()
        input_obj: Dict[str, Any] = {
            "base_image_url": img_b64,
            "mask_image_url": mask_b64,
            "prompt": prompt,
        }
        if is_v2_edit:
            input_obj["function"] = "description_edit_with_mask"
        payload = {
            "model": model,
            "input": input_obj,
            "parameters": {"n": 1} if is_v2_edit else {"n": 1, "size": "512*512"},
        }
        code, raw = _http_call("POST", url, headers=headers, json_body=payload, timeout=60.0)
        txt = raw.decode("utf-8", errors="replace")
        if code < 400:
            task_id = (json.loads(txt).get("output") or {}).get("task_id")
            if task_id:
                api_cfg.inpaint_model = model
                break
        last_err_msg = f"百炼提交任务失败 ({model}, HTTP {code}): {txt[:240]}"
    if not task_id:
        raise RuntimeError(last_err_msg or "百炼未返回 task_id")

    # 轮询异步任务结果（最长 60s，自动复用同一域名）
    from urllib.parse import urlparse
    parsed_u = urlparse(url)
    host_prefix = f"{parsed_u.scheme}://{parsed_u.netloc}" if parsed_u.netloc else "https://dashscope.aliyuncs.com"
    poll_url = f"{host_prefix}/api/v1/tasks/{task_id}"
    for _ in range(30):
        time.sleep(2.0)
        pc, praw = _http_call("GET", poll_url, headers={"Authorization": f"Bearer {key}"}, timeout=30.0)
        if pc >= 400:
            raise RuntimeError(f"百炼轮询失败 (HTTP {pc})")
        out = json.loads(praw.decode("utf-8", errors="replace")).get("output") or {}
        st = out.get("task_status")
        if st == "SUCCEEDED":
            results = out.get("results") or []
            if results and results[0].get("url"):
                ic, iraw = _http_call("GET", results[0]["url"], timeout=60.0)
                if ic >= 400:
                    raise RuntimeError(f"下载百炼生成图失败 (HTTP {ic})")
                return _decode_image_bytes_to_rgb(iraw)
            raise RuntimeError("百炼任务成功但未返回图像 URL")
        if st in ("FAILED", "CANCELED"):
            raise RuntimeError(f"百炼任务失败: {out.get('message', st)}")
    raise RuntimeError("百炼局部重绘任务超时")


def fetch_available_inpaint_models(api_cfg: AgentApiConfig) -> Dict[str, Any]:
    """
    自动探测并抓取当前生图/图像编辑接口账号下可用的模型列表，
    智能将支持局部重绘/图像编辑的模型（wanx2.1-imageedit / gpt-image / flux / image-edit 等）排在最前。
    """
    t0 = time.perf_counter()
    key = api_cfg.resolved_inpaint_key()
    base = (api_cfg.inpaint_base_url or "").strip().rstrip("/")
    provider = (api_cfg.inpaint_api_provider or "openai_compat").strip()
    if not key:
        return {"status": "error", "models": [], "message": "请先填写图像编辑 API Key"}

    # 确定 /models 探测地址（百炼原生生图端点自动映射至百炼 compatible-mode/v1/models）
    if provider == "dashscope" or "dashscope.aliyuncs.com" in base:
        models_url = "https://dashscope.aliyuncs.com/compatible-mode/v1/models"
    else:
        if not base:
            return {"status": "error", "models": [], "message": "请先填写接口地址 (Base URL)"}
        models_url = base if base.endswith("/models") else f"{base}/models"

    try:
        code, raw = _http_call("GET", models_url, headers={"Authorization": f"Bearer {key}"}, timeout=15.0)
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if code in (401, 403):
            return {"status": "error", "models": [], "elapsed_ms": ms, "message": f"API Key 鉴权失败 (HTTP {code})"}
        if code >= 400:
            # 若端点未开放 /models，返回该平台内置推荐模型兜底
            fallback = _fallback_inpaint_models(provider)
            return {
                "status": "success",
                "models": fallback,
                "recommended": fallback[0] if fallback else "",
                "elapsed_ms": ms,
                "from_fallback": True,
                "message": f"接口未开放 /models (HTTP {code})，已加载平台推荐模型",
            }

        data = json.loads(raw.decode("utf-8", errors="replace"))
        items = data.get("data") or data.get("models") or []
        all_ids: List[str] = []
        for it in items:
            mid = it.get("id") if isinstance(it, dict) else str(it)
            if mid:
                all_ids.append(str(mid))
        all_ids = sorted(set(all_ids))

        # 过滤掉已知下线旧模型，并按「图像编辑/局部重绘」相关性打分排序
        img_keywords = ("imageedit", "image-edit", "gpt-image", "inpaint", "fill", "dall-e", "flux", "wanx", "wan2", "kontext", "imagen", "kolors", "edit", "image")
        edit_priority = ("imageedit", "image-edit", "gpt-image", "inpaint", "fill", "dall-e-2", "kontext")

        def _score(mid: str) -> Tuple[int, str]:
            ml = mid.lower()
            if "wanx-x-painting" in ml:
                return (99, ml)  # 即将下线模型沉底
            if any(k in ml for k in edit_priority):
                return (0, ml)
            if any(k in ml for k in img_keywords):
                return (1, ml)
            return (2, ml)

        # 优先仅展示图像相关模型；若中转站返回全是自定义名则保留全部
        img_only = [m for m in all_ids if _score(m)[0] <= 1]
        ordered = sorted(img_only if img_only else all_ids, key=_score)
        # 若百炼 /models 仅返回对话模型而未列出异步 wanx 模型，自动把新版推荐置顶补充
        if (provider == "dashscope" or "dashscope.aliyuncs.com" in base) and not any("imageedit" in m.lower() for m in ordered):
            ordered = ["wanx2.1-imageedit"] + ordered
        ordered = ordered[:60]

        return {
            "status": "success",
            "models": ordered,
            "recommended": ordered[0] if ordered else "",
            "total_fetched": len(all_ids),
            "elapsed_ms": ms,
            "message": f"已自动检测到 {len(ordered)} 个可用图像/编辑模型",
        }
    except Exception as exc:
        fallback = _fallback_inpaint_models(provider)
        return {
            "status": "error",
            "models": fallback,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "message": f"拉取异常: {exc}",
        }


def _fallback_inpaint_models(provider: str) -> List[str]:
    if provider == "dashscope":
        return ["wanx2.1-imageedit", "qwen-image-edit"]
    if provider == "siliconflow":
        return ["black-forest-labs/FLUX.1-Kontext-dev", "black-forest-labs/FLUX.1-Fill-dev"]
    return ["gpt-image-1", "dall-e-2"]


def test_local_inpaint_connection(api_cfg: AgentApiConfig) -> Dict[str, Any]:
    """轻量探测局部重绘 API 配置与连通性（纯标准库，不消耗昂贵生图额度）。"""
    t0 = time.perf_counter()
    key = api_cfg.resolved_inpaint_key()
    base = api_cfg.inpaint_base_url.strip()
    model = api_cfg.inpaint_model.strip()
    if not key:
        return {"status": "error", "message": "请先填写局部重绘视觉模型 API Key"}
    if not base:
        return {"status": "error", "message": "请填写视觉模型接口地址 (Base URL)"}

    try:
        headers = {"Authorization": f"Bearer {key}"}
        probe_url = base.rstrip("/")
        if api_cfg.inpaint_api_provider == "dashscope" and "compatible-mode" not in probe_url:
            # 对 DashScope 原生接口做鉴权头探测（发空 body 预期 400 而非 401 即代表网络与鉴权可达）
            code, raw = _http_call(
                "POST", probe_url,
                headers={**headers, "Content-Type": "application/json", "X-DashScope-Async": "enable"},
                json_body={}, timeout=15.0,
            )
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if code in (401, 403):
                return {"status": "error", "elapsed_ms": ms, "message": f"API Key 鉴权失败 (HTTP {code})"}
            return {"status": "success", "model": model, "elapsed_ms": ms, "message": "百炼端点可达且鉴权有效"}

        # OpenAI 兼容端点探测 GET /models
        models_url = probe_url if probe_url.endswith("/models") else f"{probe_url}/models"
        code, _ = _http_call("GET", models_url, headers=headers, timeout=15.0)
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if code in (401, 403):
            return {"status": "error", "elapsed_ms": ms, "message": f"API Key 鉴权失败 (HTTP {code})"}
        if code < 400:
            return {"status": "success", "model": model, "elapsed_ms": ms, "message": "图像编辑 API 连通正常"}
        return {"status": "success", "model": model, "elapsed_ms": ms, "message": f"端点可达 (HTTP {code})，可执行局部重绘"}
    except Exception as exc:
        return {
            "status": "error",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "message": f"连接异常: {exc}",
        }


def run_local_ai_inpaint(
    img_rgb: np.ndarray,
    damage_mask: np.ndarray,
    api_cfg: AgentApiConfig,
    user_hint: str = "",
    manual_mode: bool = False,
    max_rois: int = 1,
    log_path: Optional[str] = None,
) -> ToolResult:
    """
    执行可选 Stage 7：局部掩膜 AI 语义精修（带 VLM 看图写精准提示词 + 交叉核心掩膜收缩 + 身份防偏离守卫）。
      - manual_mode=True : 直接使用用户手动画笔涂抹的精确局部区域；
      - manual_mode=False: 仅自动聚焦最严重的 1 处多线划痕交叉宽核心（<1% 面积，绝不误伤周边已修好的五官）。
    """
    t0 = time.perf_counter()
    if not api_cfg.has_local_inpaint():
        raise RuntimeError("尚未配置局部重绘视觉模型 API Key / Base URL / 模型名，请先在「API 设置」中配置。")

    h, w = img_rgb.shape[:2]
    m_u8 = ((damage_mask > 0).astype(np.uint8)) * 255
    if not np.any(m_u8):
        raise RuntimeError("当前没有需要局部精修的破损区域（请先运行划痕检测，或在并排视图用画笔涂抹需要重绘的局部）。")

    if manual_mode:
        rois = detect_high_damage_rois(m_u8, min_half_width=0.5, pad_scale=2.4, min_crop_size=224, max_crop_size=384, max_rois=max(1, max_rois))
    else:
        rois = detect_high_damage_rois(m_u8, min_half_width=3.2, pad_scale=2.5, min_crop_size=192, max_crop_size=280, max_rois=1)

    if not rois:
        raise RuntimeError("未检测到显著宽破损/交叉核心区；如需精修特定五官，请在并排左图用「画笔涂抹」圈选后再点击局部精修。")

    out = img_rgb.copy()
    provider = (api_cfg.inpaint_api_provider or "openai_compat").strip()
    prefer_cn = provider == "dashscope" or "dashscope.aliyuncs.com" in (api_cfg.inpaint_base_url or "")
    processed_rois: List[Dict[str, Any]] = []
    total_edited_px = 0
    prompts_used: List[str] = []
    vlm_checks: List[Dict[str, Any]] = []

    for roi_info in rois:
        x0, y0, x1, y1 = roi_info["bbox"]
        roi_rgb = out[y0:y1, x0:x1].copy()
        roi_mask = m_u8[y0:y1, x0:x1].copy()
        if not manual_mode:
            # 自动模式精准收紧至交叉核心区，剔除周边已修好的细划痕枝干，防止波及邻近完好五官
            roi_mask = _extract_crossing_hub_mask(roi_mask)
        if not np.any(roi_mask):
            continue

        # 仅轻扩 1px 覆盖边缘，不撑大掩膜
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        roi_mask_exp = cv2.dilate(roi_mask, k3, iterations=1)

        prompt, vlm_obs = _craft_vision_grounded_prompt(api_cfg, roi_rgb, roi_mask_exp, user_hint, prefer_chinese=prefer_cn)
        prompts_used.append(prompt)

        if provider == "siliconflow":
            gen_roi = _call_siliconflow_inpaint(api_cfg, roi_rgb, roi_mask_exp, prompt)
        elif provider == "dashscope":
            gen_roi = _call_dashscope_inpaint(api_cfg, roi_rgb, roi_mask_exp, prompt)
        else:
            gen_roi = _call_openai_compat_edit(api_cfg, roi_rgb, roi_mask_exp, prompt)

        composited = _seamless_composite_roi(roi_rgb, gen_roi, roi_mask_exp)

        # VLM 视觉一致性守卫：若识别出局部重绘偏离原貌，自动降权保真
        faithful, vlm_reason = _verify_s7_with_vlm(api_cfg, roi_rgb, composited)
        if not faithful:
            composited = ensure_uint8(0.65 * roi_rgb.astype(np.float32) + 0.35 * composited.astype(np.float32))
        if vlm_reason or vlm_obs:
            vlm_checks.append({"vlm_prompt_obs": vlm_obs, "faithful": faithful, "verify_reason": vlm_reason})

        out[y0:y1, x0:x1] = composited
        px_cnt = int(np.sum(roi_mask_exp > 0))
        total_edited_px += px_cnt
        processed_rois.append({
            "bbox": [int(x0), int(y0), int(x1), int(y1)],
            "edited_pixels": px_cnt,
            "area_ratio_pct": round(px_cnt * 100.0 / float(h * w), 2),
            "vlm_faithful": faithful,
        })

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    res = ToolResult(
        status="success",
        tool_name="semantic_local_inpaint",
        params_used={
            "provider": provider,
            "model": api_cfg.inpaint_model,
            "roi_count": len(processed_rois),
            "edited_area_pct": round(total_edited_px * 100.0 / float(h * w), 2),
            "manual_mode": bool(manual_mode),
            "vlm_guided": bool(api_cfg.has_vlm()),
        },
        elapsed_ms=elapsed_ms,
        image=out,
        mask=m_u8,
        extra={
            "rois": processed_rois,
            "prompt_used": prompts_used[0] if prompts_used else "",
            "vlm_checks": vlm_checks,
            "total_edited_pixels": total_edited_px,
        },
    )
    if log_path:
        append_execution_log(log_path, res)
    return res
