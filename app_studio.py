# -*- coding: utf-8 -*-
"""
app_studio.py
=============
Zen Studio v3.0 — 极简亮白旧照片复原桌面软件主入口（Windows 原生 Edge WebView2 + 纯传统引擎 + DeepSeek 4-Agent）。
  - 极简亮白主题（Polar Light），零个人信息，全线性 SVG 图标，画布占比 ≥ 78%；
  - 直接挂载纯传统六阶段物理逆序引擎（含保纹理防涂抹 NLM + 导向滤波清晰度精修）与 DeepSeek 4-Agent 自主反思工作流。
"""

from __future__ import annotations

import base64
import os
import sys
import threading
import time
import traceback
from typing import Any, Dict, Optional

# PyInstaller --windowed 模式下 sys.stdout / sys.stderr 为 None，
# 必须安全重定向，防止 bottle / wsgiref 本地静态服务器写访问日志时崩溃。
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

import cv2
import numpy as np
import webview


def get_resource_dir() -> str:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return str(sys._MEIPASS)
    return os.path.dirname(os.path.abspath(__file__))


def get_app_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


RESOURCE_DIR = get_resource_dir()
BASE_DIR = get_app_dir()
if RESOURCE_DIR not in sys.path:
    sys.path.insert(0, RESOURCE_DIR)

from agent_bridge.tool_registry import MCP_TOOL_SCHEMAS, export_mcp_schemas_json
from agent_workflow.llm_client import (
    LLM_PROVIDER_PRESETS,
    AgentApiConfig,
    UniversalAgentClient,
    load_api_config,
    save_api_config,
)
from agent_workflow.local_ai_inpaint import (
    INPAINT_PROVIDER_PRESETS,
    fetch_available_inpaint_models,
    run_local_ai_inpaint,
    test_local_inpaint_connection,
)
from agent_workflow.orchestrator import OldPhotoAgentWorkflow
from core_algorithms.base import _json_safe, imread_rgb, imwrite_rgb
from core_algorithms.demo_loader import DAMAGE_KINDS, list_available_demos, load_demo_case
from core_algorithms.metrics import evaluate_image
from pipeline import DEFAULT_CONFIG, recommend_config_from_diagnosis, run_configurable_pipeline

LOG_PATH = os.path.join(BASE_DIR, "logs", "studio_execution_trace.jsonl")
API_CONFIG_PATH = os.path.join(BASE_DIR, "agent_config.json")


def _rgb_to_data_url(img_rgb: np.ndarray, quality: int = 92) -> str:
    """将 RGB uint8 编码为高清 JPEG Data URL，确保画布毫秒级刷新。"""
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _mask_to_rgba_overlay_url(mask_u8: Optional[np.ndarray]) -> str:
    """将二值划痕掩膜编码为透明底红色半透明 PNG Data URL，供前端叠加显示。"""
    if mask_u8 is None or not np.any(mask_u8 > 0):
        return ""
    h, w = mask_u8.shape[:2]
    bgra = np.zeros((h, w, 4), dtype=np.uint8)
    m = mask_u8 > 0
    bgra[m, 0] = 58   # B
    bgra[m, 1] = 69   # G
    bgra[m, 2] = 255  # R
    bgra[m, 3] = 175  # A
    ok, buf = cv2.imencode(".png", bgra)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _decode_data_url_to_mask(data_url: str, target_h: int, target_w: int) -> Optional[np.ndarray]:
    """将前端画笔导出的透明 PNG Data URL 解码为二值 uint8 掩膜。"""
    if not data_url or "," not in data_url:
        return None
    raw = base64.b64decode(data_url.split(",", 1)[1])
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3 and img.shape[2] == 4:
        mask = (img[:, :, 3] > 20).astype(np.uint8) * 255
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        mask = (gray > 20).astype(np.uint8) * 255
    if mask.shape[:2] != (target_h, target_w):
        mask = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
    return mask


def _decode_data_url_to_rgb(data_url: str, max_side: int = 960) -> np.ndarray:
    raw = base64.b64decode(data_url.split(",", 1)[1])
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("无法解析拖入的图像文件")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = max_side / float(max(h, w))
    if scale < 1.0:
        rgb = cv2.resize(rgb, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return rgb


class StudioApi:
    """暴露给 WebView2 前端的 Python 原生能力桥接层。"""

    def __init__(self):
        self._window = None
        self._img_input: Optional[np.ndarray] = None
        self._img_ref: Optional[np.ndarray] = None
        self._psf_hint: Optional[np.ndarray] = None
        self._preset_cfg: Dict[str, Any] = dict(DEFAULT_CONFIG)
        self._last_result: Optional[Dict[str, Any]] = None
        self._origin_label: str = ""
        self._api_cfg: AgentApiConfig = load_api_config(API_CONFIG_PATH)
        self._lock = threading.Lock()

    def get_agent_config(self) -> Dict[str, Any]:
        """返回当前通用推理大模型 / 可选局部重绘 / 可选 VLM 配置状态（脱敏展示）。"""
        self._api_cfg = load_api_config(API_CONFIG_PATH)
        raw_key = self._api_cfg.api_key or os.environ.get("LLM_API_KEY", "") or os.environ.get("DEEPSEEK_API_KEY", "") or os.environ.get("OPENAI_API_KEY", "")
        raw_key = raw_key.strip()
        masked = (raw_key[:6] + "****" + raw_key[-4:]) if len(raw_key) > 12 else ("已配置" if raw_key else "")
        raw_inp = self._api_cfg.resolved_inpaint_key()
        masked_inp = (raw_inp[:6] + "****" + raw_inp[-4:]) if len(raw_inp) > 12 else ("已配置" if raw_inp else "")
        return {
            "llm_provider": self._api_cfg.llm_provider or "deepseek",
            "provider_label": self._api_cfg.provider_display_name(),
            "has_llm": self._api_cfg.has_llm(),
            "has_deepseek": self._api_cfg.has_llm(),
            "is_local_llm": self._api_cfg.is_local_endpoint(),
            "api_key_masked": masked,
            "base_url": self._api_cfg.base_url,
            "model": self._api_cfg.model,
            "llm_presets": LLM_PROVIDER_PRESETS,
            "has_vlm": self._api_cfg.has_vlm(),
            "vlm_display_label": self._api_cfg.vlm_display_label(),
            "vlm_base_url": self._api_cfg.vlm_base_url,
            "vlm_model": self._api_cfg.vlm_model,
            "enable_local_ai_inpaint": bool(self._api_cfg.enable_local_ai_inpaint),
            "has_local_inpaint": self._api_cfg.has_local_inpaint(),
            "inpaint_api_provider": self._api_cfg.inpaint_api_provider or "openai_compat",
            "inpaint_key_masked": masked_inp,
            "inpaint_base_url": self._api_cfg.inpaint_base_url or "https://api.openai.com/v1",
            "inpaint_model": self._api_cfg.inpaint_model or "gpt-image-1",
            "inpaint_presets": INPAINT_PROVIDER_PRESETS,
        }

    def save_agent_config(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """保存用户在界面填写的通用多模型推理与可选 Stage 7 局部重绘 API 配置。"""
        cfg = load_api_config(API_CONFIG_PATH)
        if payload.get("llm_provider"):
            cfg.llm_provider = str(payload.get("llm_provider")).strip()
        new_key = str(payload.get("api_key", "")).strip()
        if new_key and "****" not in new_key:
            cfg.api_key = new_key
        elif payload.get("clear_key"):
            cfg.api_key = ""
        if "base_url" in payload:
            cfg.base_url = str(payload.get("base_url") or "").strip()
        if "model" in payload:
            cfg.model = str(payload.get("model") or "").strip()

        vlm_key = str(payload.get("vlm_api_key", "")).strip()
        if vlm_key and "****" not in vlm_key:
            cfg.vlm_api_key = vlm_key
        if "vlm_base_url" in payload:
            cfg.vlm_base_url = str(payload.get("vlm_base_url", "")).strip()
        if "vlm_model" in payload:
            cfg.vlm_model = str(payload.get("vlm_model", "")).strip()

        if "enable_local_ai_inpaint" in payload:
            cfg.enable_local_ai_inpaint = bool(payload.get("enable_local_ai_inpaint"))
        if payload.get("inpaint_api_provider"):
            cfg.inpaint_api_provider = str(payload.get("inpaint_api_provider")).strip()
        inp_key = str(payload.get("inpaint_api_key", "")).strip()
        if inp_key and "****" not in inp_key:
            cfg.inpaint_api_key = inp_key
        elif payload.get("clear_inpaint_key"):
            cfg.inpaint_api_key = ""
        if "inpaint_base_url" in payload:
            cfg.inpaint_base_url = str(payload.get("inpaint_base_url") or "").strip()
        if "inpaint_model" in payload:
            cfg.inpaint_model = str(payload.get("inpaint_model") or "").strip()

        save_api_config(API_CONFIG_PATH, cfg)
        self._api_cfg = cfg
        return {"status": "success", "config": self.get_agent_config()}

    def test_agent_connection(self, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """测试当前配置推理大模型的连通性与 JSON 输出能力，并顺带自动抓取可用模型列表。"""
        if payload:
            self.save_agent_config(payload)
        client = UniversalAgentClient(self._api_cfg)
        res = client.test_connection()
        if res.get("status") == "success":
            mf = client.fetch_available_models()
            if mf.get("status") == "success" and mf.get("models"):
                res["detected_models"] = mf["models"]
        return res

    def fetch_llm_models(self, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """从当前 OpenAI 兼容端点动态拉取可用模型列表（支持 DeepSeek / 百炼 / SiliconFlow / Ollama 等）。"""
        if payload:
            self.save_agent_config(payload)
        client = UniversalAgentClient(self._api_cfg)
        return client.fetch_available_models()

    def test_local_inpaint_api(self, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """测试可选 Stage 7 局部重绘图像编辑 API 连通性，并顺带自动探测可用模型列表。"""
        if payload:
            self.save_agent_config(payload)
        res = test_local_inpaint_connection(self._api_cfg)
        if res.get("status") == "success":
            mf = fetch_available_inpaint_models(self._api_cfg)
            if mf.get("models"):
                res["detected_models"] = mf["models"]
                res["recommended_model"] = mf.get("recommended", "")
        return res

    def fetch_inpaint_models(self, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """自动抓取当前图像编辑接口可用的生图/局部重绘模型列表。"""
        if payload:
            self.save_agent_config(payload)
        return fetch_available_inpaint_models(self._api_cfg)

    def run_local_ai_refine(self, user_hint: str = "", manual_mask_data_url: str = "") -> Dict[str, Any]:
        """
        对当前已修复图像执行可选 Stage 7（局部掩膜 AI 语义精修）：
          - 若用户用画笔涂抹了局部区域，则精准重绘手涂区；
          - 否则自动锁定多线划痕交叉高损核心区，严格保留非掩膜区纯传统像素。
        """
        with self._lock:
            if self._img_input is None or self._last_result is None:
                return {"status": "error", "message": "请先加载图像并完成前 6 阶段基础修复"}
            self._api_cfg = load_api_config(API_CONFIG_PATH)
            if not self._api_cfg.has_local_inpaint():
                return {"status": "error", "message": "尚未配置局部重绘视觉模型 API，请先点击「API 设置」填写图像编辑接口 Key"}

            curr_img = self._last_result["final_image"]
            h, w = curr_img.shape[:2]
            m_manual = _decode_data_url_to_mask(manual_mask_data_url, h, w)
            use_manual = m_manual is not None and np.any(m_manual > 0)
            target_mask = m_manual if use_manual else self._last_result.get("scratch_mask_used")
            if target_mask is None or not np.any(target_mask > 0):
                return {"status": "error", "message": "当前未检测到划痕掩膜，请切换到「并排」视图使用「画笔涂抹」圈选需要 AI 精修的局部区域"}

            try:
                s7 = run_local_ai_inpaint(
                    img_rgb=curr_img,
                    damage_mask=target_mask,
                    api_cfg=self._api_cfg,
                    user_hint=user_hint,
                    manual_mode=use_manual,
                    log_path=LOG_PATH,
                )
            except Exception as exc:
                return {"status": "error", "message": str(exc)}

            new_metrics = evaluate_image(s7.image, self._img_ref)
            area_pct = s7.params_used.get("edited_area_pct", 0.0)
            new_ckpt = {
                "stage": "7_LocalAI",
                "label": f"S7: 局部AI精修({area_pct}%)",
                "note": f"{s7.params_used.get('model')} · {'手涂区' if use_manual else '自动交叉区'}",
                "elapsed_ms": s7.elapsed_ms,
                "metrics": new_metrics,
                "image": s7.image.copy(),
            }
            ckpts = list(self._last_result.get("checkpoints", []))
            ckpts.append(new_ckpt)
            self._last_result["final_image"] = s7.image.copy()
            self._last_result["checkpoints"] = ckpts
            logs = list(self._last_result.get("tool_logs", []))
            logs.append(s7.to_log_dict())
            self._last_result["tool_logs"] = logs

            ckpts_out = []
            for c in ckpts:
                ckpts_out.append({
                    "stage": c["stage"],
                    "label": c["label"],
                    "note": c["note"],
                    "elapsed_ms": c["elapsed_ms"],
                    "metrics": c["metrics"],
                    "image_url": _rgb_to_data_url(c["image"]),
                })

            return _json_safe({
                "status": "success",
                "width": int(w),
                "height": int(h),
                "origin_label": self._origin_label,
                "orig_url": _rgb_to_data_url(self._img_input),
                "final_url": ckpts_out[-1]["image_url"],
                "mask_overlay_url": _mask_to_rgba_overlay_url(target_mask),
                "checkpoints": ckpts_out,
                "best_ckpt_idx": len(ckpts_out) - 1,
                "total_elapsed_ms": s7.elapsed_ms,
                "diagnosis_initial": self._last_result.get("diagnosis_initial"),
                "tool_logs": logs,
                "mcp_tools": [s["name"] for s in MCP_TOOL_SCHEMAS],
                "edited_area_pct": area_pct,
                "prompt_used": s7.extra.get("prompt_used", ""),
                "rois": s7.extra.get("rois", []),
            })

    def run_agent_workflow(self, instruction: str, prompt_group: str = "group_c",
                           max_rounds: int = 2) -> Dict[str, Any]:
        """运行 4-Agent（DeepSeek + RAG + 反思回滚）自主修复工作流并返回画布与时间轴数据。"""
        with self._lock:
            if self._img_input is None:
                return {"status": "error", "message": "请先载入或导入旧照片"}
            self._api_cfg = load_api_config(API_CONFIG_PATH)
            wf_dir = os.path.join(BASE_DIR, "logs", "agent_runs")
            wf = OldPhotoAgentWorkflow(self._api_cfg, work_dir=wf_dir)
            try:
                res = wf.run(
                    user_instruction=instruction or "全面清晰修复这张受损老照片，去除划痕噪点和泛黄，不要涂抹细节",
                    image_rgb=self._img_input,
                    reference_rgb=self._img_ref,
                    psf_hint=self._psf_hint,
                    prompt_group=prompt_group,
                    max_rounds=int(max_rounds),
                )
            except Exception as exc:
                return {"status": "error", "message": f"Agent 执行出错: {exc}"}

            self._last_result = {
                "final_image": res["final_image"],
                "scratch_mask_used": res["scratch_mask_used"],
                "config_used": self._preset_cfg,
                "checkpoints": res["checkpoints"],
                "diagnosis_initial": res["diagnosis_initial"],
                "tool_logs": res["tool_logs"],
            }
            ckpts_out = []
            for c in res["checkpoints"]:
                ckpts_out.append({
                    "stage": c["stage"],
                    "label": c["label"],
                    "note": c["note"],
                    "elapsed_ms": c["elapsed_ms"],
                    "metrics": c["metrics"],
                    "image_url": _rgb_to_data_url(c["image"]),
                })
            # 找到最优状态的下标用于默认展示
            best_idx = len(ckpts_out) - 1
            for i, c in enumerate(ckpts_out):
                if c["stage"] == res["best_state_id"]:
                    best_idx = i
                    break

            h, w = self._img_input.shape[:2]
            return _json_safe({
                "status": "success",
                "width": int(w),
                "height": int(h),
                "origin_label": self._origin_label,
                "orig_url": _rgb_to_data_url(self._img_input),
                "final_url": ckpts_out[best_idx]["image_url"],
                "mask_overlay_url": _mask_to_rgba_overlay_url(res["scratch_mask_used"]),
                "checkpoints": ckpts_out,
                "best_ckpt_idx": best_idx,
                "total_elapsed_ms": res["total_elapsed_ms"],
                "diagnosis_initial": res["diagnosis_initial"],
                "tool_logs": res["tool_logs"],
                "mcp_tools": [s["name"] for s in MCP_TOOL_SCHEMAS],
                "agent_mode": res["mode"],
                "agent_provider": res.get("provider", ""),
                "agent_model": res.get("model", ""),
                "agent_vlm": res.get("vlm_label", ""),
                "agent_summary": res["summary"],
                "agent_timeline": res["timeline"],
                "agent_rounds": len(res["rounds"]),
                "llm_usage": res["llm_usage"],
                "report_path": res["report_path"],
            })

    def get_catalog(self) -> Dict[str, Any]:
        return {
            "demos": [name for name, _ in list_available_demos()],
            "kinds": list(DAMAGE_KINDS),
            "levels": ["轻度", "中度", "重度"],
        }

    def _run_and_pack(self, cfg: Dict[str, Any], manual_mask: Optional[np.ndarray] = None,
                      preset_cfg: Optional[Dict[str, Any]] = None,
                      reasons: Optional[list] = None) -> Dict[str, Any]:
        assert self._img_input is not None
        res = run_configurable_pipeline(
            degraded_rgb=self._img_input,
            config=cfg,
            manual_mask=manual_mask,
            reference_rgb=self._img_ref,
            psf_hint=self._psf_hint,
            log_path=LOG_PATH,
        )
        self._last_result = res
        ckpts_out = []
        for c in res["checkpoints"]:
            ckpts_out.append({
                "stage": c["stage"],
                "label": c["label"],
                "note": c["note"],
                "elapsed_ms": c["elapsed_ms"],
                "metrics": c["metrics"],
                "image_url": _rgb_to_data_url(c["image"]),
            })
        h, w = self._img_input.shape[:2]
        return {
            "status": "success",
            "width": int(w),
            "height": int(h),
            "origin_label": self._origin_label,
            "orig_url": _rgb_to_data_url(self._img_input),
            "final_url": ckpts_out[-1]["image_url"],
            "mask_overlay_url": _mask_to_rgba_overlay_url(res["scratch_mask_used"]),
            "checkpoints": ckpts_out,
            "total_elapsed_ms": res["total_elapsed_ms"],
            "diagnosis_initial": res["diagnosis_initial"],
            "diagnosis_reasons": reasons or [],
            "tool_logs": res["tool_logs"],
            "mcp_tools": [s["name"] for s in MCP_TOOL_SCHEMAS],
            "preset_config": preset_cfg,
        }

    def load_demo(self, demo_name: str, damage_kind: str, level_cn: str) -> Dict[str, Any]:
        with self._lock:
            case = load_demo_case(demo_name, damage_kind, level_cn, max_side=640)
            self._img_input = case["degraded"]
            self._img_ref = case["reference"]
            self._psf_hint = case["psf_gt"]
            self._preset_cfg = dict(case["preset"])
            self._origin_label = f"{case['name']} · {case['level_cn']}{case['damage_kind']}"
            return self._run_and_pack(self._preset_cfg, manual_mask=None, preset_cfg=self._preset_cfg)

    def apply_pipeline(self, cfg: Dict[str, Any], manual_mask_data_url: str = "") -> Dict[str, Any]:
        with self._lock:
            if self._img_input is None:
                return {"status": "error", "message": "尚未载入图像"}
            h, w = self._img_input.shape[:2]
            m_mask = _decode_data_url_to_mask(manual_mask_data_url, h, w)
            return self._run_and_pack(cfg, manual_mask=m_mask)

    def auto_diagnose_and_run(self) -> Dict[str, Any]:
        with self._lock:
            if self._img_input is None:
                return {"status": "error", "message": "尚未载入图像"}
            rec = recommend_config_from_diagnosis(self._img_input)
            self._preset_cfg = dict(rec["config"])
            return self._run_and_pack(self._preset_cfg, preset_cfg=self._preset_cfg, reasons=rec["reason_lines"])

    def reset_preset(self) -> Dict[str, Any]:
        with self._lock:
            if self._img_input is None:
                return {"status": "error", "message": "尚未载入图像"}
            return self._run_and_pack(self._preset_cfg, preset_cfg=self._preset_cfg)

    def load_dropped_image(self, filename: str, data_url: str) -> Dict[str, Any]:
        with self._lock:
            try:
                self._img_input = _decode_data_url_to_rgb(data_url, max_side=960)
                self._img_ref = None
                self._psf_hint = None
                self._origin_label = filename
                rec = recommend_config_from_diagnosis(self._img_input)
                self._preset_cfg = dict(rec["config"])
                return self._run_and_pack(self._preset_cfg, preset_cfg=self._preset_cfg, reasons=rec["reason_lines"])
            except Exception as exc:
                return {"status": "error", "message": str(exc)}

    def _dialog_type(self, kind: str):
        if hasattr(webview, "FileDialog"):
            return webview.FileDialog.OPEN if kind == "open" else webview.FileDialog.SAVE
        return webview.OPEN_DIALOG if kind == "open" else webview.SAVE_DIALOG

    def open_external_dialog(self) -> Dict[str, Any]:
        if self._window is None:
            return {"status": "error", "message": "窗口未就绪"}
        res = self._window.create_file_dialog(
            self._dialog_type("open"),
            directory=BASE_DIR,
            file_types=("图像文件 (*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff)", "所有文件 (*.*)"),
        )
        if not res:
            return {"status": "cancelled"}
        path = res[0] if isinstance(res, (list, tuple)) else str(res)
        with self._lock:
            try:
                self._img_input = imread_rgb(path, max_side=960)
                self._img_ref = None
                self._psf_hint = None
                self._origin_label = os.path.basename(path)
                rec = recommend_config_from_diagnosis(self._img_input)
                self._preset_cfg = dict(rec["config"])
                return self._run_and_pack(self._preset_cfg, preset_cfg=self._preset_cfg, reasons=rec["reason_lines"])
            except Exception as exc:
                return {"status": "error", "message": str(exc)}

    def open_reference_dialog(self) -> Dict[str, Any]:
        if self._window is None or self._img_input is None:
            return {"status": "error", "message": "请先导入受损图像"}
        res = self._window.create_file_dialog(
            self._dialog_type("open"),
            directory=BASE_DIR,
            file_types=("图像文件 (*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff)",),
        )
        if not res:
            return {"status": "cancelled"}
        path = res[0] if isinstance(res, (list, tuple)) else str(res)
        with self._lock:
            ref = imread_rgb(path)
            if ref.shape[:2] != self._img_input.shape[:2]:
                ref = cv2.resize(ref, (self._img_input.shape[1], self._img_input.shape[0]), interpolation=cv2.INTER_AREA)
            self._img_ref = ref
            cfg = self._last_result["config_used"] if self._last_result else self._preset_cfg
            return self._run_and_pack(cfg)

    def save_result_dialog(self) -> Dict[str, Any]:
        if self._window is None or self._last_result is None:
            return {"status": "error", "message": "暂无可保存的结果"}
        res = self._window.create_file_dialog(
            self._dialog_type("save"),
            directory=BASE_DIR,
            save_filename="修复结果.png",
            file_types=("PNG 无损图像 (*.png)",),
        )
        if not res:
            return {"status": "cancelled"}
        path = res[0] if isinstance(res, (list, tuple)) else str(res)
        if not path.lower().endswith(".png"):
            path += ".png"
        imwrite_rgb(path, self._last_result["final_image"])
        return {"status": "success", "path": path}

    def save_compare_dialog(self) -> Dict[str, Any]:
        if self._window is None or self._last_result is None or self._img_input is None:
            return {"status": "error", "message": "暂无可导出的对比图"}
        res = self._window.create_file_dialog(
            self._dialog_type("save"),
            directory=BASE_DIR,
            save_filename="修复前后对比.png",
            file_types=("PNG 无损图像 (*.png)",),
        )
        if not res:
            return {"status": "cancelled"}
        path = res[0] if isinstance(res, (list, tuple)) else str(res)
        if not path.lower().endswith(".png"):
            path += ".png"
        sep = np.full((self._img_input.shape[0], 10, 3), 240, dtype=np.uint8)
        combo = np.concatenate([self._img_input, sep, self._last_result["final_image"]], axis=1)
        imwrite_rgb(path, combo)
        return {"status": "success", "path": path}


def _grab_window_screenshot(title_substring: str, out_path: str) -> bool:
    """使用 Win32 API 精准截取指定标题桌面窗口（供 --self-test 视觉验收使用）。"""
    import ctypes
    from ctypes import wintypes
    from PIL import ImageGrab

    user32 = ctypes.windll.user32
    found_hwnd = [None]

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
    def enum_cb(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            if n > 0:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                if title_substring in buf.value:
                    found_hwnd[0] = hwnd
                    return False
        return True

    user32.EnumWindows(enum_cb, 0)
    hwnd = found_hwnd[0]
    if not hwnd:
        return False
    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    img = ImageGrab.grab(bbox=(rect.left, rect.top, rect.right, rect.bottom))
    img.save(out_path)
    return True


def main():
    api = StudioApi()
    index_html = os.path.join(RESOURCE_DIR, "web_ui", "index.html")
    win = webview.create_window(
        title="旧照片复原工作台",
        url=index_html,
        js_api=api,
        width=1380,
        height=840,
        min_size=(1060, 680),
        background_color="#F5F6F8",
    )
    api._window = win

    def on_started():
        if "--self-test" not in sys.argv:
            return
        try:
            idx = sys.argv.index("--self-test")
            out_png = sys.argv[idx + 1] if idx + 1 < len(sys.argv) else os.path.join(BASE_DIR, "v3_light.png")
            out_agent = out_png.replace(".png", "_agent.png")
            print("url:", win.get_current_url(), flush=True)
            for _ in range(60):
                if api._last_result is not None:
                    break
                time.sleep(0.25)
            time.sleep(0.8)
            ok1 = _grab_window_screenshot("旧照片复原工作台", out_png)
            print("saved main:", ok1, out_png, flush=True)
            # 切换至 Agent 助手并运行一次完整 4-Agent 反思闭环截图
            win.evaluate_js("document.getElementById('tabAgentMode').click(); document.getElementById('btnRunAgent').click();")
            time.sleep(5.5)
            ok2 = _grab_window_screenshot("旧照片复原工作台", out_agent)
            print("saved agent:", ok2, out_agent, flush=True)
        except Exception:
            import traceback
            traceback.print_exc()
        finally:
            win.destroy()

    icon_ico = os.path.join(RESOURCE_DIR, "assets", "app_icon.ico")
    start_kwargs = {"gui": "edgechromium", "http_server": True, "debug": False}
    if os.path.exists(icon_ico):
        start_kwargs["icon"] = icon_ico
    try:
        webview.start(on_started, **start_kwargs)
    except TypeError:
        start_kwargs.pop("icon", None)
        webview.start(on_started, **start_kwargs)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        err_log = os.path.join(BASE_DIR, "logs", "startup_error.log")
        os.makedirs(os.path.dirname(err_log), exist_ok=True)
        with open(err_log, "w", encoding="utf-8") as f:
            traceback.print_exc(file=f)
        raise
