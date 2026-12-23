# -*- coding: utf-8 -*-
"""
agent_workflow/llm_client.py
============================
通用多模型 OpenAI 兼容推理客户端（支持 DeepSeek / 通义千问 / 智谱 GLM / Kimi / 豆包 /
SiliconFlow / OpenAI / Gemini / 本地 Ollama & vLLM / 任意兼容中转站）+ 可选多模态理解模型（VLM）
+ 可选 Stage 7 局部掩膜 AI 语义精修配置。
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


LLM_PROVIDER_PRESETS: Dict[str, Dict[str, Any]] = {
    "deepseek": {
        "label": "DeepSeek (深度求索)",
        "short_label": "DeepSeek",
        "base_url": "https://api.deepseek.com",
        "default_model": "deepseek-chat",
        "models": ["deepseek-chat", "deepseek-reasoner"],
        "requires_key": True,
    },
    "qwen": {
        "label": "阿里云百炼 / 通义千问 (Qwen)",
        "short_label": "通义千问",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "default_model": "qwen-plus",
        "models": ["qwen-plus", "qwen-max", "qwen-turbo", "qwen3-235b-a22b", "qwq-plus"],
        "requires_key": True,
    },
    "zhipu": {
        "label": "智谱清言 (GLM)",
        "short_label": "智谱 GLM",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "default_model": "glm-4-plus",
        "models": ["glm-4-plus", "glm-4-flash", "glm-4.5", "glm-4-air"],
        "requires_key": True,
    },
    "moonshot": {
        "label": "Moonshot / Kimi",
        "short_label": "Kimi",
        "base_url": "https://api.moonshot.cn/v1",
        "default_model": "kimi-k2-0711-preview",
        "models": ["kimi-k2-0711-preview", "moonshot-v1-8k", "moonshot-v1-32k"],
        "requires_key": True,
    },
    "doubao": {
        "label": "火山引擎 / 豆包 (Ark)",
        "short_label": "豆包 Ark",
        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "default_model": "doubao-seed-1-6-250615",
        "models": ["doubao-seed-1-6-250615", "doubao-1-5-pro-32k-250115", "doubao-1-5-lite-32k-250115"],
        "requires_key": True,
    },
    "siliconflow": {
        "label": "SiliconFlow 硅基流动",
        "short_label": "SiliconFlow",
        "base_url": "https://api.siliconflow.cn/v1",
        "default_model": "deepseek-ai/DeepSeek-V3",
        "models": ["deepseek-ai/DeepSeek-V3", "deepseek-ai/DeepSeek-R1", "Qwen/Qwen2.5-72B-Instruct"],
        "requires_key": True,
    },
    "openai": {
        "label": "OpenAI / 通用兼容中转站",
        "short_label": "OpenAI 兼容",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "models": ["gpt-4o-mini", "gpt-4o", "o3-mini", "gpt-4.1-mini"],
        "requires_key": True,
    },
    "gemini": {
        "label": "Google Gemini (OpenAI 兼容)",
        "short_label": "Gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "default_model": "gemini-2.5-flash",
        "models": ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"],
        "requires_key": True,
    },
    "ollama": {
        "label": "本地 Ollama / vLLM (免 Key 离线)",
        "short_label": "本地 Ollama",
        "base_url": "http://127.0.0.1:11434/v1",
        "default_model": "qwen2.5:14b",
        "models": ["qwen2.5:14b", "qwen2.5:7b", "deepseek-r1:14b", "llama3.1:8b"],
        "requires_key": False,
    },
    "custom": {
        "label": "自定义 OpenAI 兼容接口",
        "short_label": "自定义模型",
        "base_url": "",
        "default_model": "",
        "models": [],
        "requires_key": True,
    },
}


@dataclass
class AgentApiConfig:
    llm_provider: str = "deepseek"
    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    temperature: float = 0.2
    # 可选多模态视觉理解模型（非生成模型！不填则使用推理模型 + 传统定量伪影巡检器）
    vlm_api_key: str = ""
    vlm_base_url: str = ""
    vlm_model: str = ""
    # 可选 Stage 7：局部掩膜 AI 语义精修（默认关闭！仅在极端五官/交叉破损时按需启用，仅重绘受损局部）
    enable_local_ai_inpaint: bool = False
    inpaint_api_provider: str = "openai_compat"
    inpaint_api_key: str = ""
    inpaint_base_url: str = "https://api.openai.com/v1"
    inpaint_model: str = "gpt-image-1"

    def is_local_endpoint(self) -> bool:
        url_l = (self.base_url or "").lower()
        return self.llm_provider == "ollama" or "127.0.0.1" in url_l or "localhost" in url_l

    def resolved_api_key(self) -> str:
        raw = (
            self.api_key
            or os.environ.get("LLM_API_KEY", "")
            or os.environ.get("DEEPSEEK_API_KEY", "")
            or os.environ.get("OPENAI_API_KEY", "")
        ).strip()
        if not raw and self.is_local_endpoint():
            return "ollama"
        return raw

    def has_llm(self) -> bool:
        if not (self.base_url or "").strip() or not (self.model or "").strip():
            return False
        if self.is_local_endpoint():
            return True
        return bool(self.resolved_api_key())

    def has_deepseek(self) -> bool:
        """保留向后兼容别名，等价于 has_llm()。"""
        return self.has_llm()

    def provider_display_name(self) -> str:
        preset = LLM_PROVIDER_PRESETS.get(self.llm_provider or "deepseek")
        if preset:
            return str(preset["short_label"])
        return "通用大模型"

    def resolved_vlm_credentials(self) -> Tuple[str, str, str, str]:
        """
        自动解析可用的多模态视觉理解模型 (key, base_url, model, source_tag)：
          1. 优先使用第 3 栏用户显式填写的 VLM 配置；
          2. 其次若第 1 栏推理模型本身具备原生视觉能力（如 qwen-vl / gpt-4o / gemini-2.5 / glm-4v），直接复用；
          3. 再次若第 1 栏或第 2 栏配置了阿里云百炼 Key，自动复用同一 Key 启用百炼 qwen-vl-plus 看图，无需重复配置！
        """
        if self.vlm_api_key.strip() and self.vlm_base_url.strip() and self.vlm_model.strip():
            return (
                self.vlm_api_key.strip(),
                self.vlm_base_url.strip(),
                self.vlm_model.strip(),
                "自定义 VLM",
            )
        if self.has_llm() and _is_vision_model(self.model):
            return (
                self.resolved_api_key(),
                self.base_url.strip(),
                self.model.strip(),
                "主模型原生视觉",
            )
        # 自动复用阿里云百炼 Key（来自第 1 栏通义千问或第 2 栏百炼局部重绘）
        if (self.llm_provider == "qwen" or "dashscope.aliyuncs.com" in (self.base_url or "")) and self.resolved_api_key():
            return (
                self.resolved_api_key(),
                "https://dashscope.aliyuncs.com/compatible-mode/v1",
                "qwen-vl-plus",
                "百炼自动视觉",
            )
        if (self.inpaint_api_provider == "dashscope" or "dashscope.aliyuncs.com" in (self.inpaint_base_url or "")) and self.resolved_inpaint_key():
            return (
                self.resolved_inpaint_key(),
                "https://dashscope.aliyuncs.com/compatible-mode/v1",
                "qwen-vl-plus",
                "百炼自动视觉",
            )
        return ("", "", "", "")

    def has_vlm(self) -> bool:
        key, url, model, _ = self.resolved_vlm_credentials()
        return bool(key and url and model)

    def vlm_display_label(self) -> str:
        _, _, model, src = self.resolved_vlm_credentials()
        return f"{model} ({src})" if model else ""

    def resolved_inpaint_key(self) -> str:
        return (self.inpaint_api_key or os.environ.get("IMAGE_EDIT_API_KEY", "")).strip()

    def has_local_inpaint(self) -> bool:
        return bool(self.resolved_inpaint_key() and self.inpaint_base_url.strip() and self.inpaint_model.strip())


def load_api_config(config_path: str) -> AgentApiConfig:
    cfg = AgentApiConfig()
    if os.path.exists(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for k in asdict(cfg).keys():
                if k in data and data[k] is not None:
                    setattr(cfg, k, data[k])
        except Exception:
            pass
    return cfg


def save_api_config(config_path: str, cfg: AgentApiConfig) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(config_path)), exist_ok=True)
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)


def extract_json_object(text: str) -> Dict[str, Any]:
    """从任意大模型返回文本中鲁棒提取合法 JSON 对象（兼容 <think> 思考块与 ```json 围栏）。"""
    if not text:
        raise ValueError("模型返回为空")
    # 剥离 DeepSeek-R1 / QwQ / Qwen3-Thinking 等推理模型的思考过程标签
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.S)
    if fence:
        cleaned = fence.group(1)
    else:
        m = re.search(r"\{.*\}", cleaned, flags=re.S)
        if m:
            cleaned = m.group(0)
    return json.loads(cleaned)


def _is_reasoning_model(model_name: str) -> bool:
    m = (model_name or "").lower()
    return any(tok in m for tok in ("reasoner", "deepseek-r1", "-r1", "qwq", "o1-", "o3-", "o4-", "o1", "o3", "thinking"))


def _is_vision_model(model_name: str) -> bool:
    m = (model_name or "").lower()
    return any(tok in m for tok in (
        "vl", "gpt-4o", "gpt-4.1", "gemini-2", "gemini-1.5", "glm-4v",
        "claude-3", "pixtral", "llava", "internvl", "vision", "omni",
    ))


class UniversalAgentClient:
    """通用 OpenAI 兼容多模型推理 + 可选 VLM 视觉理解 + Token/耗时统计客户端。"""

    def __init__(self, cfg: AgentApiConfig):
        self.cfg = cfg
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.call_count = 0
        self._client = None
        self._vlm_client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            key = self.cfg.resolved_api_key()
            base_url = (self.cfg.base_url or "").strip()
            if not base_url:
                raise RuntimeError("尚未填写推理大模型接口地址 (Base URL)。")
            if not key:
                raise RuntimeError("尚未配置推理大模型 API Key，请先在「API 设置」中填写（或切换至本地 Ollama）。")
            self._client = OpenAI(api_key=key, base_url=base_url, timeout=90.0)
        return self._client

    def _get_vlm_client(self):
        if self._vlm_client is None and self.cfg.has_vlm():
            from openai import OpenAI
            key, url, _, _ = self.cfg.resolved_vlm_credentials()
            self._vlm_client = OpenAI(
                api_key=key,
                base_url=url,
                timeout=60.0,
            )
        return self._vlm_client

    def chat_json(self, system_prompt: str, user_prompt: str, max_retries: int = 2) -> Tuple[Dict[str, Any], float]:
        """调用任意 OpenAI 兼容推理模型并保证返回解析后的 JSON 字典与耗时（ms）。"""
        client = self._get_client()
        model = (self.cfg.model or "").strip() or "deepseek-chat"
        use_strict_json = not _is_reasoning_model(model)
        use_temperature = not _is_reasoning_model(model)

        last_err: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            t0 = time.perf_counter()
            try:
                kwargs: Dict[str, Any] = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                if use_temperature:
                    kwargs["temperature"] = float(self.cfg.temperature)
                if use_strict_json:
                    kwargs["response_format"] = {"type": "json_object"}
                resp = client.chat.completions.create(**kwargs)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                self.call_count += 1
                if getattr(resp, "usage", None):
                    self.total_prompt_tokens += int(resp.usage.prompt_tokens or 0)
                    self.total_completion_tokens += int(resp.usage.completion_tokens or 0)
                content = resp.choices[0].message.content or ""
                parsed = extract_json_object(content)
                return parsed, elapsed_ms
            except Exception as exc:
                last_err = exc
                err_l = str(exc).lower()
                # 部分模型/中转站/本地引擎不支持 response_format 或 temperature，自动降级重试
                if use_strict_json and ("response_format" in err_l or "json_object" in err_l or "400" in err_l):
                    use_strict_json = False
                if use_temperature and "temperature" in err_l:
                    use_temperature = False
                if attempt < max_retries:
                    time.sleep(0.6)
        raise RuntimeError(f"{self.cfg.provider_display_name()} ({model}) 调用失败: {last_err}")

    def describe_image_with_vlm(self, img_rgb: np.ndarray, prompt: str, max_side: int = 768) -> Optional[str]:
        """多模态视觉看图观察（支持显式 VLM、原生视觉主模型，或自动复用百炼 Key 调用 qwen-vl-plus）。"""
        if not self.cfg.has_vlm():
            return None
        try:
            _, _, vlm_model, _ = self.cfg.resolved_vlm_credentials()
            client = self._get_vlm_client()
            h, w = img_rgb.shape[:2]
            scale = float(max_side) / float(max(h, w))
            small = cv2.resize(img_rgb, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else img_rgb
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if not ok:
                return None
            b64 = base64.b64encode(buf.tobytes()).decode("ascii")
            resp = client.chat.completions.create(
                model=vlm_model,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }],
                max_tokens=360,
                temperature=0.1,
            )
            self.call_count += 1
            if getattr(resp, "usage", None):
                self.total_prompt_tokens += int(resp.usage.prompt_tokens or 0)
                self.total_completion_tokens += int(resp.usage.completion_tokens or 0)
            return (resp.choices[0].message.content or "").strip()
        except Exception:
            return None

    def compare_images_with_vlm(self, before_rgb: np.ndarray, after_rgb: np.ndarray, prompt: str) -> Optional[str]:
        """将「修复前（左）| 修复后（右）」带明确标注拼成高清对比图交给 VLM 肉眼质检。"""
        if not self.cfg.has_vlm():
            return None
        h, w = before_rgb.shape[:2]
        if after_rgb.shape[:2] != (h, w):
            after_rgb = cv2.resize(after_rgb, (w, h), interpolation=cv2.INTER_AREA)
        sep = np.full((h, 8, 3), 245, dtype=np.uint8)
        combo = np.concatenate([before_rgb, sep, after_rgb], axis=1)
        return self.describe_image_with_vlm(combo, prompt, max_side=960)

    def fetch_available_models(self) -> Dict[str, Any]:
        """尝试从当前 OpenAI 兼容端点自动拉取可用模型列表（`/models`）。"""
        t0 = time.perf_counter()
        try:
            client = self._get_client()
            res = client.models.list()
            ids: List[str] = []
            for item in getattr(res, "data", []) or []:
                mid = getattr(item, "id", None)
                if mid:
                    ids.append(str(mid))
            ids = sorted(set(ids))[:80]
            return {
                "status": "success",
                "models": ids,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
        except Exception as exc:
            return {
                "status": "error",
                "models": [],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "message": str(exc),
            }

    def test_connection(self) -> Dict[str, Any]:
        """测试当前配置推理大模型的密钥、端点与 JSON 输出连通性。"""
        t0 = time.perf_counter()
        try:
            data, ms = self.chat_json(
                "你是连通性测试助手，请仅返回合法 JSON: {\"ok\": true, \"message\": \"连接成功\"}",
                "请确认服务可用。",
                max_retries=1,
            )
            return {
                "status": "success",
                "provider": self.cfg.provider_display_name(),
                "model": self.cfg.model,
                "elapsed_ms": ms,
                "reply": data,
            }
        except Exception as exc:
            return {
                "status": "error",
                "provider": self.cfg.provider_display_name(),
                "model": self.cfg.model,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "message": str(exc),
            }


# 保留向后兼容类名别名
DeepSeekAgentClient = UniversalAgentClient
