# -*- coding: utf-8 -*-
"""
core_algorithms/base.py
=======================
第一阶段纯传统算法与第二阶段 AI Agent 工具层的统一接口契约（Agent-Ready Schema）。
所有传统算法均以纯函数形式封装，统一记录算法名、参数、耗时与评价指标，
便于后续直接通过 MCP Server / Function Calling 暴露给多智能体系统。
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, Optional, Tuple

import cv2
import numpy as np


@dataclass
class ToolResult:
    """标准化工具执行返回结构体（兼容后续 Agent MCP Tool 输出）。"""
    status: str
    tool_name: str
    params_used: Dict[str, Any]
    elapsed_ms: float
    image: Optional[np.ndarray] = field(default=None, repr=False)
    mask: Optional[np.ndarray] = field(default=None, repr=False)
    input_path: str = ""
    output_path: str = ""
    metrics: Dict[str, float] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)
    warning: str = ""

    def to_log_dict(self) -> Dict[str, Any]:
        """导出可 JSON 序列化的执行日志（自动剔除大图像矩阵并转换 ndarray）。"""
        d = asdict(self)
        d.pop("image", None)
        d.pop("mask", None)
        return _json_safe(d)


def imread_rgb(path: str, max_side: Optional[int] = None) -> np.ndarray:
    """支持中文路径读取 RGB uint8 图像，可选按长边等比缩放。"""
    data = np.fromfile(path, dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"无法读取图像文件: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if max_side is not None:
        h, w = rgb.shape[:2]
        scale = max_side / float(max(h, w))
        if scale < 1.0:
            rgb = cv2.resize(rgb, (int(round(w * scale)), int(round(h * scale))),
                             interpolation=cv2.INTER_AREA)
    return rgb


def imwrite_rgb(path: str, img_rgb: np.ndarray) -> str:
    """支持中文路径保存 RGB uint8 图像。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    img_u8 = ensure_uint8(img_rgb)
    bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, bgr)
    if not ok:
        raise IOError(f"图像编码失败: {path}")
    buf.tofile(path)
    return path


def ensure_uint8(img: np.ndarray) -> np.ndarray:
    """将浮点或整型图像安全裁剪转换到 [0, 255] uint8。"""
    if img.dtype == np.uint8:
        return img
    if np.issubdtype(img.dtype, np.floating):
        if img.max() <= 1.5 and img.min() >= -0.5:
            return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
        return np.clip(np.round(img), 0, 255).astype(np.uint8)
    return np.clip(img, 0, 255).astype(np.uint8)


def _json_safe(obj: Any) -> Any:
    """将 numpy 数组和标量安全转换为可 JSON 序列化的结构。"""
    if isinstance(obj, np.ndarray):
        return f"<ndarray shape={list(obj.shape)} dtype={obj.dtype}>"
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def append_execution_log(log_path: str, result: ToolResult) -> None:
    """将工具调用记录追加写入 JSONL 轨迹文件，用于性能统计及后续 Agent 反思审计。"""
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    record = _json_safe(result.to_log_dict())
    record["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def timed_tool(tool_name: str, func: Callable[..., Tuple[np.ndarray, Dict[str, Any]]],
               img: np.ndarray, params: Dict[str, Any],
               log_path: Optional[str] = None) -> ToolResult:
    """通用计时封装器，为任意传统算法提供一致的 ToolResult 接口。"""
    t0 = time.perf_counter()
    out_img, extra = func(img, **params)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    res = ToolResult(
        status="success",
        tool_name=tool_name,
        params_used=params,
        elapsed_ms=round(elapsed_ms, 2),
        image=ensure_uint8(out_img),
        extra=extra,
    )
    if log_path:
        append_execution_log(log_path, res)
    return res
