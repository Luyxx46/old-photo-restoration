# -*- coding: utf-8 -*-
"""
core_algorithms/demo_loader.py
==============================
统一内置样例库与退化加载器：
  - 完整保留原软件 4 张经典标准样图（海岸灯塔、彩椒、摄影师、城市街景）
  - 扩充 2 张高清彩色人像与自然植物场景，支持 5 类损伤 × 3 种程度（轻/中/重）
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .base import imread_rgb
from .degradation import (
    add_blur,
    add_noise,
    add_scratches,
    add_yellowing_fading,
    synthesize_composite_old_photo,
)


def _get_resource_root() -> str:
    """兼容开发源码运行与 PyInstaller 打包后的冻结资源目录。"""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return str(sys._MEIPASS)
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


BASE_DIR = _get_resource_root()
BUNDLED_DEMO_DIR = os.path.join(BASE_DIR, "assets", "demos")

DEMO_CATALOG: List[Tuple[str, List[str]]] = [
    ("海岸灯塔", [os.path.join(BUNDLED_DEMO_DIR, "01_海岸灯塔.png")]),
    ("彩椒", [os.path.join(BUNDLED_DEMO_DIR, "02_彩椒.png")]),
    ("摄影师", [os.path.join(BUNDLED_DEMO_DIR, "03_摄影师.png")]),
    ("城市街景", [os.path.join(BUNDLED_DEMO_DIR, "04_城市街景.png")]),
    ("高清人像", [os.path.join(BUNDLED_DEMO_DIR, "05_高清人像.jpg")]),
    ("植物园", [os.path.join(BUNDLED_DEMO_DIR, "06_植物园.jpg")]),
]

DAMAGE_KINDS = ["划痕与霉斑", "泛黄与褪色", "混合噪声", "失焦模糊", "复合混合损伤"]
LEVEL_MAP = {"轻度": "mild", "中度": "medium", "重度": "severe"}


def list_available_demos() -> List[Tuple[str, str]]:
    """返回本机或打包资源内实际存在的全部内置样图列表。"""
    found: List[Tuple[str, str]] = []
    for name, candidates in DEMO_CATALOG:
        for p in candidates:
            if os.path.exists(p):
                found.append((name, p))
                break
    return found


def load_demo_case(demo_name: str, damage_kind: str, level_cn: str,
                   max_side: int = 640) -> Dict[str, Any]:
    """
    根据样图名称、损伤类型和程度生成可复现的退化测试案例及对应推荐配置。
    """
    path_map = dict(list_available_demos())
    if demo_name not in path_map:
        demo_name = list(path_map.keys())[0]

    gt = imread_rgb(path_map[demo_name], max_side=max_side)
    level = LEVEL_MAP.get(level_cn, "medium")
    seed = 2026 + (list(path_map.keys()).index(demo_name) + 1) * 100 + {"mild": 1, "medium": 2, "severe": 3}[level]

    mask_gt: Optional[np.ndarray] = None
    psf_gt: Optional[np.ndarray] = None

    if damage_kind == "划痕与霉斑":
        deg, mask_gt = add_scratches(gt, level=level, seed=seed)
        preset = {
            "denoise_method": "关闭", "denoise_strength": 0, "clarity_protect": True,
            "auto_scratch": True, "allow_cross": True, "scratch_sens": 38, "inpaint_method": "结构引导混合修补 (推荐)",
            "deblur_method": "关闭", "deblur_strength": 0,
            "color_method": "关闭", "color_strength": 0, "clarity_strength": 15,
        }
    elif damage_kind == "泛黄与褪色":
        deg = add_yellowing_fading(gt, level=level)
        preset = {
            "denoise_method": "关闭", "denoise_strength": 0, "clarity_protect": True,
            "auto_scratch": False, "allow_cross": True, "scratch_sens": 30, "inpaint_method": "Telea FMM",
            "deblur_method": "关闭", "deblur_strength": 0,
            "color_method": "混合自适应校色", "color_strength": {"mild": 45, "medium": 68, "severe": 85}[level],
            "clarity_strength": 25,
        }
    elif damage_kind == "混合噪声":
        deg = add_noise(gt, level=level, mode="mixed", seed=seed)
        preset = {
            "denoise_method": "AMF + NLM (推荐)", "denoise_strength": {"mild": 32, "medium": 52, "severe": 74}[level],
            "clarity_protect": True,
            "auto_scratch": False, "allow_cross": True, "scratch_sens": 30, "inpaint_method": "Telea FMM",
            "deblur_method": "关闭", "deblur_strength": 0,
            "color_method": "关闭", "color_strength": 0,
            "clarity_strength": {"mild": 35, "medium": 48, "severe": 55}[level],
        }
    elif damage_kind == "失焦模糊":
        deg, psf_gt = add_blur(gt, level=level, blur_type="gaussian")
        preset = {
            "denoise_method": "关闭", "denoise_strength": 0, "clarity_protect": True,
            "auto_scratch": False, "allow_cross": True, "scratch_sens": 30, "inpaint_method": "Telea FMM",
            "deblur_method": "Richardson-Lucy 反卷积", "deblur_strength": {"mild": 38, "medium": 58, "severe": 78}[level],
            "color_method": "关闭", "color_strength": 0,
            "clarity_strength": {"mild": 35, "medium": 52, "severe": 68}[level],
        }
    else:  # 复合混合损伤
        comp = synthesize_composite_old_photo(gt, level=level, seed=seed)
        deg = comp["degraded"]
        mask_gt = comp["scratch_mask_gt"]
        psf_gt = comp["psf_gt"]
        preset = {
            "denoise_method": "AMF + NLM (推荐)", "denoise_strength": {"mild": 30, "medium": 46, "severe": 64}[level],
            "clarity_protect": True,
            "auto_scratch": True, "allow_cross": True, "scratch_sens": 40, "inpaint_method": "结构引导混合修补 (推荐)",
            "deblur_method": "Richardson-Lucy 反卷积", "deblur_strength": {"mild": 35, "medium": 52, "severe": 66}[level],
            "color_method": "混合自适应校色", "color_strength": {"mild": 48, "medium": 70, "severe": 85}[level],
            "clarity_strength": {"mild": 45, "medium": 62, "severe": 72}[level],
        }

    return {
        "name": demo_name,
        "damage_kind": damage_kind,
        "level_cn": level_cn,
        "level": level,
        "degraded": deg,
        "reference": gt,
        "mask_gt": mask_gt,
        "psf_gt": psf_gt,
        "preset": preset,
    }
