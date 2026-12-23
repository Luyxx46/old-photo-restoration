# -*- coding: utf-8 -*-
"""
core_algorithms/color_restore.py
================================
老照片发黄偏色、褪色低对比度与暗角复原算法库（纯传统方法）：
  1. color_gray_world  : 灰度世界白平衡 + 百分位对比度拉伸
  2. color_msrcr       : 手写多尺度 Retinex 色彩恢复算法（Jobson et al., IEEE TIP 1997）
  3. color_lab_clahe   : CIELAB 空间自适应直方图均衡 + 色度漂移补偿（规避 RGB 直接均衡色偏）
  4. color_hybrid_auto : 融合白平衡校正 + LAB-CLAHE 与温和 MSRCR 的自适应校色方案
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from .base import ToolResult, timed_tool


def _percentile_stretch(img_f: np.ndarray, low_pct: float = 1.0, high_pct: float = 99.0) -> np.ndarray:
    """按通道百分位线性拉伸动态范围，避免离群亮点导致整体发灰。"""
    out = np.empty_like(img_f)
    for c in range(3):
        ch = img_f[:, :, c]
        lo, hi = np.percentile(ch, [low_pct, high_pct])
        if hi - lo < 1e-3:
            out[:, :, c] = ch
        else:
            out[:, :, c] = np.clip((ch - lo) / (hi - lo) * 255.0, 0.0, 255.0)
    return out


def _color_gray_world_impl(img: np.ndarray, stretch_pct: float = 1.0) -> Tuple[np.ndarray, Dict[str, Any]]:
    """灰度世界假设白平衡 + 温和百分位动态范围拉伸。"""
    img_f = img.astype(np.float32)
    means = img_f.mean(axis=(0, 1)) + 1e-6
    gray_avg = float(np.mean(means))
    gains = np.clip(gray_avg / means, 0.55, 2.2)
    balanced = np.clip(img_f * gains[None, None, :], 0.0, 255.0)
    if stretch_pct > 0:
        balanced = _percentile_stretch(balanced, stretch_pct, 100.0 - stretch_pct)
    return balanced.astype(np.uint8), {"channel_gains": [round(float(g), 3) for g in gains]}


def _color_msrcr_impl(img: np.ndarray,
                      sigmas: Sequence[float] = (15.0, 80.0, 220.0),
                      alpha: float = 125.0,
                      beta: float = 46.0,
                      low_clip: float = 1.0,
                      high_clip: float = 99.0) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    手写多尺度 Retinex 色彩恢复算法（MSRCR, Jobson et al. 1997）：
      MSR_i(x,y) = sum_k w_k * [log(I_i(x,y)) - log(I_i(x,y) * G_sigma_k)]
      C_i(x,y)   = beta * log(alpha * I_i(x,y) / sum_j I_j(x,y))
      MSRCR_i    = C_i(x,y) * MSR_i(x,y)
    同时消除泛黄偏色、边缘暗角并恢复褪色细节。
    """
    img_f = img.astype(np.float64) + 1.0
    log_img = np.log(img_f)

    # 1. 多尺度 Retinex 响应
    msr = np.zeros_like(img_f)
    weight = 1.0 / len(sigmas)
    for sigma in sigmas:
        blur = cv2.GaussianBlur(img_f, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)
        msr += weight * (log_img - np.log(np.maximum(blur, 1.0)))

    # 2. 色彩恢复因子 C_i
    img_sum = np.sum(img_f, axis=2, keepdims=True)
    color_rest = beta * (np.log(alpha * img_f) - np.log(img_sum))
    msrcr = color_rest * msr

    # 3. 简化白平衡百分位截断映射到 [0, 255]
    out = np.zeros_like(msrcr)
    for c in range(3):
        ch = msrcr[:, :, c]
        lo, hi = np.percentile(ch, [low_clip, high_clip])
        out[:, :, c] = np.clip((ch - lo) / (hi - lo + 1e-6) * 255.0, 0.0, 255.0)

    return out.astype(np.uint8), {"sigmas": list(sigmas), "low_clip": low_clip, "high_clip": high_clip}


def _color_lab_clahe_impl(img: np.ndarray,
                          clip_limit: float = 2.0,
                          tile_grid: int = 8,
                          chroma_neutralize: float = 0.65) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    CIELAB 空间色彩校正与限制对比度自适应直方图均衡（CLAHE）：
      - 仅对亮度 L 通道执行 CLAHE + 温和拉伸，彻底规避 RGB 三通道独立均衡造成的色偏；
      - 对 a/b 色度通道按偏移强度向中性轴（128）自适应回调，温和去除老照片泛黄。
    """
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    # 1. 亮度通道动态范围恢复 + CLAHE
    lo, hi = np.percentile(l_ch, [1.5, 98.5])
    if hi - lo > 5.0:
        l_stretch = np.clip((l_ch - lo) / (hi - lo) * 250.0 + 2.0, 0.0, 255.0)
    else:
        l_stretch = l_ch
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    l_eq = clahe.apply(l_stretch.astype(np.uint8)).astype(np.float32)
    # 与线性拉伸按 0.55:0.45 混合，防止局部对比度过激
    l_final = 0.55 * l_eq + 0.45 * l_stretch

    # 2. 色度通道泛黄补偿（OpenCV LAB 中 128 为中性点）
    mean_a = float(np.mean(a_ch) - 128.0)
    mean_b = float(np.mean(b_ch) - 128.0)
    # 仅在明显偏离中性（如泛黄 b > 6）时回调，保留自然暖色调
    shift_a = mean_a * chroma_neutralize if abs(mean_a) > 4.0 else 0.0
    shift_b = mean_b * chroma_neutralize if abs(mean_b) > 6.0 else 0.0
    a_final = np.clip(a_ch - shift_a, 0.0, 255.0)
    b_final = np.clip(b_ch - shift_b, 0.0, 255.0)

    lab_out = np.stack([l_final, a_final, b_final], axis=2).astype(np.uint8)
    rgb_out = cv2.cvtColor(lab_out, cv2.COLOR_LAB2RGB)
    return rgb_out, {
        "clip_limit": clip_limit,
        "tile_grid": tile_grid,
        "shift_a": round(shift_a, 2),
        "shift_b": round(shift_b, 2),
    }


def _color_hybrid_auto_impl(img: np.ndarray,
                            msrcr_weight: float = 0.12,
                            clip_limit: float = 1.4) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    自适应混合校色（针对复合退化老照片设计）：
      1. 灰度世界白平衡 + 百分位拉伸消除整体氧化泛黄与动态范围压缩；
      2. 在 CIELAB 亮度通道做温和 CLAHE + 轻量多尺度 Retinex 暗角补偿；
      有效兼顾全参考保真度（PSNR/SSIM/ΔE）与去暗角主观观感。
    """
    gw, _ = _color_gray_world_impl(img, stretch_pct=0.8)
    # 在 gw 基础上做温和 LAB 局部对比度增强与极轻 MSRCR 去暗角
    lab = cv2.cvtColor(gw, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_clahe = clahe.apply(lab[:, :, 0])
    lab[:, :, 0] = np.clip(0.75 * lab[:, :, 0].astype(np.float32) + 0.25 * l_clahe.astype(np.float32), 0, 255).astype(np.uint8)
    lab_res = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    msr_res, _ = _color_msrcr_impl(gw, sigmas=(25.0, 90.0, 220.0), low_clip=1.0, high_clip=99.0)
    fused = (1.0 - msrcr_weight) * lab_res.astype(np.float32) + msrcr_weight * msr_res.astype(np.float32)
    return np.clip(fused, 0, 255).astype(np.uint8), {"msrcr_weight": msrcr_weight, "clip_limit": clip_limit}


def color_gray_world(img: np.ndarray, stretch_pct: float = 1.0, log_path: Optional[str] = None) -> ToolResult:
    return timed_tool("color_gray_world", _color_gray_world_impl, img, {"stretch_pct": stretch_pct}, log_path)


def color_msrcr(img: np.ndarray, sigmas: Sequence[float] = (15.0, 80.0, 220.0),
                low_clip: float = 1.0, high_clip: float = 99.0,
                log_path: Optional[str] = None) -> ToolResult:
    return timed_tool(
        "color_msrcr", _color_msrcr_impl, img,
        {"sigmas": sigmas, "low_clip": low_clip, "high_clip": high_clip}, log_path
    )


def color_lab_clahe(img: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8,
                    chroma_neutralize: float = 0.65, log_path: Optional[str] = None) -> ToolResult:
    return timed_tool(
        "color_lab_clahe", _color_lab_clahe_impl, img,
        {"clip_limit": clip_limit, "tile_grid": tile_grid, "chroma_neutralize": chroma_neutralize}, log_path
    )


def color_hybrid_auto(img: np.ndarray, msrcr_weight: float = 0.28,
                      clip_limit: float = 1.8, log_path: Optional[str] = None) -> ToolResult:
    return timed_tool(
        "color_hybrid_auto", _color_hybrid_auto_impl, img,
        {"msrcr_weight": msrcr_weight, "clip_limit": clip_limit}, log_path
    )
