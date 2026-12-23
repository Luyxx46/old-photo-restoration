# -*- coding: utf-8 -*-
"""
core_algorithms/denoise.py
==========================
纯传统去噪算法库：
  1. denoise_median   : 标准中值滤波（基线对比）
  2. denoise_amf      : 自适应中值滤波（手写向量化实现，对应冈萨雷斯第 5 章）
  3. denoise_bilateral: 双边保边滤波
  4. denoise_nlm      : 非局部均值滤波（Buades et al., CVPR 2005）
  5. denoise_wavelet  : 二维小波阈值去噪（BayesShrink）
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from skimage.restoration import denoise_wavelet as sk_denoise_wavelet

from .base import ToolResult, timed_tool


def _amf_channel(ch: np.ndarray, s_max: int = 7) -> np.ndarray:
    """
    单通道向量化自适应中值滤波（Adaptive Median Filter, AMF）。
    仅在当前像素判定为脉冲极值时，用满足 Zmin < Zmed < Zmax 的最小窗口中值替换，
    最大限度保留非噪声像素的原始边缘与纹理细节。
    """
    h, w = ch.shape
    out = ch.copy()
    resolved = np.zeros((h, w), dtype=bool)

    for k in range(3, s_max + 1, 2):
        kernel = np.ones((k, k), dtype=np.uint8)
        z_min = cv2.erode(ch, kernel)
        z_max = cv2.dilate(ch, kernel)
        z_med = cv2.medianBlur(ch, k)

        # Level A: 判断当前窗口中值本身是否不是脉冲点
        cond_a = (z_med > z_min) & (z_med < z_max)
        # Level B: 判断中心像素是否为正常信号点
        cond_b = (ch > z_min) & (ch < z_max)

        active = (~resolved) & cond_a
        # 中心像素正常 -> 保留原值；中心像素为脉冲 -> 替换为 z_med
        replace_mask = active & (~cond_b)
        out[replace_mask] = z_med[replace_mask]
        resolved |= active

        if np.all(resolved):
            break

    # 若达到最大窗口仍未满足 Level A，用最大窗口中值兜底
    if not np.all(resolved):
        z_med_last = cv2.medianBlur(ch, s_max)
        out[~resolved] = z_med_last[~resolved]

    return out


def _denoise_median_impl(img: np.ndarray, ksize: int = 3) -> Tuple[np.ndarray, Dict[str, Any]]:
    ksize = ksize if ksize % 2 == 1 else ksize + 1
    out = cv2.medianBlur(img, ksize)
    return out, {"ksize": ksize}


def _denoise_amf_impl(img: np.ndarray, s_max: int = 7) -> Tuple[np.ndarray, Dict[str, Any]]:
    s_max = max(3, s_max if s_max % 2 == 1 else s_max + 1)
    channels = [_amf_channel(img[:, :, c], s_max=s_max) for c in range(3)]
    out = np.stack(channels, axis=2)
    changed_ratio = float(np.mean(out != img))
    return out, {"s_max": s_max, "replaced_pixel_ratio": round(changed_ratio, 4)}


def _denoise_bilateral_impl(img: np.ndarray, d: int = 9,
                            sigma_color: float = 45.0,
                            sigma_space: float = 9.0) -> Tuple[np.ndarray, Dict[str, Any]]:
    out = cv2.bilateralFilter(img, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    return out, {"d": d, "sigma_color": sigma_color, "sigma_space": sigma_space}


def _denoise_nlm_impl(img: np.ndarray, h: float = 5.5, h_color: float = 6.0,
                      template_window: int = 7, search_window: int = 21,
                      detail_preserve: float = 0.35) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    边缘自适应保纹理非局部均值去噪（Edge-Aware Detail-Preserving NLM）：
      1. 使用更克制的亮度滤波强度 h 与温和色度滤波 h_color 去除颗粒与彩噪；
      2. 计算基于 Scharr 梯度的强边缘/纹理权重图 E(x,y)，在平坦区（天空、墙面、皮肤）
         完全应用 NLM 去噪，在强结构纹理区按 detail_preserve 回注高频结构，彻底消除“油画涂抹感”。
    """
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    den_bgr = cv2.fastNlMeansDenoisingColored(
        bgr, None, h=h, hColor=h_color,
        templateWindowSize=template_window,
        searchWindowSize=search_window,
    )
    den_rgb = cv2.cvtColor(den_bgr, cv2.COLOR_BGR2RGB)

    dp = float(np.clip(detail_preserve, 0.0, 0.78))
    if dp > 0.01:
        # 基于去噪图（不含孤立噪点）提取可靠的结构边缘掩膜；
        # 使用 p85 分位替代 p95，防止高反差发丝/轮廓压低嘴唇、眼睛等中低对比度五官的保护权重
        gray_clean = cv2.cvtColor(den_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Scharr(gray_clean, cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(gray_clean, cv2.CV_32F, 0, 1)
        grad = np.sqrt(gx * gx + gy * gy)
        p85 = float(np.percentile(grad, 85)) + 1e-5
        edge_w = np.clip((grad / p85 - 0.08) / 0.55, 0.0, 1.0)
        edge_w = cv2.GaussianBlur(edge_w, (5, 5), 0.9)

        # 提取中高频结构残差并仅在结构边缘区克制回注，兼顾人像五官清晰与背景干净
        base_orig = cv2.bilateralFilter(img, d=5, sigmaColor=18, sigmaSpace=2.5).astype(np.float32)
        hf_resid = base_orig - den_rgb.astype(np.float32)
        blend = den_rgb.astype(np.float32) + (dp * edge_w[:, :, None]) * hf_resid
        out = np.clip(np.round(blend), 0, 255).astype(np.uint8)
    else:
        out = den_rgb

    return out, {
        "h": round(h, 2),
        "h_color": round(h_color, 2),
        "detail_preserve": round(dp, 2),
        "template_window": template_window,
        "search_window": search_window,
    }


def _denoise_wavelet_impl(img: np.ndarray, wavelet: str = "db2",
                          sigma: Optional[float] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    img_f = img.astype(np.float64) / 255.0
    out_f = sk_denoise_wavelet(
        img_f,
        sigma=sigma,
        wavelet=wavelet,
        mode="soft",
        method="BayesShrink",
        channel_axis=-1,
        convert2ycbcr=True,
        rescale_sigma=True,
    )
    out = np.clip(np.round(out_f * 255.0), 0, 255).astype(np.uint8)
    return out, {"wavelet": wavelet, "sigma": sigma}


def denoise_median(img: np.ndarray, ksize: int = 3, log_path: Optional[str] = None) -> ToolResult:
    return timed_tool("denoise_median", _denoise_median_impl, img, {"ksize": ksize}, log_path)


def denoise_amf(img: np.ndarray, s_max: int = 7, log_path: Optional[str] = None) -> ToolResult:
    return timed_tool("denoise_amf", _denoise_amf_impl, img, {"s_max": s_max}, log_path)


def denoise_bilateral(img: np.ndarray, d: int = 9, sigma_color: float = 45.0,
                      sigma_space: float = 9.0, log_path: Optional[str] = None) -> ToolResult:
    return timed_tool(
        "denoise_bilateral", _denoise_bilateral_impl, img,
        {"d": d, "sigma_color": sigma_color, "sigma_space": sigma_space}, log_path
    )


def denoise_nlm(img: np.ndarray, h: float = 5.5, h_color: float = 6.0,
                template_window: int = 7, search_window: int = 21,
                detail_preserve: float = 0.35,
                log_path: Optional[str] = None) -> ToolResult:
    return timed_tool(
        "denoise_nlm", _denoise_nlm_impl, img,
        {
            "h": h,
            "h_color": h_color,
            "template_window": template_window,
            "search_window": search_window,
            "detail_preserve": detail_preserve,
        },
        log_path,
    )


def denoise_wavelet(img: np.ndarray, wavelet: str = "db2",
                    sigma: Optional[float] = None, log_path: Optional[str] = None) -> ToolResult:
    return timed_tool(
        "denoise_wavelet", _denoise_wavelet_impl, img,
        {"wavelet": wavelet, "sigma": sigma}, log_path
    )
