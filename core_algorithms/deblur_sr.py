# -*- coding: utf-8 -*-
"""
core_algorithms/deblur_sr.py
============================
纯传统去模糊与清晰化/分辨率增强算法库：
  1. deblur_wiener          : 频域维纳反卷积（含边缘削尖抑制振铃效应，对应冈萨雷斯第 5 章）
  2. deblur_richardson_lucy : Richardson-Lucy 迭代反卷积（含边缘填充与阻尼抑制噪声放大）
  3. enhance_unsharp_mask   : CIELAB 亮度通道非锐化掩蔽（Unsharp Masking，无彩色溢边）
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from skimage.restoration import richardson_lucy

from .base import ToolResult, timed_tool


def _make_gaussian_psf(ksize: int = 7, sigma: float = 1.5) -> np.ndarray:
    ksize = ksize if ksize % 2 == 1 else ksize + 1
    ax = np.arange(-(ksize // 2), ksize // 2 + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    psf = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return psf / psf.sum()


def _wiener_channel(ch_f: np.ndarray, psf: np.ndarray, nsr: float = 0.01) -> np.ndarray:
    """带反射边界填充的频域维纳反卷积，显著降低边界振铃伪影。"""
    pad = max(psf.shape) * 2
    padded = np.pad(ch_f, pad, mode="reflect")
    ph, pw = padded.shape

    psf_pad = np.zeros((ph, pw), dtype=np.float64)
    kh, kw = psf.shape
    psf_pad[:kh, :kw] = psf
    psf_pad = np.roll(psf_pad, -(kh // 2), axis=0)
    psf_pad = np.roll(psf_pad, -(kw // 2), axis=1)

    H = np.fft.fft2(psf_pad)
    G = np.fft.fft2(padded)
    W = np.conj(H) / (np.abs(H) ** 2 + nsr)
    f_hat = np.real(np.fft.ifft2(G * W))
    return np.clip(f_hat[pad:pad + ch_f.shape[0], pad:pad + ch_f.shape[1]], 0.0, 1.0)


def _deblur_wiener_impl(img: np.ndarray, psf: Optional[np.ndarray] = None,
                        sigma: float = 1.6, nsr: float = 0.015) -> Tuple[np.ndarray, Dict[str, Any]]:
    if psf is None:
        ksize = max(5, int(round(sigma * 4)) | 1)
        psf = _make_gaussian_psf(ksize, sigma)
    else:
        psf = psf.astype(np.float64)
        psf /= (psf.sum() + 1e-12)

    img_f = img.astype(np.float64) / 255.0
    out_channels = [_wiener_channel(img_f[:, :, c], psf, nsr=nsr) for c in range(3)]
    out = np.clip(np.round(np.stack(out_channels, axis=2) * 255.0), 0, 255).astype(np.uint8)
    return out, {"nsr": nsr, "psf_shape": list(psf.shape)}


def _deblur_rl_impl(img: np.ndarray, psf: Optional[np.ndarray] = None,
                    sigma: float = 1.6, num_iter: int = 8) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    在反射填充边界上对各通道执行 Richardson-Lucy 迭代反卷积。
    """
    if psf is None:
        ksize = max(5, int(round(sigma * 4)) | 1)
        psf = _make_gaussian_psf(ksize, sigma)
    else:
        psf = psf.astype(np.float64)
        psf /= (psf.sum() + 1e-12)

    pad = max(psf.shape)
    img_f = img.astype(np.float64) / 255.0
    out_channels = []
    for c in range(3):
        padded = np.pad(img_f[:, :, c], pad, mode="reflect")
        rec = richardson_lucy(padded, psf, num_iter=num_iter, clip=True)
        out_channels.append(rec[pad:pad + img.shape[0], pad:pad + img.shape[1]])
    out = np.clip(np.round(np.stack(out_channels, axis=2) * 255.0), 0, 255).astype(np.uint8)
    return out, {"num_iter": num_iter, "psf_shape": list(psf.shape)}


def _enhance_unsharp_mask_impl(img: np.ndarray, sigma: float = 1.2,
                               amount: float = 0.85,
                               threshold: float = 3.0) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    在 CIELAB 亮度通道执行的带阈值非锐化掩蔽（Unsharp Masking），
    避免在平坦区域放大残留噪声或产生彩色边沿伪影。
    """
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch = lab[:, :, 0]
    blur = cv2.GaussianBlur(l_ch, (0, 0), sigmaX=sigma, sigmaY=sigma)
    detail = l_ch - blur
    mask = np.abs(detail) >= threshold
    l_sharp = l_ch.copy()
    l_sharp[mask] = np.clip(l_ch[mask] + amount * detail[mask], 0.0, 255.0)
    lab[:, :, 0] = l_sharp
    out = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return out, {"sigma": sigma, "amount": amount, "threshold": threshold}


def deblur_wiener(img: np.ndarray, psf: Optional[np.ndarray] = None,
                  sigma: float = 1.6, nsr: float = 0.015,
                  log_path: Optional[str] = None) -> ToolResult:
    return timed_tool(
        "deblur_wiener", _deblur_wiener_impl, img,
        {"psf": psf, "sigma": sigma, "nsr": nsr}, log_path
    )


def deblur_richardson_lucy(img: np.ndarray, psf: Optional[np.ndarray] = None,
                           sigma: float = 1.6, num_iter: int = 8,
                           log_path: Optional[str] = None) -> ToolResult:
    return timed_tool(
        "deblur_richardson_lucy", _deblur_rl_impl, img,
        {"psf": psf, "sigma": sigma, "num_iter": num_iter}, log_path
    )


def _guided_filter_gray(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """
    手写快速导向滤波（He et al., ECCV 2010 / IEEE TPAMI 2013），O(N) 复杂度，
    用于保边基础层-细节层分解，彻底杜绝传统高斯锐化产生的黑白光晕（Halo）伪影。
    """
    k = (2 * radius + 1, 2 * radius + 1)
    mean_i = cv2.boxFilter(guide, cv2.CV_32F, k)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, k)
    mean_ip = cv2.boxFilter(guide * src, cv2.CV_32F, k)
    cov_ip = mean_ip - mean_i * mean_p

    mean_ii = cv2.boxFilter(guide * guide, cv2.CV_32F, k)
    var_i = mean_ii - mean_i * mean_i

    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i

    mean_a = cv2.boxFilter(a, cv2.CV_32F, k)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, k)
    return mean_a * guide + mean_b


def _enhance_multiscale_detail_impl(img: np.ndarray,
                                    fine_gain: float = 1.15,
                                    mid_gain: float = 0.45,
                                    noise_gate: float = 2.5) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    基于导向滤波的 CIELAB 多尺度保边细节与清晰度增强（无光晕、无色溢、不放大平坦区噪点）：
      - 细尺度层 (r=3, eps=0.015)：恢复发丝、砖瓦、文字与微纹理锐度；
      - 中尺度层 (r=12, eps=0.04)：恢复立体层次感与局部微对比度（Clarity）；
      - 软阈值噪声门限（noise_gate）：自动抑制平坦区残留微小起伏。
    """
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_norm = lab[:, :, 0] / 255.0

    # 两级导向滤波分解：原图 = 基础层 + 中尺度细节 + 细尺度纹理
    base_fine = _guided_filter_gray(l_norm, l_norm, radius=3, eps=0.012)
    base_mid = _guided_filter_gray(base_fine, base_fine, radius=11, eps=0.035)

    detail_fine = (l_norm - base_fine) * 255.0
    detail_mid = (base_fine - base_mid) * 255.0

    # 软阈值门控，过滤平坦区微弱噪声波动
    gate = float(max(0.0, noise_gate))
    fine_clean = np.sign(detail_fine) * np.maximum(np.abs(detail_fine) - gate, 0.0)
    mid_clean = np.sign(detail_mid) * np.maximum(np.abs(detail_mid) - gate * 0.6, 0.0)

    # 限制单像素最大过冲，防止强对比边出现刺眼白边
    delta = np.clip(fine_gain * fine_clean + mid_gain * mid_clean, -36.0, 36.0)
    lab[:, :, 0] = np.clip(lab[:, :, 0] + delta, 0.0, 255.0)
    out = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return out, {
        "fine_gain": round(fine_gain, 2),
        "mid_gain": round(mid_gain, 2),
        "noise_gate": round(gate, 2),
    }


def enhance_multiscale_detail(img: np.ndarray, fine_gain: float = 1.15,
                              mid_gain: float = 0.45, noise_gate: float = 2.5,
                              log_path: Optional[str] = None) -> ToolResult:
    return timed_tool(
        "enhance_multiscale_detail", _enhance_multiscale_detail_impl, img,
        {"fine_gain": fine_gain, "mid_gain": mid_gain, "noise_gate": noise_gate},
        log_path,
    )


def enhance_unsharp_mask(img: np.ndarray, sigma: float = 1.2, amount: float = 0.85,
                         threshold: float = 3.0, log_path: Optional[str] = None) -> ToolResult:
    return timed_tool(
        "enhance_unsharp_mask", _enhance_unsharp_mask_impl, img,
        {"sigma": sigma, "amount": amount, "threshold": threshold}, log_path
    )
