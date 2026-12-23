# -*- coding: utf-8 -*-
"""
core_algorithms/diagnostics.py
==============================
图像退化定量诊断器（第一阶段辅助选参，第二阶段作为 Diagnosis Agent 的核心感知工具）。
"""

from __future__ import annotations

from typing import Any, Dict, List

import cv2
import numpy as np

from .metrics import compute_color_cast_factor, compute_sharpness_metrics, compute_entropy


def estimate_gaussian_noise_sigma(gray: np.ndarray) -> float:
    """
    Immerkaer (1996) 快速拉普拉斯核噪声标准差估计（0~255 尺度）。
    """
    kernel = np.array([[1, -2, 1],
                       [-2, 4, -2],
                       [1, -2, 1]], dtype=np.float64)
    conv = cv2.filter2D(gray.astype(np.float64), cv2.CV_64F, kernel)
    h, w = gray.shape
    sigma = np.sum(np.abs(conv)) * np.sqrt(0.5 * np.pi) / (6.0 * (w - 2) * (h - 2))
    return float(sigma)


def estimate_impulse_noise_ratio(gray: np.ndarray) -> float:
    """检测椒盐/灰尘极值孤立点占比。"""
    med = cv2.medianBlur(gray, 3)
    diff = np.abs(gray.astype(np.int16) - med.astype(np.int16))
    extreme = (gray <= 5) | (gray >= 250)
    impulse = extreme & (diff > 35)
    return float(np.mean(impulse))


def estimate_scratch_ratio(gray: np.ndarray) -> float:
    """多方向形态学顶帽/底帽响应预检划痕与斑点占比。"""
    responses = []
    for angle in (0, 45, 90, 135):
        k = np.zeros((11, 11), dtype=np.uint8)
        if angle == 0:
            k[5, :] = 1
        elif angle == 90:
            k[:, 5] = 1
        elif angle == 45:
            np.fill_diagonal(k, 1)
        else:
            np.fill_diagonal(np.fliplr(k), 1)
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
        responses.append(np.maximum(tophat, blackhat))
    max_resp = np.max(responses, axis=0)
    # 使用高阈值判断显著异常划痕响应
    thresh = max(45.0, float(np.mean(max_resp) + 3.5 * np.std(max_resp)))
    return float(np.mean(max_resp > thresh))


def diagnose_image(img_rgb: np.ndarray) -> Dict[str, Any]:
    """
    对输入旧照片进行多维度定量退化诊断，返回结构化 JSON 诊断单与推荐修复计划。
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    sigma_g = estimate_gaussian_noise_sigma(gray)
    impulse_p = estimate_impulse_noise_ratio(gray)
    sharp = compute_sharpness_metrics(img_rgb)
    cast = compute_color_cast_factor(img_rgb)
    ent = compute_entropy(img_rgb)
    scratch_p = estimate_scratch_ratio(gray)

    p5, p95 = np.percentile(gray, [5, 95])
    dyn_range = float(p95 - p5)

    findings: List[Dict[str, Any]] = []
    recommended_steps: List[str] = []

    if impulse_p > 0.008:
        sev = "high" if impulse_p > 0.04 else "medium"
        findings.append({"type": "impulse_noise", "severity": sev, "value": round(impulse_p, 4)})
        recommended_steps.append("denoise_amf")

    if scratch_p > 0.004:
        sev = "high" if scratch_p > 0.015 else "medium"
        findings.append({"type": "scratches_or_defects", "severity": sev, "value": round(scratch_p, 4)})
        recommended_steps.append("inpaint_scratch")

    if sigma_g > 4.5:
        sev = "high" if sigma_g > 12.0 else "medium"
        findings.append({"type": "gaussian_noise", "severity": sev, "value": round(sigma_g, 2)})
        recommended_steps.append("denoise_nlm")

    if sharp["laplacian_var"] < 140.0:
        sev = "high" if sharp["laplacian_var"] < 45.0 else "medium"
        findings.append({"type": "blur_or_low_sharpness", "severity": sev, "value": sharp["laplacian_var"]})
        recommended_steps.append("deblur_lucy_or_sharpen")

    if cast["color_cast_K"] > 1.2 or abs(cast["lab_b_mean"]) > 12.0 or dyn_range < 145.0:
        sev = "high" if (abs(cast["lab_b_mean"]) > 22.0 or dyn_range < 105.0) else "medium"
        findings.append({
            "type": "color_cast_and_fading",
            "severity": sev,
            "lab_b_mean": cast["lab_b_mean"],
            "color_cast_K": cast["color_cast_K"],
            "dynamic_range": round(dyn_range, 1),
        })
        recommended_steps.append("color_restore_and_clahe")

    return {
        "features": {
            "gaussian_sigma": round(sigma_g, 2),
            "impulse_ratio": round(impulse_p, 4),
            "scratch_ratio": round(scratch_p, 4),
            "laplacian_var": sharp["laplacian_var"],
            "tenengrad": sharp["tenengrad"],
            "lab_a_mean": cast["lab_a_mean"],
            "lab_b_mean": cast["lab_b_mean"],
            "color_cast_K": cast["color_cast_K"],
            "dynamic_range_5_95": round(dyn_range, 1),
            "entropy": round(ent, 3),
        },
        "detected_degradations": findings,
        "recommended_pipeline": recommended_steps,
    }
