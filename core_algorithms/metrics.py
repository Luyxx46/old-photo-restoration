# -*- coding: utf-8 -*-
"""
core_algorithms/metrics.py
==========================
多维客观图像质量评价引擎（全参考 FR + 无参考 NR + 物理特征指标）。
满足题目 3“3 种以上客观评价指标”与挑战题“自动评价与反思优化”需求。
"""

from __future__ import annotations

from typing import Dict, Optional

import cv2
import numpy as np
from skimage.color import rgb2lab, deltaE_ciede2000
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def compute_colorfulness(img_rgb: np.ndarray) -> float:
    """Hasler & Süsstrunk (2003) 色彩丰富度指标（无参考）。"""
    rgb = img_rgb.astype(np.float64)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    rg = r - g
    yb = 0.5 * (r + g) - b
    std_root = np.sqrt(np.std(rg) ** 2 + np.std(yb) ** 2)
    mean_root = np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2)
    return float(std_root + 0.3 * mean_root)


def compute_color_cast_factor(img_rgb: np.ndarray) -> Dict[str, float]:
    """
    基于 CIELAB 空间的色偏因子 K（越小越中性，K > 1.5 通常表示存在明显泛黄/偏色）。
    """
    lab = rgb2lab(img_rgb)
    a = lab[:, :, 1]
    b = lab[:, :, 2]
    da, db = float(np.mean(a)), float(np.mean(b))
    d = np.sqrt(da ** 2 + db ** 2)
    ma = float(np.mean(np.abs(a - da)))
    mb = float(np.mean(np.abs(b - db)))
    m = np.sqrt(ma ** 2 + mb ** 2) + 1e-6
    k_factor = float(d / m)
    return {
        "lab_a_mean": round(da, 2),
        "lab_b_mean": round(db, 2),
        "color_cast_K": round(k_factor, 3),
    }


def compute_sharpness_metrics(img_rgb: np.ndarray) -> Dict[str, float]:
    """
    计算清晰度评价指标：
      - laplacian_var : 原始拉普拉斯方差（易受椒盐噪点虚高影响）；
      - edge_clarity  : 抗噪结构边缘清晰度（先经 3x3 中值剔除脉冲噪点，再计算梯度能量均方根，
                        真实反映人眼感知的边缘锐利度而不被噪点误导）。
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    gray_f = gray.astype(np.float64)
    lap = cv2.Laplacian(gray_f, cv2.CV_64F)
    lap_var = float(np.var(lap))

    # 抗脉冲噪点预处理后的结构梯度能量
    gray_med = cv2.medianBlur(gray, 3).astype(np.float64)
    gx = cv2.Sobel(gray_med, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_med, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    tenengrad = float(np.mean(gx ** 2 + gy ** 2))
    # 取高梯度前 15% 边缘像素的平均陡峭度，精准刻画真实轮廓清晰度
    edge_clarity = float(np.mean(np.sort(mag.ravel())[int(mag.size * 0.85):]))
    return {
        "laplacian_var": round(lap_var, 2),
        "tenengrad": round(tenengrad, 2),
        "edge_clarity": round(edge_clarity, 2),
    }


def compute_entropy(img_rgb: np.ndarray) -> float:
    """计算图像灰度信息熵（衡量对比度与细节信息丰富度）。"""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    prob = hist / (hist.sum() + 1e-12)
    prob = prob[prob > 0]
    return float(-np.sum(prob * np.log2(prob)))


def compute_nss_quality_score(img_rgb: np.ndarray) -> float:
    """
    基于自然场景统计（MSCN 局部归一化亮度系数偏度与峰度偏差）的轻量无参考自然度评分。
    思想同 BRISQUE/NIQE，分值越低表示图像越接近自然清晰图像的广义高斯统计分布。
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    mu = cv2.GaussianBlur(gray, (7, 7), 7.0 / 6.0)
    mu_sq = mu * mu
    sigma = np.sqrt(np.maximum(cv2.GaussianBlur(gray * gray, (7, 7), 7.0 / 6.0) - mu_sq, 0.0))
    mscn = (gray - mu) / (sigma + 1.0)

    # 自然清晰图像的 MSCN 近似标准正态分布 (mean~0, var~1, kurt~3)
    var = float(np.var(mscn))
    mean_abs = float(np.mean(np.abs(mscn)))
    kurt = float(np.mean((mscn - np.mean(mscn)) ** 4) / (var ** 2 + 1e-8))
    # 偏离自然先验的惩罚项 + 过平滑局部方差惩罚
    nss_dev = abs(kurt - 3.0) * 4.0 + abs(var - 0.85) * 12.0 + abs(mean_abs - 0.72) * 15.0
    return round(float(nss_dev), 3)


def evaluate_image(restored_rgb: np.ndarray,
                   reference_rgb: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    综合评价入口：
      - 有参考图（DIV2K 合成基准）：计算 PSNR, SSIM, MSE, MAE, DeltaE_2000 及全部无参考指标；
      - 无参考图（真实老照片）：计算 NSS 自然度、清晰度、信息熵、色偏因子 K、色彩丰富度。
    """
    metrics: Dict[str, float] = {}

    if reference_rgb is not None:
        if restored_rgb.shape != reference_rgb.shape:
            reference_rgb = cv2.resize(reference_rgb, (restored_rgb.shape[1], restored_rgb.shape[0]),
                                       interpolation=cv2.INTER_CUBIC)
        r_f = restored_rgb.astype(np.float64)
        g_f = reference_rgb.astype(np.float64)
        mse = float(np.mean((r_f - g_f) ** 2))
        mae = float(np.mean(np.abs(r_f - g_f)))
        psnr = float(peak_signal_noise_ratio(reference_rgb, restored_rgb, data_range=255))
        ssim = float(structural_similarity(reference_rgb, restored_rgb, channel_axis=2, data_range=255))
        # CIEDE2000 下采样计算以加速高分辨率图像评估
        h, w = restored_rgb.shape[:2]
        step = max(1, max(h, w) // 256)
        lab_r = rgb2lab(restored_rgb[::step, ::step])
        lab_g = rgb2lab(reference_rgb[::step, ::step])
        de2000 = float(np.mean(deltaE_ciede2000(lab_g, lab_r)))

        metrics.update({
            "PSNR": round(psnr, 3),
            "SSIM": round(ssim, 4),
            "MSE": round(mse, 2),
            "MAE": round(mae, 2),
            "DeltaE2000": round(de2000, 3),
        })

    sharp = compute_sharpness_metrics(restored_rgb)
    cast = compute_color_cast_factor(restored_rgb)
    metrics.update({
        "NSS_Score": compute_nss_quality_score(restored_rgb),
        "Entropy": round(compute_entropy(restored_rgb), 3),
        "Colorfulness": round(compute_colorfulness(restored_rgb), 2),
        "LaplacianVar": sharp["laplacian_var"],
        "EdgeClarity": sharp["edge_clarity"],
        "ColorCast_K": cast["color_cast_K"],
        "Lab_b_mean": cast["lab_b_mean"],
    })
    return metrics
