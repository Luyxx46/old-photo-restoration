# -*- coding: utf-8 -*-
"""
core_algorithms/degradation.py
==============================
可控老照片物理退化合成基准（兼容 DIV2K 高清数据集）。
支持 4 大类退化 × 3 种严重程度（mild / medium / severe）以及复合退化合成，
并输出精确的破损真值掩膜（用于划痕检测准确率与修复全参考评测）。
"""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np


def add_scratches(img_rgb: np.ndarray, level: str = "medium", seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    合成物理划痕、折痕与霉斑退化。
    返回: (退化图像, 二值破损真值掩膜 uint8 0/255)
    """
    rng = np.random.default_rng(seed)
    h, w = img_rgb.shape[:2]
    out = img_rgb.copy().astype(np.float32)
    mask = np.zeros((h, w), dtype=np.uint8)

    cfg = {
        "mild":   {"n_lines": 4,  "thickness": (1, 2), "n_spots": 4,  "spot_r": (2, 3)},
        "medium": {"n_lines": 7,  "thickness": (2, 3), "n_spots": 8,  "spot_r": (2, 5)},
        "severe": {"n_lines": 11, "thickness": (2, 4), "n_spots": 12, "spot_r": (3, 6)},
    }[level]

    # 绘制略微弯曲的折痕/划痕（亮白划痕为主，少量暗划痕）
    for idx in range(cfg["n_lines"]):
        n_pts = int(rng.integers(3, 6))
        if idx % 2 == 0:
            # 偏纵向折痕
            x0 = int(rng.integers(int(w * 0.08), int(w * 0.92)))
            ys = np.linspace(int(rng.integers(0, int(h * 0.2))),
                             int(rng.integers(int(h * 0.65), h)), n_pts)
            xs = np.clip(x0 + rng.integers(-w // 14, w // 14, size=n_pts), 0, w - 1)
        else:
            # 偏横向/斜向划痕
            y0 = int(rng.integers(int(h * 0.08), int(h * 0.92)))
            xs = np.linspace(int(rng.integers(0, int(w * 0.2))),
                             int(rng.integers(int(w * 0.65), w)), n_pts)
            ys = np.clip(y0 + rng.integers(-h // 14, h // 14, size=n_pts), 0, h - 1)

        pts = np.stack([xs, ys], axis=1).astype(np.int32).reshape(-1, 1, 2)
        thick = int(rng.integers(cfg["thickness"][0], cfg["thickness"][1] + 1))
        cv2.polylines(mask, [pts], isClosed=False, color=255, thickness=thick, lineType=cv2.LINE_AA)

        is_bright = rng.random() > 0.28
        color_val = np.array([251, 249, 245], dtype=np.float32) if is_bright else np.array([8, 8, 8], dtype=np.float32)
        line_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.polylines(line_mask, [pts], isClosed=False, color=255, thickness=thick, lineType=cv2.LINE_AA)
        alpha = (line_mask.astype(np.float32) / 255.0)[:, :, None] * rng.uniform(0.95, 1.00)
        out = out * (1.0 - alpha) + color_val[None, None, :] * alpha

    # 局部圆形/椭圆霉斑与灰尘点
    for _ in range(cfg["n_spots"]):
        cx = int(rng.integers(10, w - 10))
        cy = int(rng.integers(10, h - 10))
        rx = int(rng.integers(cfg["spot_r"][0], cfg["spot_r"][1] + 1))
        ry = int(rng.integers(cfg["spot_r"][0], cfg["spot_r"][1] + 1))
        ang = int(rng.integers(0, 180))
        cv2.ellipse(mask, (cx, cy), (rx, ry), ang, 0, 360, 255, -1)
        spot_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(spot_mask, (cx, cy), (rx, ry), ang, 0, 360, 255, -1)
        spot_val = np.array([250, 248, 244], dtype=np.float32) if rng.random() > 0.35 else np.array([10, 10, 10], dtype=np.float32)
        alpha = (spot_mask.astype(np.float32) / 255.0)[:, :, None] * 0.96
        out = out * (1.0 - alpha) + spot_val[None, None, :] * alpha

    mask_bin = (mask > 40).astype(np.uint8) * 255
    return np.clip(out, 0, 255).astype(np.uint8), mask_bin


def add_yellowing_fading(img_rgb: np.ndarray, level: str = "medium") -> np.ndarray:
    """
    模拟老照片卤化银氧化泛黄、动态范围压缩（发灰褪色）与边缘暗角退化。
    """
    cfg = {
        "mild":   {"rgb_gain": (1.06, 1.00, 0.82), "contrast": 0.84, "lift": 16.0, "vignette": 0.12},
        "medium": {"rgb_gain": (1.12, 1.01, 0.68), "contrast": 0.70, "lift": 30.0, "vignette": 0.24},
        "severe": {"rgb_gain": (1.18, 1.00, 0.54), "contrast": 0.56, "lift": 46.0, "vignette": 0.36},
    }[level]

    img = img_rgb.astype(np.float32)
    # 褪色（对比度压缩 + 暗部抬升发灰）
    img = img * cfg["contrast"] + cfg["lift"]
    # 通道氧化偏黄（蓝通道大幅衰减）
    gain = np.array(cfg["rgb_gain"], dtype=np.float32)[None, None, :]
    img = img * gain

    # 边缘暗角（径向亮度衰减）
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yn = (yy - h / 2.0) / (h / 2.0)
    xn = (xx - w / 2.0) / (w / 2.0)
    r2 = np.clip(xn ** 2 + yn ** 2, 0.0, 2.0)
    vig = 1.0 - cfg["vignette"] * (r2 / 2.0)
    img = img * vig[:, :, None]

    return np.clip(img, 0, 255).astype(np.uint8)


def add_noise(img_rgb: np.ndarray, level: str = "medium",
              mode: str = "mixed", seed: int = 42) -> np.ndarray:
    """
    合成扫描高斯噪声、椒盐灰尘噪声或混合噪声。
    """
    rng = np.random.default_rng(seed)
    cfg = {
        "mild":   {"sigma": 10.0, "sp_ratio": 0.015},
        "medium": {"sigma": 20.0, "sp_ratio": 0.04},
        "severe": {"sigma": 32.0, "sp_ratio": 0.08},
    }[level]

    out = img_rgb.astype(np.float32)
    if mode in ("gaussian", "mixed"):
        noise = rng.normal(0.0, cfg["sigma"], size=out.shape).astype(np.float32)
        out = np.clip(out + noise, 0, 255)

    if mode in ("salt_pepper", "mixed"):
        p = cfg["sp_ratio"]
        rand_map = rng.random(out.shape[:2])
        out[rand_map < (p / 2.0)] = 255.0
        out[(rand_map >= (p / 2.0)) & (rand_map < p)] = 0.0

    return out.astype(np.uint8)


def make_motion_psf(length: int = 11, angle_deg: float = 25.0) -> np.ndarray:
    """构造归一化线性运动模糊点扩散函数（PSF）。"""
    size = length if length % 2 == 1 else length + 1
    psf = np.zeros((size, size), dtype=np.float32)
    psf[size // 2, :] = 1.0
    m = cv2.getRotationMatrix2D((size / 2.0 - 0.5, size / 2.0 - 0.5), angle_deg, 1.0)
    psf = cv2.warpAffine(psf, m, (size, size))
    s = psf.sum()
    return psf / (s if s > 0 else 1.0)


def add_blur(img_rgb: np.ndarray, level: str = "medium",
             blur_type: str = "gaussian") -> Tuple[np.ndarray, np.ndarray]:
    """
    合成光学失焦模糊（Gaussian）或手持抖动运动模糊（Motion），同时返回 PSF 核。
    """
    if blur_type == "gaussian":
        cfg = {"mild": (5, 1.1), "medium": (9, 2.0), "severe": (13, 3.0)}[level]
        ksize, sigma = cfg
        ax = np.arange(-(ksize // 2), ksize // 2 + 1, dtype=np.float32)
        xx, yy = np.meshgrid(ax, ax)
        psf = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
        psf /= psf.sum()
        out = cv2.filter2D(img_rgb, -1, psf, borderType=cv2.BORDER_REFLECT)
        return out, psf
    else:
        cfg = {"mild": 7, "medium": 11, "severe": 17}[level]
        psf = make_motion_psf(length=cfg, angle_deg=20.0)
        out = cv2.filter2D(img_rgb, -1, psf, borderType=cv2.BORDER_REFLECT)
        return out, psf


def synthesize_composite_old_photo(img_rgb: np.ndarray, level: str = "medium",
                                   seed: int = 42) -> Dict[str, object]:
    """
    模拟真实老照片复合退化全物理链：
    原图 -> 光学轻微失焦 -> 泛黄褪色与暗角 -> 划痕折痕 -> 扫描颗粒与灰尘噪声。
    """
    # 1. 轻微失焦模糊
    blur_lvl = "mild" if level != "severe" else "medium"
    step1, psf = add_blur(img_rgb, level=blur_lvl, blur_type="gaussian")
    # 2. 氧化泛黄褪色
    step2 = add_yellowing_fading(step1, level=level)
    # 3. 物理划痕与斑点
    step3, scratch_mask = add_scratches(step2, level=level, seed=seed)
    # 4. 扫描噪声（温和混合噪声，避免掩盖其他退化层次）
    noise_lvl = "mild" if level == "mild" else ("mild" if level == "medium" else "medium")
    step4 = add_noise(step3, level=noise_lvl, mode="mixed", seed=seed + 7)
    return {
        "degraded": step4,
        "scratch_mask_gt": scratch_mask,
        "psf_gt": psf,
        "level": level,
    }
