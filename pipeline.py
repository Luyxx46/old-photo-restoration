# -*- coding: utf-8 -*-
"""
pipeline.py
===========
第一阶段：基于物理退化逆过程的五阶段可配置纯传统旧照片修复流水线。
重构并大幅升级原 MATLAB restorePhoto.m：
  - 支持每阶段多算法自由切换与 0~100 平滑强度调节；
  - 支持融合原软件的交叉线几何判据（detect_scratch_crossline）与手绘交互掩膜；
  - 支持基于退化定量诊断自动生成推荐配置（recommend_config_from_diagnosis）；
  - 每一步均产出完整 Checkpoint（图像 + FR/NR 双轨指标 + 耗时 + JSONL 工具调用日志），
    可直接作为第二阶段 AI Agent 规划、执行与反思回滚的底层执行引擎。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from core_algorithms.color_restore import (
    color_gray_world,
    color_hybrid_auto,
    color_lab_clahe,
    color_msrcr,
)
from core_algorithms.deblur_sr import (
    deblur_richardson_lucy,
    deblur_wiener,
    enhance_multiscale_detail,
    enhance_unsharp_mask,
)
from core_algorithms.denoise import (
    denoise_amf,
    denoise_bilateral,
    denoise_nlm,
    denoise_wavelet,
)
from core_algorithms.diagnostics import diagnose_image
from core_algorithms.inpainting import (
    detect_scratch_crossline,
    detect_scratch_mask,
    inpaint_criminisi,
    inpaint_ns,
    inpaint_structure_aware,
    inpaint_telea,
)
from core_algorithms.metrics import evaluate_image


DEFAULT_CONFIG: Dict[str, Any] = {
    "denoise_method": "AMF + NLM (推荐)",
    "denoise_strength": 42,
    "clarity_protect": True,
    "auto_scratch": True,
    "allow_cross": True,
    "scratch_sens": 38,
    "inpaint_method": "结构引导混合修补 (推荐)",
    "deblur_method": "Richardson-Lucy 反卷积",
    "deblur_strength": 35,
    "color_method": "混合自适应校色",
    "color_strength": 60,
    "clarity_strength": 55,
}


def _dampen_on_seam_mask(before_img: np.ndarray, after_img: np.ndarray,
                         scratch_mask: Optional[np.ndarray], dampen: float = 0.65) -> np.ndarray:
    """在划痕修补接缝带上适度抑制反卷积/锐化增益，防止将微弱修补痕迹放大成割裂双边。"""
    if scratch_mask is None or not np.any(scratch_mask > 0):
        return after_img
    m = (scratch_mask > 0).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    band = cv2.dilate(m, k, iterations=1).astype(np.float32)
    w = (cv2.GaussianBlur(band, (9, 9), 2.0) * float(np.clip(dampen, 0.0, 0.9)))[:, :, None]
    out = after_img.astype(np.float32) * (1.0 - w) + before_img.astype(np.float32) * w
    return np.clip(np.round(out), 0, 255).astype(np.uint8)
def _blend_strength(orig: np.ndarray, proc: np.ndarray, strength_0_100: float) -> np.ndarray:
    """按 0~100 强度平滑融合原图与算法输出，确保界面滑块线性可控。"""
    alpha = float(np.clip(strength_0_100 / 100.0, 0.0, 1.0))
    if alpha >= 0.999:
        return proc
    if alpha <= 0.001:
        return orig
    out = (1.0 - alpha) * orig.astype(np.float32) + alpha * proc.astype(np.float32)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def recommend_config_from_diagnosis(img_rgb: np.ndarray) -> Dict[str, Any]:
    """
    基于图像定量退化诊断自动推荐算法选型与初始参数（替代原软件外部照片硬编码 preset）。
    返回: {"diagnosis": ..., "config": ..., "reason_lines": [...]}
    """
    diag = diagnose_image(img_rgb)
    f = diag["features"]
    cfg = dict(DEFAULT_CONFIG)
    reasons: List[str] = []

    # 1. 去噪推荐
    imp = f["impulse_ratio"]
    sig = f["gaussian_sigma"]
    if imp > 0.005 and sig > 5.0:
        cfg["denoise_method"] = "AMF + NLM (推荐)"
        cfg["denoise_strength"] = int(np.clip(25 + sig * 2.4, 30, 85))
        reasons.append(f"检出脉冲噪点({imp*100:.2f}%)与连续噪声(σ={sig:.1f}) → 推荐 AMF + NLM 串联去噪")
    elif imp > 0.005:
        cfg["denoise_method"] = "手写自适应中值 (AMF)"
        cfg["denoise_strength"] = int(np.clip(40 + imp * 800, 40, 85))
        reasons.append(f"检出脉冲/灰尘噪点({imp*100:.2f}%) → 推荐手写 AMF 保边去除")
    elif sig > 4.5:
        cfg["denoise_method"] = "非局部均值 (NLM)"
        cfg["denoise_strength"] = int(np.clip(20 + sig * 2.6, 25, 85))
        reasons.append(f"检出连续颗粒噪声(σ={sig:.1f}) → 推荐 NLM 自相似保纹理去噪")
    else:
        cfg["denoise_method"] = "关闭"
        cfg["denoise_strength"] = 0
        reasons.append(f"噪声水平较低(σ={sig:.1f}) → 跳过强去噪以保留原始细节")

    # 2. 划痕检测与补洞推荐
    scr = f["scratch_ratio"]
    if scr > 0.003:
        cfg["auto_scratch"] = True
        cfg["allow_cross"] = True
        cfg["scratch_sens"] = int(np.clip(28 + scr * 900, 28, 65))
        cfg["inpaint_method"] = "Telea FMM" if scr < 0.04 else "手写 Criminisi 样本块"
        reasons.append(f"检出疑似划痕/破损({scr*100:.2f}%) → 开启交叉线自动检出 + {cfg['inpaint_method']}")
    else:
        cfg["auto_scratch"] = False
        cfg["scratch_sens"] = 25
        reasons.append("未检出显著自动划痕 → 可按需开启自动检测或使用画笔手选局部破损")

    # 3. 模糊与清晰化推荐
    lap = f["laplacian_var"]
    if lap < 85.0:
        cfg["deblur_method"] = "Richardson-Lucy 反卷积"
        cfg["deblur_strength"] = int(np.clip(65 - lap * 0.4, 35, 75))
        reasons.append(f"清晰度偏低(Laplacian={lap:.1f}) → 推荐 Richardson-Lucy 反卷积去模糊")
    elif lap < 260.0:
        cfg["deblur_method"] = "LAB-USM 锐化"
        cfg["deblur_strength"] = 35
        reasons.append(f"轻度偏柔(Laplacian={lap:.1f}) → 推荐 CIELAB 亮度通道非锐化掩蔽")
    else:
        cfg["deblur_method"] = "关闭"
        cfg["deblur_strength"] = 0
        reasons.append(f"边缘清晰度良好(Laplacian={lap:.1f}) → 无需额外锐化")

    # 4. 色彩与影调推荐
    k_cast = f["color_cast_K"]
    b_mean = f["lab_b_mean"]
    dyn = f["dynamic_range_5_95"]
    if k_cast > 1.25 or abs(b_mean) > 10.0 or dyn < 145.0:
        cfg["color_method"] = "混合自适应校色"
        strength = 45
        if abs(b_mean) > 18.0 or k_cast > 2.2:
            strength += 25
        if dyn < 120.0:
            strength += 18
        cfg["color_strength"] = int(np.clip(strength, 40, 92))
        reasons.append(f"检出色偏/褪色(K={k_cast:.2f}, b*={b_mean:.1f}, 动态范围={dyn:.0f}) → 推荐混合自适应校色({cfg['color_strength']}%)")
    else:
        cfg["color_method"] = "关闭"
        cfg["color_strength"] = 0
        reasons.append(f"色彩较中性(K={k_cast:.2f}) → 保持原色温")

    cfg["clarity_protect"] = True
    cfg["clarity_strength"] = 58 if lap < 160.0 else 38
    reasons.append(f"启用保纹理防涂抹 + 终末导向滤波多尺度清晰度精修({cfg['clarity_strength']}%)")

    return {"diagnosis": diag, "config": cfg, "reason_lines": reasons}


def run_configurable_pipeline(
    degraded_rgb: np.ndarray,
    config: Dict[str, Any],
    manual_mask: Optional[np.ndarray] = None,
    reference_rgb: Optional[np.ndarray] = None,
    psf_hint: Optional[np.ndarray] = None,
    log_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    按物理退化逆序执行可配置五阶段旧照片修复，并记录所有中间 Checkpoint 与工具轨迹。
    """
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(config)

    h, w = degraded_rgb.shape[:2]
    checkpoints: List[Dict[str, Any]] = []
    tool_logs: List[Dict[str, Any]] = []

    def add_ckpt(stage_id: str, label: str, img_curr: np.ndarray, elapsed_ms: float, note: str):
        checkpoints.append({
            "stage": stage_id,
            "label": label,
            "image": img_curr.copy(),
            "metrics": evaluate_image(img_curr, reference_rgb),
            "elapsed_ms": round(elapsed_ms, 2),
            "note": note,
        })

    # Stage 0: 定量诊断与原始输入
    diag = diagnose_image(degraded_rgb)
    add_ckpt("0_Input", "原始受损输入", degraded_rgb, 0.0, "初始状态")
    curr = degraded_rgb.copy()

    den_method = cfg["denoise_method"]
    den_str = float(cfg["denoise_strength"])

    # Stage 1: 脉冲噪声预处理（AMF，必须在划痕修复之前执行）
    if den_str > 0 and den_method in ("AMF + NLM (推荐)", "手写自适应中值 (AMF)"):
        s_max = 5 if den_str < 55 else 7
        r1 = denoise_amf(curr, s_max=s_max, log_path=log_path)
        curr = r1.image if den_method == "AMF + NLM (推荐)" else _blend_strength(curr, r1.image, max(50.0, den_str))
        tool_logs.append(r1.to_log_dict())
        add_ckpt("1_AMF", "S1: AMF 脉冲去噪", curr, r1.elapsed_ms, f"s_max={s_max}")

    # Stage 2: 划痕自动检测（交叉线判据）∪ 手绘掩膜 -> 局部补洞修复
    mask_combined = np.zeros((h, w), dtype=np.uint8)
    mask_ms = 0.0
    if manual_mask is not None and manual_mask.shape[:2] == (h, w):
        mask_combined = np.maximum(mask_combined, ((manual_mask > 0).astype(np.uint8)) * 255)

    if cfg.get("auto_scratch", False):
        r_det = detect_scratch_crossline(
            curr,
            sensitivity=float(cfg.get("scratch_sens", 35)),
            allow_cross=bool(cfg.get("allow_cross", True)),
            log_path=log_path,
        )
        mask_combined = np.maximum(mask_combined, r_det.mask)
        mask_ms = r_det.elapsed_ms
        tool_logs.append(r_det.to_log_dict())

    if np.any(mask_combined > 0):
        inp_m = cfg.get("inpaint_method", "结构引导混合修补 (推荐)")
        if inp_m == "Navier-Stokes PDE":
            r2 = inpaint_ns(curr, mask_combined, radius=3, log_path=log_path)
        elif inp_m == "手写 Criminisi 样本块":
            r2 = inpaint_criminisi(curr, mask_combined, patch_size=9, search_radius=30, max_iters=1000, log_path=log_path)
        elif inp_m == "Telea FMM":
            r2 = inpaint_telea(curr, mask_combined, radius=3, log_path=log_path)
        else:
            r2 = inpaint_structure_aware(curr, mask_combined, radius=3, log_path=log_path)
        curr = r2.image
        tool_logs.append(r2.to_log_dict())
        add_ckpt("2_Inpaint", f"S2: {inp_m} 补划痕", curr, mask_ms + r2.elapsed_ms,
                 f"修补 {int(np.sum(mask_combined > 0))} px")

    # Stage 3: 连续噪声抑制（开启清晰度保护时自动克制 h 并启用边缘纹理残差回注，防油画涂抹感）
    clarity_protect = bool(cfg.get("clarity_protect", True))
    if den_str > 0 and den_method != "关闭" and den_method != "手写自适应中值 (AMF)":
        if den_method in ("AMF + NLM (推荐)", "非局部均值 (NLM)"):
            if clarity_protect:
                h_val = float(np.clip(1.8 + den_str * 0.085, 2.2, 9.5))
                dp = 0.42
            else:
                h_val = float(np.clip(2.0 + den_str * 0.14, 2.5, 16.0))
                dp = 0.0
            r3 = denoise_nlm(curr, h=h_val, h_color=min(h_val + 1.5, 12.0),
                             detail_preserve=dp, log_path=log_path)
        elif den_method == "双边滤波 (Bilateral)":
            sc = float(12.0 + den_str * (0.45 if clarity_protect else 0.65))
            ss = float(2.5 + den_str * 0.06)
            r3 = denoise_bilateral(curr, d=7 if clarity_protect else 9, sigma_color=sc, sigma_space=ss, log_path=log_path)
        else:  # 二维小波阈值
            r3 = denoise_wavelet(curr, wavelet="db2", log_path=log_path)
        curr = r3.image
        tool_logs.append(r3.to_log_dict())
        add_ckpt("3_Denoise", f"S3: {r3.tool_name} 保边降噪", curr, r3.elapsed_ms,
                 f"强度={int(den_str)}, 保纹理={'开' if clarity_protect else '关'}")

    # Stage 4: 去模糊与细节清晰化（自动对划痕修补接缝带抑制反卷积振铃，消除割裂感）
    deb_m = cfg.get("deblur_method", "关闭")
    deb_str = float(cfg.get("deblur_strength", 0))
    if deb_str > 0 and deb_m != "关闭":
        pre_deb = curr
        if deb_m == "Richardson-Lucy 反卷积":
            iters = int(np.clip(round(3 + deb_str * 0.11), 3, 14))
            sigma_est = float(np.clip(0.9 + deb_str * 0.02, 1.0, 2.6))
            r4 = deblur_richardson_lucy(curr, psf=psf_hint, sigma=sigma_est, num_iter=iters, log_path=log_path)
            curr = _dampen_on_seam_mask(pre_deb, r4.image, mask_combined, dampen=0.72)
        elif deb_m == "频域维纳反卷积 (Wiener)":
            nsr = float(np.clip(0.035 - deb_str * 0.0003, 0.004, 0.035))
            sigma_est = float(np.clip(0.9 + deb_str * 0.02, 1.0, 2.6))
            r4 = deblur_wiener(curr, psf=psf_hint, sigma=sigma_est, nsr=nsr, log_path=log_path)
            curr = _dampen_on_seam_mask(pre_deb, r4.image, mask_combined, dampen=0.72)
        else:  # LAB-USM 锐化
            amt = float(np.clip(deb_str / 60.0, 0.15, 1.8))
            r4 = enhance_unsharp_mask(curr, sigma=1.15, amount=amt, threshold=3.0, log_path=log_path)
            curr = _dampen_on_seam_mask(pre_deb, r4.image, mask_combined, dampen=0.60)
        tool_logs.append(r4.to_log_dict())
        add_ckpt("4_Deblur", f"S4: {deb_m}", curr, r4.elapsed_ms, f"强度={int(deb_str)}")

    # Stage 5: 色彩校正与影调恢复
    col_m = cfg.get("color_method", "关闭")
    col_str = float(cfg.get("color_strength", 0))
    if col_str > 0 and col_m != "关闭":
        if col_m == "Gray World 白平衡":
            r5 = color_gray_world(curr, stretch_pct=0.9, log_path=log_path)
        elif col_m == "手写 MSRCR 多尺度 Retinex":
            r5 = color_msrcr(curr, low_clip=1.0, high_clip=99.0, log_path=log_path)
        elif col_m == "CIELAB-CLAHE 增强":
            clip = float(np.clip(1.2 + col_str * 0.02, 1.2, 3.2))
            r5 = color_lab_clahe(curr, clip_limit=clip, chroma_neutralize=0.68, log_path=log_path)
        else:  # 混合自适应校色
            clip = float(np.clip(1.2 + col_str * 0.01, 1.2, 2.2))
            r5 = color_hybrid_auto(curr, msrcr_weight=0.12, clip_limit=clip, log_path=log_path)
        # 按 0~100 滑块线性融合（强度 >= 85 时接近全额应用，低于 85 平滑过渡）
        blend_pct = min(100.0, col_str * 1.18)
        curr = _blend_strength(curr, r5.image, blend_pct)
        tool_logs.append(r5.to_log_dict())
        add_ckpt("5_Color", f"S5: {col_m}", curr, r5.elapsed_ms, f"强度={int(col_str)}")

    # Stage 6: 终末多尺度导向滤波清晰度精修（无光晕、无色溢，同时对划痕接缝带柔和抑振）
    clarity_str = float(cfg.get("clarity_strength", 0))
    if clarity_str > 0:
        fine_g = float(np.clip(clarity_str * 0.022, 0.15, 2.0))
        mid_g = float(np.clip(clarity_str * 0.0085, 0.05, 0.75))
        gate = 2.8 if den_str > 20 else 1.8
        pre_cl = curr
        r6 = enhance_multiscale_detail(curr, fine_gain=fine_g, mid_gain=mid_g, noise_gate=gate, log_path=log_path)
        curr = _dampen_on_seam_mask(pre_cl, r6.image, mask_combined, dampen=0.55)
        tool_logs.append(r6.to_log_dict())
        add_ckpt("6_Clarity", "S6: 导向滤波清晰度精修", curr, r6.elapsed_ms,
                 f"细尺度×{fine_g:.2f}, 中尺度×{mid_g:.2f}")

    return {
        "diagnosis_initial": diag,
        "config_used": cfg,
        "scratch_mask_used": mask_combined,
        "checkpoints": checkpoints,
        "tool_logs": tool_logs,
        "final_image": curr,
        "final_metrics": checkpoints[-1]["metrics"],
        "total_elapsed_ms": round(sum(c["elapsed_ms"] for c in checkpoints), 2),
    }


def run_composite_pipeline(
    degraded_rgb: np.ndarray,
    reference_rgb: Optional[np.ndarray] = None,
    external_mask: Optional[np.ndarray] = None,
    psf_hint: Optional[np.ndarray] = None,
    inpaint_method: str = "telea",
    log_path: Optional[str] = None,
) -> Dict[str, Any]:
    """保留兼容接口：一键运行标准五阶段复合老照片修复（供初步实验脚本直接调用）。"""
    inp_label = "手写 Criminisi 样本块" if inpaint_method == "criminisi" else "Telea FMM"
    cfg = {
        "denoise_method": "AMF + NLM (推荐)",
        "denoise_strength": 48,
        "auto_scratch": external_mask is None,
        "allow_cross": True,
        "scratch_sens": 36,
        "inpaint_method": inp_label,
        "deblur_method": "Richardson-Lucy 反卷积" if psf_hint is not None else "LAB-USM 锐化",
        "deblur_strength": 36,
        "color_method": "混合自适应校色",
        "color_strength": 85,
    }
    return run_configurable_pipeline(
        degraded_rgb=degraded_rgb,
        config=cfg,
        manual_mask=external_mask,
        reference_rgb=reference_rgb,
        psf_hint=psf_hint,
        log_path=log_path,
    )
