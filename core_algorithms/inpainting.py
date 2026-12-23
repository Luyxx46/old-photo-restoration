# -*- coding: utf-8 -*-
"""
core_algorithms/inpainting.py
=============================
老照片局部破损（划痕、折痕、斑点）检测与纯传统修复算法库：
  1. detect_scratch_mask : 多方向形态学顶帽/底帽 + 自适应阈值 + 几何连通域筛选自动检出划痕
  2. inpaint_telea       : Telea (2004) 快速行进法（FMM，适细划痕）
  3. inpaint_ns          : Bertalmio (2001) Navier-Stokes 流体偏微分方程扩散法
  4. inpaint_criminisi   : 手写 Criminisi (2004) 优先权驱动样本块纹理合成修复（适宽折痕与纹理区）
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from .base import ToolResult, append_execution_log, ensure_uint8


def detect_scratch_crossline(img_rgb: np.ndarray,
                             sensitivity: float = 30.0,
                             allow_cross: bool = True,
                             log_path: Optional[str] = None) -> ToolResult:
    """
    融合交叉线几何判据的增强型划痕自动检测器（重构并升级原 MATLAB findScratches.m）：
      1. 要求三通道同时接近极亮或极暗，有效抑制彩图五官/纹理误检；
      2. 结合圆盘顶帽/底帽响应提取细长结构；
      3. 连通域双判据筛选：
         - 单线判据：主轴长 >= 14, 离心率 > 0.96, 面积/主轴长 < 5.5；
         - 交叉线判据（allow_cross=True）：解决两条划痕交叉时离心率下降的问题，
           利用低凸包实度（Solidity < 0.34）且主轴长 >= 35、细长比 < 9.5 精准召回交叉划痕！
      4. 仅沿候选细线外扩 1 圈补接断点，不模糊周边正常像素。
    """
    t0 = time.perf_counter()
    from skimage.measure import label as sk_label, regionprops as sk_regionprops

    x = img_rgb.astype(np.float32) / 255.0
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, se)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, se)

    # 灵敏度 0~100 映射三通道极值阈值，严格抑制正常背景误检
    sens = float(np.clip(sensitivity, 0.0, 100.0))
    t = 0.025 + 0.0018 * sens
    hat_th = max(0.08, 0.14 - 0.0005 * sens)

    min_c = np.min(x, axis=2)
    max_c = np.max(x, axis=2)
    bright = (min_c > (1.0 - t)) & (tophat > hat_th)
    dark = (max_c < t) & (blackhat > hat_th)

    mask_bool = np.zeros(gray.shape, dtype=bool)
    k_bridge = np.ones((3, 3), dtype=np.uint8)
    kept_straight = 0
    kept_cross = 0

    for cand in (bright, dark):
        # 轻度闭运算桥接 1px 断点
        b = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, k_bridge)
        # 计算欧氏距离变换：无论多少条划痕交叉成网，真实划痕的局部半宽始终远小于块状背景！
        dist_map = cv2.distanceTransform(b, cv2.DIST_L2, 3)
        lbl = sk_label(b, connectivity=2)
        for r in sk_regionprops(lbl):
            major = float(r.axis_major_length)
            area = float(r.area)
            if area < 10.0:
                continue
            ecc = float(r.eccentricity)
            sol = float(r.solidity)
            rr, cc = r.coords[:, 0], r.coords[:, 1]
            # 局部平均宽度（2 × 90%分位半宽，对多线交叉网完全鲁棒！）
            local_w = 2.0 * float(np.percentile(dist_map[rr, cc], 90))

            # 1) 单线细长划痕判据（高离心率、窄局部宽度）
            is_straight = (major >= 14.0) and (ecc > 0.945) and (local_w < 7.5)
            # 2) 多线交叉网判据（允许任意多条线交叉，用低凸包实度 + 窄局部宽度精准召回）
            is_crossing = allow_cross and (major >= 30.0) and (sol < 0.36) and (local_w < 8.5)
            # 3) 高对比独立圆斑/霉斑（强顶帽/底帽响应且面积适中）
            is_spot = (10.0 <= area <= 260.0) and (sol > 0.72) and (local_w < 13.0) and (
                (float(np.mean(tophat[rr, cc])) > 0.22)
                or (float(np.mean(blackhat[rr, cc])) > 0.22)
            )
            if is_straight or is_crossing or is_spot:
                mask_bool[rr, cc] = True
                if is_crossing and not is_straight:
                    kept_cross += 1
                else:
                    kept_straight += 1

    # 沿候选划痕做顶帽/底帽响应门控的精准抗锯齿/模糊晕吸边，彻底消除补洞后残留的 1px 白/黑亮边接缝
    if np.any(mask_bool):
        dil_apron = cv2.dilate(mask_bool.astype(np.uint8), k_bridge, iterations=1) > 0
        # 吸收紧邻划痕 core 1px 内仍存在顶帽/底帽残留的过渡像素（确保采样边界为 100% 纯净皮肤/发丝）
        apron_hit = dil_apron & (
            (tophat > 0.038) | (blackhat > 0.038) | (min_c > (1.0 - t * 1.9)) | (max_c < t * 1.9)
        )
        mask_bool = mask_bool | apron_hit
        # 再做 1px 8 邻域闭合，确保斜线抗锯齿边缘全部覆盖且不撑宽交叉口
        mask_bool = cv2.dilate(mask_bool.astype(np.uint8), k_bridge, iterations=1) > 0

    mask_u8 = (mask_bool.astype(np.uint8)) * 255
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    res = ToolResult(
        status="success",
        tool_name="detect_scratch_crossline",
        params_used={"sensitivity": sens, "allow_cross": bool(allow_cross)},
        elapsed_ms=round(elapsed_ms, 2),
        mask=mask_u8,
        extra={
            "mask_pixels": int(np.sum(mask_bool)),
            "mask_ratio": round(float(np.mean(mask_bool)), 4),
            "straight_or_spot_regions": kept_straight,
            "crossing_regions": kept_cross,
        },
    )
    if log_path:
        append_execution_log(log_path, res)
    return res


def detect_scratch_mask(img_rgb: np.ndarray,
                        line_len: int = 13,
                        std_gain: float = 2.6,
                        min_area: int = 12,
                        dilate_px: int = 1,
                        log_path: Optional[str] = None) -> ToolResult:
    """
    自动检测亮/暗划痕与局部斑点破损掩膜（支持后续与 GUI 交互画笔掩膜融合）。
    """
    t0 = time.perf_counter()
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # 1. 多角度线型结构元素顶帽（亮划痕）与底帽（暗划痕）
    angles = (0, 30, 60, 90, 120, 150)
    top_stack = []
    bot_stack = []
    c = line_len // 2
    for ang in angles:
        base_k = np.zeros((line_len, line_len), dtype=np.uint8)
        base_k[c, :] = 1
        rot = cv2.getRotationMatrix2D((c, c), ang, 1.0)
        k = (cv2.warpAffine(base_k, rot, (line_len, line_len)) > 0).astype(np.uint8)
        if k.sum() == 0:
            k[c, c] = 1
        top_stack.append(cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k))
        bot_stack.append(cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k))

    # 兼顾圆盘状斑点（霉斑/破洞）
    disk_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    top_stack.append(cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, disk_k))
    bot_stack.append(cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, disk_k))

    resp_bright = np.max(top_stack, axis=0).astype(np.float32)
    resp_dark = np.max(bot_stack, axis=0).astype(np.float32)

    # 2. 结合色彩饱和度异常先验（老照片划痕/褪色白斑往往低饱和度或极端亮度）
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    low_sat_bright = (hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 195)

    t_b = max(32.0, float(np.mean(resp_bright) + std_gain * np.std(resp_bright)))
    t_d = max(38.0, float(np.mean(resp_dark) + (std_gain + 0.4) * np.std(resp_dark)))

    cand = ((resp_bright > t_b) & (low_sat_bright | (resp_bright > t_b * 1.35))) | (resp_dark > t_d)
    cand_u8 = (cand.astype(np.uint8)) * 255

    # 3. 连通域去孤立小噪点
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cand_u8, connectivity=8)
    clean_mask = np.zeros_like(cand_u8)
    kept_regions = 0
    for lbl in range(1, num_labels):
        area = stats[lbl, cv2.CC_STAT_AREA]
        if area >= min_area:
            clean_mask[labels == lbl] = 255
            kept_regions += 1

    # 4. 适度闭运算连接断裂划痕并向外膨胀覆盖边缘过渡像素
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, close_k)
    if dilate_px > 0:
        dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        clean_mask = cv2.dilate(clean_mask, dil_k, iterations=1)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    res = ToolResult(
        status="success",
        tool_name="detect_scratch_mask",
        params_used={"line_len": line_len, "std_gain": std_gain, "min_area": min_area, "dilate_px": dilate_px},
        elapsed_ms=round(elapsed_ms, 2),
        mask=clean_mask,
        extra={"mask_ratio": round(float(np.mean(clean_mask > 0)), 4), "regions": kept_regions},
    )
    if log_path:
        append_execution_log(log_path, res)
    return res


def inpaint_telea(img_rgb: np.ndarray, mask: np.ndarray,
                  radius: int = 3, log_path: Optional[str] = None) -> ToolResult:
    """Telea (2004) 快速行进法（Fast Marching Method）修复。"""
    t0 = time.perf_counter()
    mask_u8 = ((mask > 0).astype(np.uint8)) * 255
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    out_bgr = cv2.inpaint(bgr, mask_u8, inpaintRadius=radius, flags=cv2.INPAINT_TELEA)
    out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    res = ToolResult(
        status="success",
        tool_name="inpaint_telea",
        params_used={"radius": radius},
        elapsed_ms=round(elapsed_ms, 2),
        image=out_rgb,
        mask=mask_u8,
        extra={"mask_ratio": round(float(np.mean(mask_u8 > 0)), 4)},
    )
    if log_path:
        append_execution_log(log_path, res)
    return res


def inpaint_ns(img_rgb: np.ndarray, mask: np.ndarray,
               radius: int = 3, log_path: Optional[str] = None) -> ToolResult:
    """Bertalmio (2001) 基于 Navier-Stokes 流体力学的偏微分方程图像修复。"""
    t0 = time.perf_counter()
    mask_u8 = ((mask > 0).astype(np.uint8)) * 255
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    out_bgr = cv2.inpaint(bgr, mask_u8, inpaintRadius=radius, flags=cv2.INPAINT_NS)
    out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    res = ToolResult(
        status="success",
        tool_name="inpaint_ns",
        params_used={"radius": radius},
        elapsed_ms=round(elapsed_ms, 2),
        image=out_rgb,
        mask=mask_u8,
        extra={"mask_ratio": round(float(np.mean(mask_u8 > 0)), 4)},
    )
    if log_path:
        append_execution_log(log_path, res)
    return res


def inpaint_criminisi(img_rgb: np.ndarray, mask: np.ndarray,
                      patch_size: int = 9, search_radius: int = 36,
                      max_iters: int = 1200, log_path: Optional[str] = None) -> ToolResult:
    """
    手写 Criminisi (2004) 样本块纹理合成修复算法（带局部窗口加速与优先权驱动）：
      - 置信项 C(p)：块内已知像素的平均置信度；
      - 数据项 D(p)：边界法向量与等照度线方向的投影强度，保证强结构边缘优先延展；
      - 优先权 P(p) = C(p) * D(p)，使用带掩膜局部模板匹配在周边完好区寻找最优纹理块。
    """
    t0 = time.perf_counter()
    h, w = img_rgb.shape[:2]
    half = patch_size // 2
    work = img_rgb.copy().astype(np.float32)
    target = (mask > 0).astype(np.uint8)  # 1 表示待修复区域
    confidence = (1.0 - target.astype(np.float32))

    # 用 Telea 提供初始平滑填充，仅用于稳定初始梯度估计，避免边界假梯度
    init_fill = cv2.cvtColor(
        cv2.inpaint(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), target * 255, 3, cv2.INPAINT_TELEA),
        cv2.COLOR_BGR2RGB,
    ).astype(np.float32)
    work[target == 1] = init_fill[target == 1]

    # 可用完整源块掩膜（源块中心必须完全不包含原始破损像素）
    k_patch = np.ones((patch_size, patch_size), dtype=np.uint8)
    invalid_source = cv2.dilate(target, k_patch, iterations=1) > 0
    # 边界安全裁边
    invalid_source[:half, :] = True
    invalid_source[h - half:, :] = True
    invalid_source[:, :half] = True
    invalid_source[:, w - half:] = True

    k3 = np.ones((3, 3), dtype=np.uint8)
    iters = 0

    while np.any(target) and iters < max_iters:
        iters += 1
        # 1. 提取当前待修复边界 front
        front = target - cv2.erode(target, k3, iterations=1)
        front[:half, :] = 0
        front[h - half:, :] = 0
        front[:, :half] = 0
        front[:, w - half:] = 0
        ys, xs = np.nonzero(front)
        if len(ys) == 0:
            break

        # 2. 计算整图灰度等照度线与目标掩膜边界法向量
        gray = cv2.cvtColor(np.clip(work, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        # 等照度线向量 = (-gy, gx)
        nx = cv2.Sobel(target.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        ny = cv2.Sobel(target.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        norm = np.sqrt(nx * nx + ny * ny) + 1e-6
        nx /= norm
        ny /= norm

        # 3. 批量计算所有边界点优先权 P(p) = C(p) * D(p)
        conf_map = cv2.boxFilter(confidence, ddepth=-1, ksize=(patch_size, patch_size), normalize=True)
        c_vals = conf_map[ys, xs]
        d_vals = np.abs(-gy[ys, xs] * nx[ys, xs] + gx[ys, xs] * ny[ys, xs]) + 0.001
        priorities = c_vals * d_vals
        best_idx = int(np.argmax(priorities))
        py, px = int(ys[best_idx]), int(xs[best_idx])

        # 4. 在局部搜索窗内，利用带掩膜 SSD 寻找最匹配的已知样本块
        patch_tpl = work[py - half:py + half + 1, px - half:px + half + 1]
        known_mask = (1 - target[py - half:py + half + 1, px - half:px + half + 1]).astype(np.float32)
        known_mask_3c = np.repeat(known_mask[:, :, None], 3, axis=2)

        y0 = max(0, py - search_radius - half)
        y1 = min(h, py + search_radius + half + 1)
        x0 = max(0, px - search_radius - half)
        x1 = min(w, px + search_radius + half + 1)

        roi = work[y0:y1, x0:x1]
        if roi.shape[0] < patch_size or roi.shape[1] < patch_size:
            target[py - half:py + half + 1, px - half:px + half + 1] = 0
            continue

        # 使用 OpenCV 掩膜 SQDIFF 计算加权平方差
        res_map = cv2.matchTemplate(roi, patch_tpl, cv2.TM_SQDIFF, mask=known_mask_3c)
        # 将不合法（含原始破损像素）的候选中心置为无穷大
        sub_invalid = invalid_source[y0 + half:y1 - half, x0 + half:x1 - half]
        if sub_invalid.shape != res_map.shape:
            mh = min(sub_invalid.shape[0], res_map.shape[0])
            mw = min(sub_invalid.shape[1], res_map.shape[1])
            res_map = res_map[:mh, :mw]
            sub_invalid = sub_invalid[:mh, :mw]

        res_map[sub_invalid] = np.inf
        if np.all(np.isinf(res_map)):
            # 若局部窗口无合法源块，保留 Telea 初值并标记完成
            target[py - half:py + half + 1, px - half:px + half + 1] = 0
            confidence[py - half:py + half + 1, px - half:px + half + 1] = float(c_vals[best_idx])
            continue

        min_loc = np.unravel_index(int(np.argmin(res_map)), res_map.shape)
        sy = y0 + half + int(min_loc[0])
        sx = x0 + half + int(min_loc[1])

        # 5. 将最优样本块复制到待修复空洞像素，并更新置信度与掩膜
        src_patch = work[sy - half:sy + half + 1, sx - half:sx + half + 1]
        t_patch = target[py - half:py + half + 1, px - half:px + half + 1] == 1
        dst_patch = work[py - half:py + half + 1, px - half:px + half + 1]
        dst_patch[t_patch] = src_patch[t_patch]

        conf_patch = confidence[py - half:py + half + 1, px - half:px + half + 1]
        conf_patch[t_patch] = float(c_vals[best_idx])
        target[py - half:py + half + 1, px - half:px + half + 1] = 0

    # 对极边缘残留像素用 Telea 兜底，保证零未填像素
    if np.any(target):
        rem_bgr = cv2.inpaint(
            cv2.cvtColor(ensure_uint8(work), cv2.COLOR_RGB2BGR),
            target * 255, 3, cv2.INPAINT_TELEA,
        )
        work = cv2.cvtColor(rem_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    out_rgb = ensure_uint8(work)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    res = ToolResult(
        status="success",
        tool_name="inpaint_criminisi",
        params_used={"patch_size": patch_size, "search_radius": search_radius},
        elapsed_ms=round(elapsed_ms, 2),
        image=out_rgb,
        mask=((mask > 0).astype(np.uint8)) * 255,
        extra={"iterations": iters, "mask_ratio": round(float(np.mean(mask > 0)), 4)},
    )
    if log_path:
        append_execution_log(log_path, res)
    return res


def inpaint_structure_aware(img_rgb: np.ndarray, mask: np.ndarray,
                            radius: int = 3, log_path: Optional[str] = None) -> ToolResult:
    """
    结构等照度线引导混合局部修复（纯传统算法，专为五官/交叉划痕优化）：
      1. 细划痕区采用紧半径 Telea FMM（radius=3），保持边界平滑无色溢；
      2. 对交叉核心区融合 Navier-Stokes 偏微分方程等照度线传播（与 Telea 距离自适应加权），
         既保持跨线边缘连续性，又彻底杜绝样本块算法误借用邻近深色发丝/眼眸块的伪影；
      3. 掩膜内部轻量高频微反差恢复，以划痕外环完好区域梯度为参考，消除“平涂塑料感”。
    """
    t0 = time.perf_counter()
    mask_u8 = ((mask > 0).astype(np.uint8)) * 255
    if not np.any(mask_u8):
        return ToolResult(
            status="success",
            tool_name="inpaint_structure_aware",
            params_used={"radius": radius},
            elapsed_ms=0.0,
            image=img_rgb.copy(),
            mask=mask_u8,
            extra={"mask_ratio": 0.0, "wide_hub_pixels": 0},
        )

    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    # 1. Telea FMM（局部灰度梯度加权）与 Navier-Stokes PDE（等照度线流体扩散）双法互补
    telea_rgb = cv2.cvtColor(cv2.inpaint(bgr, mask_u8, inpaintRadius=radius, flags=cv2.INPAINT_TELEA), cv2.COLOR_BGR2RGB)
    ns_rgb = cv2.cvtColor(cv2.inpaint(bgr, mask_u8, inpaintRadius=radius + 1, flags=cv2.INPAINT_NS), cv2.COLOR_BGR2RGB)

    # 2. 按距离变换自适应融合：划痕边缘贴近 Telea 防渗色，交叉核心增加 NS 等照度线权重保结构连贯
    dist = cv2.distanceTransform((mask_u8 > 0).astype(np.uint8), cv2.DIST_L2, 5)
    wide_px = int(np.sum(dist >= 2.5))
    ns_w = np.clip((dist - 1.0) / 3.5, 0.15, 0.55).astype(np.float32)
    ns_w = cv2.GaussianBlur(ns_w, (5, 5), 1.0)[:, :, None]
    work_f = telea_rgb.astype(np.float32) * (1.0 - ns_w) + ns_rgb.astype(np.float32) * ns_w

    # 3. 接缝带保边 C1 连续平滑（仅作用于掩膜外围 2px 过渡带，消除接缝阶跃，防止后续反卷积产生竖向割裂线）
    work_u8 = ensure_uint8(work_f)
    m_bin = (mask_u8 > 0).astype(np.uint8)
    k_seam = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    seam_band = (cv2.dilate(m_bin, k_seam, iterations=1) - cv2.erode(m_bin, np.ones((3, 3), dtype=np.uint8), iterations=1))
    seam_band = (seam_band > 0).astype(np.float32)
    seam_w = cv2.GaussianBlur(seam_band, (5, 5), 1.0)[:, :, None]
    smooth_seam = cv2.bilateralFilter(work_u8, d=5, sigmaColor=28, sigmaSpace=3.5).astype(np.float32)
    out_rgb = ensure_uint8(work_f * (1.0 - 0.65 * seam_w) + smooth_seam * (0.65 * seam_w))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    res = ToolResult(
        status="success",
        tool_name="inpaint_structure_aware",
        params_used={"radius": radius, "wide_hub_pixels": wide_px, "seam_blend": True},
        elapsed_ms=round(elapsed_ms, 2),
        image=out_rgb,
        mask=mask_u8,
        extra={"mask_ratio": round(float(np.mean(mask_u8 > 0)), 4), "wide_hub_pixels": wide_px},
    )
    if log_path:
        append_execution_log(log_path, res)
    return res


def detect_high_damage_rois(mask: np.ndarray,
                            min_half_width: float = 3.2,
                            pad_scale: float = 2.6,
                            min_crop_size: int = 192,
                            max_crop_size: int = 320,
                            max_rois: int = 2) -> list:
    """
    自动定位传统插值最易丢失语义细节的“高损核心 ROI”（多线划痕交叉点、宽破洞或用户手涂区），
    供可选 Stage 7 局部掩膜语义精修精准裁剪（严格限制局部窗口，绝不重绘整图）。
    返回列表元素：{"bbox": (x0, y0, x1, y1), "mask_pixels": int, "max_half_width": float, "severity": float}
    """
    h, w = mask.shape[:2]
    m_bin = (mask > 0).astype(np.uint8)
    if not np.any(m_bin):
        return []

    dist = cv2.distanceTransform(m_bin, cv2.DIST_L2, 5)
    nz_dist = dist[m_bin > 0]
    # 自适应局部宽核心阈值：仅抓取真正的“多线交叉宽节点”或“宽大破洞”，不把整条细划痕连成全图大框
    if min_half_width >= 2.0:
        adaptive_th = max(float(min_half_width), float(np.percentile(nz_dist, 92)))
        hubs = (dist >= adaptive_th).astype(np.uint8)
    else:
        # 手动画笔模式：直接使用全部手涂掩膜
        hubs = m_bin.copy()

    if not np.any(hubs):
        hubs = (dist >= max(1.8, float(np.percentile(nz_dist, 95)))).astype(np.uint8)
    if not np.any(hubs):
        return []

    # 轻度聚合极近邻节点（15px 椭圆核，避免跨区合并成整图）
    k_group = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    grouped = cv2.dilate(hubs, k_group, iterations=1)
    num_l, labels, _, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)

    candidates = []
    for lbl in range(1, num_l):
        core_comp = (labels == lbl) & (hubs > 0)
        core_px = int(np.sum(core_comp))
        if core_px < 12:
            continue
        ys, xs = np.nonzero(core_comp)
        bx0, bx1 = int(xs.min()), int(xs.max()) + 1
        by0, by1 = int(ys.min()), int(ys.max()) + 1
        bw, bh = bx1 - bx0, by1 - by0
        # 以距离变换极大值（最厚重交叉中心）作为窗口质心
        peak_idx = int(np.argmax(dist[ys, xs]))
        cx, cy = float(xs[peak_idx]), float(ys[peak_idx])
        side = int(np.clip(max(min_crop_size, max(bw, bh) * pad_scale), min_crop_size, min(max_crop_size, h, w)))
        x0 = int(np.clip(round(cx - side / 2.0), 0, max(0, w - side)))
        y0 = int(np.clip(round(cy - side / 2.0), 0, max(0, h - side)))
        x1 = min(w, x0 + side)
        y1 = min(h, y0 + side)
        local_mask_px = int(np.sum(m_bin[y0:y1, x0:x1] > 0))
        max_d = float(np.max(dist[core_comp]))
        candidates.append({
            "bbox": (x0, y0, x1, y1),
            "center": (int(round(cx)), int(round(cy))),
            "mask_pixels": local_mask_px,
            "core_pixels": core_px,
            "max_half_width": round(max_d, 2),
            "severity": round(core_px * (1.0 + max_d * 0.6), 1),
        })

    # 按严重度排序，并抑制高度重叠的重复窗口（IoU > 0.35 去重）
    candidates.sort(key=lambda d: d["severity"], reverse=True)
    selected = []
    for cand in candidates:
        ax0, ay0, ax1, ay1 = cand["bbox"]
        overlap = False
        for kept in selected:
            kx0, ky0, kx1, ky1 = kept["bbox"]
            ix0, iy0 = max(ax0, kx0), max(ay0, ky0)
            ix1, iy1 = min(ax1, kx1), min(ay1, ky1)
            inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            area_a = max(1, (ax1 - ax0) * (ay1 - ay0))
            if inter / float(area_a) > 0.35:
                overlap = True
                break
        if not overlap:
            selected.append(cand)
        if len(selected) >= max_rois:
            break
    return selected
