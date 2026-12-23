# -*- coding: utf-8 -*-
"""
run_all_benchmarks.py
=====================
重构并扩充原 MATLAB 的 runTests.m 与 compareLines.m：
  1. compare_lines_ablation()：在原软件 4 张经典图（灯塔/彩椒/摄影师/街景）重度划痕上，
     对比“仅单线判据”与“单线+交叉线联合判据”的检出像素数、PSNR、SSIM；
  2. run_full_benchmarks()：在 4 张经典图 × 5 类损伤（划痕/泛黄/噪声/失焦模糊/复合）× 3 程度（轻/中/重）
     共 60 组实验上运行可配置五阶段流水线，输出完整全参考+无参考 CSV 评测表；
  3. verify_agent_session()：验证第二阶段 Agent-Ready 工具调用会话（含诊断、工具执行与回滚）。
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from agent_bridge.tool_registry import RestorationAgentSession, export_mcp_schemas_json
from core_algorithms.base import imwrite_rgb
from core_algorithms.demo_loader import DAMAGE_KINDS, load_demo_case
from core_algorithms.inpainting import detect_scratch_crossline, inpaint_telea
from core_algorithms.metrics import evaluate_image
from pipeline import run_configurable_pipeline

OUT_DIR = os.path.join(BASE_DIR, "results", "refactored_benchmarks")
os.makedirs(OUT_DIR, exist_ok=True)


def compare_lines_ablation() -> pd.DataFrame:
    """重构原 compareLines.m：重度划痕下单线判据 vs 单线+交叉线联合判据消融实验。"""
    photos = ["海岸灯塔", "彩椒", "摄影师", "城市街景"]
    rows = []
    for name in photos:
        case = load_demo_case(name, "划痕与霉斑", "重度", max_side=640)
        deg, gt = case["degraded"], case["reference"]
        m_deg = evaluate_image(deg, gt)

        r_single = detect_scratch_crossline(deg, sensitivity=38, allow_cross=False)
        y_single = inpaint_telea(deg, r_single.mask, radius=4).image
        ms = evaluate_image(y_single, gt)

        r_both = detect_scratch_crossline(deg, sensitivity=38, allow_cross=True)
        y_both = inpaint_telea(deg, r_both.mask, radius=4).image
        mb = evaluate_image(y_both, gt)

        rows.append({
            "照片": name,
            "退化PSNR": m_deg["PSNR"],
            "单线修补像素": int(np.sum(r_single.mask > 0)),
            "单线PSNR": ms["PSNR"],
            "单线SSIM": ms["SSIM"],
            "联合修补像素": int(np.sum(r_both.mask > 0)),
            "联合PSNR": mb["PSNR"],
            "联合SSIM": mb["SSIM"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "交叉线消融对照_重构版.csv"), index=False, encoding="utf-8-sig")
    return df


def run_full_benchmarks() -> pd.DataFrame:
    """重构并扩充原 runTests.m：4 图 × 5 损伤 × 3 程度 = 60 组全量评测。"""
    photos = ["海岸灯塔", "彩椒", "摄影师", "城市街景"]
    levels = ["轻度", "中度", "重度"]
    rows = []

    for name in photos:
        for kind in DAMAGE_KINDS:
            for lvl in levels:
                case = load_demo_case(name, kind, lvl, max_side=640)
                deg, gt = case["degraded"], case["reference"]
                res = run_configurable_pipeline(
                    degraded_rgb=deg,
                    config=case["preset"],
                    reference_rgb=gt,
                    psf_hint=case["psf_gt"],
                )
                m0 = res["checkpoints"][0]["metrics"]
                m1 = res["final_metrics"]
                rows.append({
                    "照片": name,
                    "损伤类型": kind,
                    "程度": lvl,
                    "修补像素数": int(np.sum(res["scratch_mask_used"] > 0)),
                    "耗时ms": res["total_elapsed_ms"],
                    "修复前PSNR": m0["PSNR"],
                    "修复后PSNR": m1["PSNR"],
                    "PSNR增益": round(m1["PSNR"] - m0["PSNR"], 2),
                    "修复前SSIM": m0["SSIM"],
                    "修复后SSIM": m1["SSIM"],
                    "修复前MAE": m0["MAE"],
                    "修复后MAE": m1["MAE"],
                    "修复前DeltaE": m0["DeltaE2000"],
                    "修复后DeltaE": m1["DeltaE2000"],
                    "修复后色偏K": m1["ColorCast_K"],
                })
                if name == "海岸灯塔" and kind == "复合混合损伤" and lvl == "重度":
                    imwrite_rgb(os.path.join(OUT_DIR, "灯塔_重度复合_修复前.png"), deg)
                    imwrite_rgb(os.path.join(OUT_DIR, "灯塔_重度复合_修复后.png"), res["final_image"])
                    imwrite_rgb(os.path.join(OUT_DIR, "灯塔_重度复合_划痕掩膜.png"),
                                np.repeat(res["scratch_mask_used"][:, :, None], 3, axis=2))
        print(f"已完成样图评测: {name}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "全部60组实验_重构版.csv"), index=False, encoding="utf-8-sig")
    return df


def verify_agent_session():
    """验证第二阶段 Agent 工具调用接口、Checkpoint 回滚与 MCP Schema 导出。"""
    export_mcp_schemas_json(os.path.join(BASE_DIR, "agent_bridge", "mcp_tool_schemas.json"))
    sample_in = os.path.join(OUT_DIR, "灯塔_重度复合_修复前.png")
    ref_in = os.path.join(BASE_DIR, "旧照片复原", "MATLAB", "实验图片", "参考图1.png")
    sess = RestorationAgentSession(sample_in, work_dir=os.path.join(OUT_DIR, "agent_demo"), reference_path=ref_in)
    d = sess.invoke("diagnose_image")
    r1 = sess.invoke("denoise_amf", {"s_max": 5})
    r2 = sess.invoke("detect_and_inpaint_scratches", {"sensitivity": 38, "allow_cross": True, "method": "telea"})
    r3 = sess.invoke("denoise_continuous", {"method": "nlm", "strength": 7.5})
    r4 = sess.invoke("restore_color", {"method": "hybrid"})
    # 模拟反思回滚到 ckpt_3 再换用 gray_world
    rb = sess.invoke("rollback_checkpoint", {"target_state_id": "ckpt_3"})
    r4_alt = sess.invoke("restore_color", {"method": "gray_world"})
    print("\n=== Agent-Ready 会话与反思回滚自检 ===")
    print(f"初始诊断检出退化项数: {len(d['diagnosis']['detected_degradations'])}")
    print(f"ckpt_4 (hybrid)     -> PSNR={r4['metrics']['PSNR']:.2f} dB, SSIM={r4['metrics']['SSIM']:.4f}")
    print(f"回滚至 {rb['rolled_back_to']} 后切换 gray_world -> PSNR={r4_alt['metrics']['PSNR']:.2f} dB, SSIM={r4_alt['metrics']['SSIM']:.4f}")


if __name__ == "__main__":
    print("1. 运行交叉线判据消融实验 (compare_lines_ablation)...")
    df_cross = compare_lines_ablation()
    print(df_cross.to_string(index=False))

    print("\n2. 运行 60 组全量基准测试 (run_full_benchmarks)...")
    df_all = run_full_benchmarks()
    summary = df_all.groupby(["损伤类型", "程度"])[["修复前PSNR", "修复后PSNR", "PSNR增益", "修复前SSIM", "修复后SSIM"]].mean().round(3)
    print("\n=== 60 组实验均值汇总 ===")
    print(summary.to_string())

    print("\n3. 验证 Agent-Ready 工具调用与回滚会话...")
    verify_agent_session()
    print(f"\n全部重构评测成果已保存至: {OUT_DIR}")
