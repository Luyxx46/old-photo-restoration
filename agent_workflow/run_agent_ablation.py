# -*- coding: utf-8 -*-
"""
agent_workflow/run_agent_ablation.py
====================================
挑战题测试任务与 3 组核心 Prompt 消融对比实验脚本：
  - 在 10 组多样化测试图像（涵盖 6 大场景 × 多种复合/单类退化）上，对比：
      1. 原始退化图像 (Degraded)
      2. 单一传统算法基线 (Single_Tool_Baseline)
      3. Prompt Group A：朴素零样本 Agent（无物理逆序、无 RAG、无反思）
      4. Prompt Group B：CoT + 物理逆序 + RAG Agent（单轮无反思）
      5. Prompt Group C：完整 4-Agent + RAG + 评价反思回滚闭环（2 轮优化）
  - 自动输出 CSV 汇总表与高清对比柱状图（供实验报告、论文与答辩 PPT 直接使用）。

使用方法：
  1. 配置 DeepSeek API Key（环境变量 DEEPSEEK_API_KEY 或通过软件 UI 填写保存到 agent_config.json）；
  2. 运行：python agent_workflow/run_agent_ablation.py
"""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from agent_workflow.llm_client import load_api_config
from agent_workflow.orchestrator import OldPhotoAgentWorkflow
from core_algorithms.color_restore import color_gray_world
from core_algorithms.demo_loader import load_demo_case
from core_algorithms.metrics import evaluate_image

OUT_DIR = os.path.join(BASE_DIR, "results", "agent_ablation")
os.makedirs(OUT_DIR, exist_ok=True)


TEST_SUITE = [
    ("海岸灯塔", "复合混合损伤", "中度", "全面清晰修复这张受损老照片，去除划痕噪点和泛黄，不要抹糊建筑细节"),
    ("海岸灯塔", "复合混合损伤", "重度", "这是一张严重老化的灯塔照片，请彻底去除划痕和颗粒并恢复蓝天白塔质感"),
    ("彩椒", "复合混合损伤", "中度", "修复彩椒旧照片的泛黄、噪声与划痕，还原自然鲜艳色彩"),
    ("摄影师", "复合混合损伤", "中度", "修复经典黑白摄影师照片的划痕和噪点，保留人物与三脚架锐利轮廓"),
    ("城市街景", "复合混合损伤", "中度", "街景建筑纹理复杂，请在去噪补痕的同时严格保护瓦片与雕花清晰度"),
    ("高清人像", "复合混合损伤", "中度", "修复人像旧照的划痕与氧化泛黄，保留自然肤色与五官真实感"),
    ("植物园", "泛黄与褪色", "重度", "去除植物园照片的严重泛黄和暗角，恢复鲜活通透的光影层次"),
    ("彩椒", "混合噪声", "重度", "去除严重椒盐和高斯混合噪声，同时不要让表面边缘变糊"),
    ("城市街景", "失焦模糊", "中度", "消除建筑街景的失焦模糊，注意不要产生明显振铃波纹"),
    ("高清人像", "划痕与霉斑", "重度", "精准检测并修补人像上的交叉划痕，尽量不损伤正常五官"),
]


def main():
    cfg_path = os.path.join(BASE_DIR, "agent_config.json")
    for cand in (
        cfg_path,
        os.path.join(BASE_DIR, "dist", "旧照片复原系统_v3.1", "agent_config.json"),
        os.path.join(BASE_DIR, "dist", "旧照片复原系统", "agent_config.json"),
    ):
        if os.path.exists(cand):
            cfg_path = cand
            break
    api_cfg = load_api_config(cfg_path)
    print(f"当前运行模式: {api_cfg.provider_display_name() + ' 在线大模型 (' + api_cfg.model + ')' if api_cfg.has_llm() else '离线仿真自检模式（配置任意兼容模型 API Key 后即切换在线大模型）'}")

    rows = []
    for idx, (demo, kind, lvl, instruction) in enumerate(TEST_SUITE, start=1):
        case = load_demo_case(demo, kind, lvl, max_side=560)
        deg, gt, psf = case["degraded"], case["reference"], case["psf_gt"]
        tag = f"T{idx:02d}_{demo}_{lvl}{kind[:2]}"
        print(f"[{idx:02d}/10] 测试 {tag} ...")

        # 0. 退化原图
        m_deg = evaluate_image(deg, gt)
        rows.append({"Case": tag, "Method": "0_Degraded", "Rounds": 0, **m_deg})

        # 1. 单一传统算法基线（仅做白平衡校色，模拟无规划单工具）
        single_img = color_gray_world(deg).image
        m_sin = evaluate_image(single_img, gt)
        rows.append({"Case": tag, "Method": "1_Single_Tool", "Rounds": 1, **m_sin})

        # 2. 三组 Prompt 消融对比（Group A / Group B / Group C）
        for grp, mlabel, rmax in [
            ("group_a", "2_Prompt_A_ZeroShot", 1),
            ("group_b", "3_Prompt_B_CoT_RAG", 1),
            ("group_c", "4_Prompt_C_4Agent_Reflect", 2),
        ]:
            wf = OldPhotoAgentWorkflow(api_cfg, work_dir=os.path.join(OUT_DIR, "sessions"))
            res = wf.run(
                user_instruction=instruction,
                image_rgb=deg,
                reference_rgb=gt,
                psf_hint=psf,
                prompt_group=grp,
                max_rounds=rmax,
            )
            m_out = evaluate_image(res["final_image"], gt)
            rows.append({
                "Case": tag,
                "Method": mlabel,
                "Rounds": len(res["rounds"]),
                "ElapsedMs": res["total_elapsed_ms"],
                **m_out,
            })

    df = pd.DataFrame(rows)
    csv_path = os.path.join(OUT_DIR, "agent_prompt_ablation_10cases.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    summary = df.groupby("Method")[["PSNR", "SSIM", "DeltaE2000", "EdgeClarity", "ColorCast_K"]].mean().round(3)
    print("\n=== 10 组测试图 3 组 Prompt 消融对比均值 ===")
    print(summary.to_string())

    # 绘制高清对比图
    order = ["0_Degraded", "1_Single_Tool", "2_Prompt_A_ZeroShot", "3_Prompt_B_CoT_RAG", "4_Prompt_C_4Agent_Reflect"]
    labels = ["退化原图", "单算法基线", "Prompt A\n(零样本)", "Prompt B\n(CoT+RAG)", "Prompt C\n(4-Agent反思)"]
    colors = ["#94A3B8", "#F59E0B", "#EF4444", "#3B82F6", "#10B981"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    for ax, col, title in zip(
        axes,
        ["PSNR", "SSIM", "EdgeClarity"],
        ["平均 PSNR (dB) ↑", "平均 SSIM ↑", "平均抗噪边缘清晰度 ↑"],
    ):
        vals = [float(summary.loc[m, col]) for m in order]
        bars = ax.bar(range(len(order)), vals, color=colors, width=0.62, edgecolor="white")
        for b, v in zip(bars, vals):
            fmt = f"{v:.3f}" if col == "SSIM" else f"{v:.1f}"
            ax.text(b.get_x() + b.get_width() / 2.0, v + max(vals) * 0.02, fmt,
                    ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0F172A")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(labels, fontsize=8.5, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold", color="#0F172A", pad=8)
        ax.set_ylim(0, max(vals) * 1.18)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.2)
    fig_path = os.path.join(OUT_DIR, "agent_ablation_comparison.png")
    plt.savefig(fig_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"\n消融实验报表与图表已保存至: {OUT_DIR}")


if __name__ == "__main__":
    main()
