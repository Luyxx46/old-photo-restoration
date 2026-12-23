# -*- coding: utf-8 -*-
"""
agent_workflow/orchestrator.py
==============================
4-Agent 旧照片自主修复工作流引擎（DeepSeek 驱动 + 本地 RAG 知识库 + 反思回滚闭环）。

完整工作流：
  1. 主控调度 Agent (Orchestrator)  ：解析自然语言需求、偏好与约束；
  2. 图像诊断 Agent (Diagnosis)     ：调用 diagnose_image（+可选 VLM）产出结构化退化诊断单；
  3. 规划执行 Agent (Planner + RAG) ：检索传统 DIP 知识库，动态编排工具链并真实调用传统工具；
  4. 评价反思 Agent (Evaluator)     ：调用 evaluate_state + inspect_artifacts 检查伪影与指标，
                                      若不达标则自动触发 rollback_checkpoint + 调参/换算法（1~3 轮）。

支持 3 组 Prompt 消融模式（直接对标挑战题评分点）：
  - "group_a" : 朴素零样本（无物理逆序、无 RAG、单轮无反思）
  - "group_b" : CoT + 物理逆序 + RAG 知识库（单轮无反思）
  - "group_c" : 完整 4-Agent + RAG + 评价反思回滚闭环（默认推荐，1~3 轮优化）
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from agent_bridge.tool_registry import MCP_TOOL_SCHEMAS, RestorationAgentSession
from agent_workflow.llm_client import AgentApiConfig, DeepSeekAgentClient
from core_algorithms.base import _json_safe
from rag_knowledge.retriever import DipRagRetriever


def _get_resource_root() -> str:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return str(sys._MEIPASS)
    return BASE_DIR


def _read_prompt(filename: str) -> str:
    p = os.path.join(_get_resource_root(), "agent_prompts", filename)
    with open(p, "r", encoding="utf-8") as f:
        return f.read().strip()


class OldPhotoAgentWorkflow:
    """4-Agent 旧照片自主修复编排器（支持 DeepSeek 真实推理 + 无 Key 离线仿真校验）。"""

    def __init__(self, api_cfg: AgentApiConfig, work_dir: str):
        self.api_cfg = api_cfg
        self.work_dir = work_dir
        self.client = DeepSeekAgentClient(api_cfg)
        self.rag = DipRagRetriever(os.path.join(_get_resource_root(), "rag_knowledge"))

        self.p_orch = _read_prompt("01_orchestrator.md")
        self.p_diag = _read_prompt("02_diagnosis.md")
        self.p_plan_c = _read_prompt("03_planner_rag.md")
        self.p_eval = _read_prompt("04_evaluator_critic.md")
        self.p_plan_a = _read_prompt("ablation_group_a_zeroshot.md")

    def _offline_parse_goal(self, instruction: str, max_rounds: int) -> Dict[str, Any]:
        low = instruction.lower()
        color_style = "vintage_mild" if ("复古" in instruction or "不要过度去黄" in instruction) else "natural"
        sharp_p = "high" if ("清晰" in instruction or "细节" in instruction or "锐" in instruction) else "balanced"
        focus = ["all"]
        if "只" in instruction or "仅" in instruction:
            f_list = []
            if "划痕" in instruction or "折痕" in instruction:
                f_list.append("scratches")
            if "噪" in instruction or "颗粒" in instruction:
                f_list.append("noise")
            if "黄" in instruction or "色" in instruction:
                f_list.append("color")
            if "模糊" in instruction or "清晰" in instruction:
                f_list.append("blur")
            if f_list:
                focus = f_list
        return {
            "user_goal_summary": instruction.strip() or "全面修复老照片并保持自然清晰度",
            "focus_tasks": focus,
            "color_style": color_style,
            "sharpness_priority": sharp_p,
            "max_rounds": max_rounds,
            "constraints": ["仅使用纯传统数字图像处理算法", "保留真实纹理防止油画涂抹"],
        }

    def _offline_diagnose(self, raw_diag: Dict[str, Any]) -> Dict[str, Any]:
        f = raw_diag["features"]
        degs = {
            "impulse_noise": "high" if f["impulse_ratio"] > 0.03 else ("medium" if f["impulse_ratio"] > 0.005 else "none"),
            "scratches": "high" if f["scratch_ratio"] > 0.015 else ("medium" if f["scratch_ratio"] > 0.004 else "none"),
            "gaussian_noise": "high" if f["gaussian_sigma"] > 12 else ("medium" if f["gaussian_sigma"] > 4.5 else "none"),
            "blur": "medium" if f["laplacian_var"] < 180 or f["impulse_ratio"] > 0.005 else "none",
            "color_fading": "high" if (f["color_cast_K"] > 1.8 or abs(f["lab_b_mean"]) > 18) else (
                "medium" if (f["color_cast_K"] > 1.15 or f["dynamic_range_5_95"] < 150) else "none"
            ),
        }
        q_terms = ["物理逆序", "防涂抹"]
        if degs["scratches"] != "none":
            q_terms.append("划痕 交叉线 telea")
        if degs["gaussian_noise"] != "none":
            q_terms.append("nlm 参数安全")
        if degs["color_fading"] != "none":
            q_terms.append("泛黄 校色 hybrid")
        return {
            "degradation_summary": f"定量特征检出高斯噪声σ={f['gaussian_sigma']}、脉冲比={f['impulse_ratio']*100:.2f}%、划痕比={f['scratch_ratio']*100:.2f}%、色偏K={f['color_cast_K']}。",
            "degradations": degs,
            "primary_risks": ["连续去噪过强易引发油画涂抹", "未先去划痕直接反卷积易产生振铃"],
            "rag_query": " ".join(q_terms),
        }

    def _offline_plan(self, goal: Dict[str, Any], diag_out: Dict[str, Any], raw_diag: Dict[str, Any],
                      prompt_group: str, round_idx: int, feedback: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        f = raw_diag["features"]
        degs = diag_out["degradations"]
        steps: List[Dict[str, Any]] = []

        if prompt_group == "group_a":
            # 朴素基线：演示无物理先验时易偏激的参数（较高 NLM 且无 detail_preserve、未开交叉线）
            if degs["color_fading"] != "none":
                steps.append({"tool_name": "restore_color", "arguments": {"method": "msrcr", "strength_pct": 100}, "purpose": "尝试校色"})
            if degs["gaussian_noise"] != "none" or degs["impulse_noise"] != "none":
                steps.append({"tool_name": "denoise_continuous", "arguments": {"method": "nlm", "strength": 11.0, "detail_preserve": 0.0}, "purpose": "直接强去噪"})
            if degs["scratches"] != "none":
                steps.append({"tool_name": "detect_and_inpaint_scratches", "arguments": {"sensitivity": 30, "allow_cross": False, "method": "telea"}, "purpose": "去除划痕"})
            return {"reasoning": "零样本直接调用基础工具（无物理逆序与参数约束）", "rag_rules_applied": [], "steps": steps}

        if round_idx == 1:
            if degs["impulse_noise"] != "none":
                steps.append({"tool_name": "denoise_amf", "arguments": {"s_max": 5}, "purpose": "第一顺位清除脉冲/灰尘噪点"})
            if degs["scratches"] != "none":
                steps.append({"tool_name": "detect_and_inpaint_scratches", "arguments": {"sensitivity": 38, "allow_cross": True, "method": "telea"}, "purpose": "第二顺位启用交叉线判据修复划痕"})
            if degs["gaussian_noise"] != "none":
                h_est = round(float(np.clip(f["gaussian_sigma"] * 0.48, 3.8, 7.2)), 1)
                steps.append({"tool_name": "denoise_continuous", "arguments": {"method": "nlm", "strength": h_est, "detail_preserve": 0.42}, "purpose": "第三顺位保纹理防涂抹去噪"})
            if degs["blur"] != "none":
                steps.append({"tool_name": "deblur_or_sharpen", "arguments": {"method": "rl", "sigma": 1.35, "num_iter": 6}, "purpose": "第四顺位阻尼 R-L 反卷积恢复清晰度"})
            if degs["color_fading"] != "none":
                pct = 55 if goal.get("color_style") == "vintage_mild" else 84
                steps.append({"tool_name": "restore_color", "arguments": {"method": "hybrid", "strength_pct": pct}, "purpose": "第五顺位消除泛黄与暗角"})
            fg = 1.35 if goal.get("sharpness_priority") == "high" else 1.15
            steps.append({"tool_name": "enhance_multiscale_detail", "arguments": {"fine_gain": fg, "mid_gain": 0.45, "noise_gate": 2.6}, "purpose": "第六顺位终末导向滤波精修边缘细节"})
            return {
                "reasoning": "严格遵循 RAG 物理逆序规则（AMF→交叉线补洞→保纹理NLM→R-L→混合校色→导向清晰度精修）。",
                "rag_rules_applied": ["01_physical_order.md", "02_algorithm_routing.md", "03_param_safe_bounds.md"],
                "steps": steps,
            }

        # Round 2 反思优化（离线模式）：针对反馈调整后半段参数
        art_names = [a.get("artifact", "") for a in (feedback or {}).get("raw_artifacts", [])]
        if "residual_scratches" in art_names:
            steps.append({"tool_name": "detect_and_inpaint_scratches", "arguments": {"sensitivity": 52, "allow_cross": True, "method": "telea"}, "purpose": "反思提敏补全残余划痕"})
        steps.append({"tool_name": "denoise_continuous", "arguments": {"method": "nlm", "strength": 4.2, "detail_preserve": 0.50}, "purpose": "反思下调 NLM 强度并提高边缘纹理回注"})
        steps.append({"tool_name": "deblur_or_sharpen", "arguments": {"method": "rl", "sigma": 1.25, "num_iter": 5}, "purpose": "温和反卷积避免振铃"})
        pct = 55 if goal.get("color_style") == "vintage_mild" else 88
        steps.append({"tool_name": "restore_color", "arguments": {"method": "gray_world" if "residual_color_cast" in art_names else "hybrid", "strength_pct": pct}, "purpose": "反思优化校色还原度"})
        steps.append({"tool_name": "enhance_multiscale_detail", "arguments": {"fine_gain": 1.38, "mid_gain": 0.50, "noise_gate": 2.8}, "purpose": "终末清晰度精修强化"})
        return {
            "reasoning": "根据 Evaluator 反思意见回滚后，下调去噪涂抹并提升清晰度精修与划痕灵敏度。",
            "rag_rules_applied": ["04_artifact_playbook.md"],
            "steps": steps,
        }

    def run(
        self,
        user_instruction: str,
        image_rgb: Optional[np.ndarray] = None,
        image_path: Optional[str] = None,
        reference_rgb: Optional[np.ndarray] = None,
        reference_path: Optional[str] = None,
        psf_hint: Optional[np.ndarray] = None,
        prompt_group: str = "group_c",
        max_rounds: int = 2,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """执行完整多智能体旧照片自主修复闭环。"""
        t_start = time.perf_counter()
        use_live_llm = self.api_cfg.has_llm()
        provider_label = self.api_cfg.provider_display_name()
        mode_tag = "llm_live" if use_live_llm else "offline_simulation"

        if prompt_group in ("group_a", "group_b"):
            max_rounds = 1
        max_rounds = int(np.clip(max_rounds, 1, 3))

        sess = RestorationAgentSession(
            image_path=image_path,
            work_dir=self.work_dir,
            reference_path=reference_path,
            image_rgb=image_rgb,
            reference_rgb=reference_rgb,
            psf_hint=psf_hint,
            api_cfg=self.api_cfg,
        )

        timeline: List[Dict[str, Any]] = []

        def emit(agent: str, title: str, detail: Any, round_no: int = 0, elapsed_ms: float = 0.0):
            item = {
                "agent": agent,
                "title": title,
                "detail": detail,
                "round": round_no,
                "elapsed_ms": round(elapsed_ms, 1),
                "state_id": sess.current_state_id,
                "timestamp": time.strftime("%H:%M:%S"),
            }
            timeline.append(item)
            if progress_cb:
                try:
                    progress_cb(item)
                except Exception:
                    pass

        # ==================== 1. 主控调度 Agent：意图解析 ====================
        if use_live_llm:
            goal, ms = self.client.chat_json(
                self.p_orch,
                f"用户自然语言指令：{user_instruction}\n允许最大优化轮次：{max_rounds}。请输出任务约束 JSON。",
            )
        else:
            goal = self._offline_parse_goal(user_instruction, max_rounds)
            ms = 1.0
        emit("Orchestrator", "意图解析与约束拆解", goal, round_no=0, elapsed_ms=ms)

        # ==================== 2. 图像诊断 Agent：定量特征 + 真实 VLM 看图 ====================
        raw_diag_res = sess.invoke("diagnose_image", {"state_id": "ckpt_0"})
        raw_diag = raw_diag_res["diagnosis"]
        vlm_desc = self.client.describe_image_with_vlm(
            sess.checkpoints["ckpt_0"],
            "请仔细观察这张受损老照片，简明描述：① 画面主体与人物/场景特征；② 肉眼可见的损伤位置（特别指出划痕是否压在人脸眼睛、嘴唇等关键五官上）；③ 整体偏色、噪点与清晰度观感。不超过 90 字。",
        )
        if use_live_llm:
            diag_user = f"定量诊断特征：\n{json.dumps(raw_diag, ensure_ascii=False, indent=2)}"
            if vlm_desc:
                diag_user += f"\n\n多模态视觉模型看图观察（{self.api_cfg.vlm_display_label()}）：\n{vlm_desc}"
            diag_out, ms = self.client.chat_json(self.p_diag, diag_user)
        else:
            diag_out = self._offline_diagnose(raw_diag)
            ms = 2.0
        if vlm_desc:
            diag_out["vlm_observation"] = vlm_desc
        emit("Diagnosis", "退化定量诊断与风险评估" + ("（含 VLM 看图）" if vlm_desc else ""), diag_out, round_no=0, elapsed_ms=ms)

        # ==================== 3. RAG 传统 DIP 知识库检索 ====================
        rag_hits: List[Dict[str, str]] = []
        if prompt_group != "group_a":
            rag_query = diag_out.get("rag_query") or f"{user_instruction} 物理逆序 参数安全"
            rag_hits = self.rag.retrieve(rag_query, top_k=3)
            emit("RAG", f"知识库命中 {len(rag_hits)} 条传统 DIP 规则",
                 [{"source": h["source"], "score": h["score"]} for h in rag_hits], round_no=0, elapsed_ms=1.5)

        # ==================== 4. 规划执行 ↔ 评价反思回滚闭环 ====================
        best_state_id = "ckpt_0"
        best_score = -1e9
        round_records: List[Dict[str, Any]] = []
        last_feedback: Optional[Dict[str, Any]] = None

        for round_idx in range(1, max_rounds + 1):
            # 若上一轮反思要求回滚，先执行真实回滚
            if last_feedback and last_feedback.get("rollback_to"):
                rb_target = str(last_feedback["rollback_to"])
                if rb_target in sess.checkpoints:
                    rb_res = sess.invoke("rollback_checkpoint", {"target_state_id": rb_target})
                    emit("Orchestrator", f"Round {round_idx} 触发回滚至 {rb_target}", rb_res, round_no=round_idx)

            # 如处于反思轮且启用 RAG，追加检索伪影排障手册
            round_rag = list(rag_hits)
            if round_idx > 1 and last_feedback and prompt_group == "group_c":
                fb_query = "伪影 回滚 " + " ".join(last_feedback.get("artifacts_found", [])) + " " + last_feedback.get("improvement_instructions", "")
                extra_hits = self.rag.retrieve(fb_query, top_k=2)
                for eh in extra_hits:
                    if eh["source"] not in [x["source"] for x in round_rag]:
                        round_rag.append(eh)

            # 4a. Planner 动态规划工具调用序列
            if use_live_llm:
                sys_p = self.p_plan_a if prompt_group == "group_a" else self.p_plan_c
                plan_input = {
                    "round": round_idx,
                    "current_state_id": sess.current_state_id,
                    "user_goal": goal,
                    "diagnosis": diag_out,
                    "raw_features": raw_diag["features"],
                }
                if prompt_group != "group_a":
                    plan_input["rag_knowledge"] = [h["content"] for h in round_rag]
                if last_feedback:
                    plan_input["previous_evaluator_feedback"] = last_feedback
                plan_out, ms = self.client.chat_json(sys_p, json.dumps(plan_input, ensure_ascii=False, indent=2))
            else:
                plan_out = self._offline_plan(goal, diag_out, raw_diag, prompt_group, round_idx, last_feedback)
                ms = 3.0

            emit("Planner", f"Round {round_idx} 动态规划 {len(plan_out.get('steps', []))} 步工具链", plan_out,
                 round_no=round_idx, elapsed_ms=ms)

            # 4b. 逐一真实调用传统图像处理工具
            exec_steps = []
            for st in plan_out.get("steps", [])[:8]:
                tname = st.get("tool_name", "")
                targs = st.get("arguments") or {}
                res = sess.invoke(tname, targs)
                exec_steps.append({
                    "tool_name": tname,
                    "arguments": targs,
                    "purpose": st.get("purpose", ""),
                    "new_state_id": res.get("new_state_id", sess.current_state_id),
                    "elapsed_ms": res.get("elapsed_ms", 0.0),
                    "metrics": res.get("metrics", {}),
                    "status": res.get("status", "error"),
                })
                emit("Executor", f"调用 {tname} → {res.get('new_state_id', sess.current_state_id)}",
                     {"params": res.get("params_used", targs), "elapsed_ms": res.get("elapsed_ms", 0.0), "metrics": res.get("metrics", {})},
                     round_no=round_idx, elapsed_ms=res.get("elapsed_ms", 0.0))

            # 4c. 质量评价与伪影巡检
            eval_state = sess.invoke("evaluate_state")
            art_report = sess.invoke("inspect_artifacts")
            curr_sid = sess.current_state_id
            m0 = eval_state["baseline_metrics"]
            m1 = eval_state["metrics"]

            # 综合单调比较分（优先参考 PSNR/SSIM，无参考则使用伪影综合分）
            comp_score = float(art_report["overall_score"])
            if "PSNR" in m1 and "SSIM" in m1:
                comp_score += m1["PSNR"] * 0.15 + m1["SSIM"] * 4.0

            if comp_score > best_score:
                best_score = comp_score
                best_state_id = curr_sid

            # 若处于单轮基线（Group A / B），记录结果并直接退出
            if prompt_group != "group_c":
                round_records.append({
                    "round": round_idx,
                    "end_state_id": curr_sid,
                    "metrics": m1,
                    "artifact_report": art_report,
                    "steps": exec_steps,
                })
                emit("Evaluator", f"Round {round_idx} 单轮评测完成（评分 {art_report['overall_score']}/10）",
                     {"metrics": m1, "artifacts": art_report["artifacts"]}, round_no=round_idx)
                break

            # 4d. Group C：Evaluator & Critic 反思决策（结合真实 VLM 看图对比质检）
            vlm_critic = None
            if self.api_cfg.has_vlm():
                vlm_critic = self.client.compare_images_with_vlm(
                    sess.checkpoints["ckpt_0"],
                    sess.checkpoints[curr_sid],
                    "左图是受损老照片，右图是当前修复结果。请用肉眼严格质检右图：是否存在人物五官畸变/偏色、竖向割裂线、划痕残留、油画涂抹或振铃波纹？用 80 字以内给出直接观察与改进建议。",
                )

            if use_live_llm:
                eval_payload = {
                    "round": round_idx,
                    "max_rounds": max_rounds,
                    "current_state_id": curr_sid,
                    "available_checkpoints": [
                        {"id": k, "label": v["label"], "tool": v["tool_name"], "metrics": v["metrics"]}
                        for k, v in sess.checkpoint_meta.items()
                    ],
                    "baseline_metrics": m0,
                    "current_metrics": m1,
                    "artifact_inspection": art_report,
                    "vlm_visual_check": vlm_critic,
                }
                eval_out, ms = self.client.chat_json(self.p_eval, json.dumps(eval_payload, ensure_ascii=False, indent=2))
            else:
                # 离线仿真：Round 1 若存在伪影或还可继续优化，则自动触发一次真实反思回滚展示闭环
                need_retry = (round_idx < max_rounds) and (art_report["issue_count"] > 0 or art_report["overall_score"] < 9.2)
                # 智能挑选回滚节点（优先回到补洞之后或 ckpt_1）
                rb_node = "ckpt_2" if "ckpt_2" in sess.checkpoints else ("ckpt_1" if "ckpt_1" in sess.checkpoints else "ckpt_0")
                if any(a["artifact"] == "residual_scratches" for a in art_report["artifacts"]):
                    rb_node = "ckpt_1" if "ckpt_1" in sess.checkpoints else "ckpt_0"
                eval_out = {
                    "pass": not need_retry,
                    "quality_score": art_report["overall_score"],
                    "metrics_analysis": f"Round {round_idx} 结束：抗噪清晰度={m1.get('EdgeClarity', 0):.1f}，色偏K={m1.get('ColorCast_K', 0):.3f}"
                                        + (f"，PSNR={m1['PSNR']:.2f}dB，SSIM={m1['SSIM']:.4f}" if "PSNR" in m1 else ""),
                    "artifacts_found": [a["artifact"] for a in art_report["artifacts"]] or ["无明显严重伪影，可尝试微调清晰度与色偏进一步提优"],
                    "rollback_to": rb_node,
                    "improvement_instructions": "回滚后下调去噪强度防涂抹，优化校色与终末导向滤波清晰度精修。" if need_retry else "达到满意标准，通过验收。",
                }
                ms = 2.0

            eval_out["raw_artifacts"] = art_report["artifacts"]
            if vlm_critic:
                eval_out["vlm_visual_check"] = vlm_critic
            round_records.append({
                "round": round_idx,
                "end_state_id": curr_sid,
                "metrics": m1,
                "artifact_report": art_report,
                "evaluator_decision": eval_out,
                "steps": exec_steps,
            })
            emit("Evaluator", f"Round {round_idx} 质检评分 {eval_out.get('quality_score', art_report['overall_score'])}/10 · {'通过' if eval_out.get('pass') else '触发反思回滚'}",
                 eval_out, round_no=round_idx, elapsed_ms=ms)

            if eval_out.get("pass", True) or round_idx >= max_rounds:
                break
            last_feedback = eval_out

        # ==================== 5. 单调最优锁定与可选 Stage 7 局部语义精修 ====================
        if sess.current_state_id != best_state_id:
            sess.invoke("rollback_checkpoint", {"target_state_id": best_state_id})
            emit("Orchestrator", f"单调最优保障：锁定历史最佳版本 {best_state_id}",
                 {"best_state_id": best_state_id, "metrics": sess.checkpoint_meta[best_state_id]["metrics"]},
                 round_no=len(round_records))

        # 可选 Stage 7：仅当用户明确开启开关且配置了局部重绘视觉 API，且检出划痕交叉高损区时才触发
        if self.api_cfg.enable_local_ai_inpaint and self.api_cfg.has_local_inpaint() and np.any(sess.last_mask > 0):
            from core_algorithms.inpainting import detect_high_damage_rois
            rois = detect_high_damage_rois(sess.last_mask)
            if rois:
                try:
                    s7_res = sess.invoke("semantic_local_inpaint", {"user_hint": user_instruction})
                    if s7_res.get("status") == "success":
                        best_state_id = s7_res["new_state_id"]
                        emit("Executor", f"可选 Stage 7 局部掩膜语义精修 → {best_state_id}",
                             {"params": s7_res["params_used"], "metrics": s7_res["metrics"]},
                             round_no=len(round_records), elapsed_ms=s7_res["elapsed_ms"])
                except Exception as exc:
                    emit("Executor", "可选 Stage 7 跳过（局部重绘调用异常，已保留纯传统最优结果）",
                         str(exc), round_no=len(round_records))

        final_img = sess.checkpoints[best_state_id]
        final_metrics = sess.checkpoint_meta[best_state_id]["metrics"]
        init_metrics = sess.checkpoint_meta["ckpt_0"]["metrics"]
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)

        mode_display = f"{provider_label} · {self.api_cfg.model}" if use_live_llm else "离线仿真校验"
        summary_text = (
            f"本次采用 {mode_display}（策略 {prompt_group}），共执行 {len(round_records)} 轮自主规划与评价闭环，"
            f"最终锁定最优状态 {best_state_id}（总耗时 {total_ms:.0f} ms）。"
        )
        if "PSNR" in final_metrics:
            summary_text += (
                f" PSNR 由 {init_metrics['PSNR']:.2f} dB 提升至 {final_metrics['PSNR']:.2f} dB"
                f"（{final_metrics['PSNR']-init_metrics['PSNR']:+.2f} dB），"
                f"SSIM 由 {init_metrics['SSIM']:.3f} 提升至 {final_metrics['SSIM']:.3f}，"
                f"抗噪清晰度达 {final_metrics.get('EdgeClarity', 0):.1f}。"
            )
        else:
            summary_text += (
                f" 色偏因子 K 由 {init_metrics.get('ColorCast_K', 0):.2f} 降至 {final_metrics.get('ColorCast_K', 0):.2f}，"
                f"抗噪清晰度达 {final_metrics.get('EdgeClarity', 0):.1f}。"
            )

        # 保存完整决策轨迹 JSON 供论文与演示审计
        trace_report_path = os.path.join(sess.work_dir, "agent_workflow_report.json")
        report_obj = {
            "session_id": sess.session_id,
            "mode": mode_tag,
            "model": self.api_cfg.model if use_live_llm else "offline_simulation",
            "prompt_group": prompt_group,
            "user_instruction": user_instruction,
            "summary": summary_text,
            "best_state_id": best_state_id,
            "total_elapsed_ms": total_ms,
            "llm_usage": {
                "calls": self.client.call_count,
                "prompt_tokens": self.client.total_prompt_tokens,
                "completion_tokens": self.client.total_completion_tokens,
            },
            "initial_metrics": init_metrics,
            "final_metrics": final_metrics,
            "rounds": round_records,
            "timeline": timeline,
            "tool_history": sess.tool_history,
        }
        with open(trace_report_path, "w", encoding="utf-8") as f:
            json.dump(_json_safe(report_obj), f, ensure_ascii=False, indent=2)

        # 构建兼容前端 Checkpoint 下拉框的列表
        ckpts_list = []
        for sid, meta in sess.checkpoint_meta.items():
            ckpts_list.append({
                "stage": sid,
                "label": f"{sid}: {meta['label']}",
                "note": meta["tool_name"],
                "elapsed_ms": meta["elapsed_ms"],
                "metrics": meta["metrics"],
                "image": sess.checkpoints[sid],
            })

        return {
            "session_id": sess.session_id,
            "mode": mode_tag,
            "provider": provider_label if use_live_llm else "offline_simulation",
            "model": self.api_cfg.model if use_live_llm else "offline_simulation",
            "vlm_label": self.api_cfg.vlm_display_label(),
            "prompt_group": prompt_group,
            "summary": summary_text,
            "best_state_id": best_state_id,
            "final_image": final_img,
            "scratch_mask_used": sess.last_mask,
            "checkpoints": ckpts_list,
            "diagnosis_initial": raw_diag,
            "tool_logs": sess.tool_history,
            "timeline": timeline,
            "rounds": round_records,
            "total_elapsed_ms": total_ms,
            "llm_usage": report_obj["llm_usage"],
            "report_path": trace_report_path,
        }
