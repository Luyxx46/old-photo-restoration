# 规则 04：常见伪影反思排障与回滚处方手册（Artifact Playbook）

当质量评价与反思智能体（Evaluator & Critic）通过 `inspect_artifacts` 或 `evaluate_state` 发现以下失效模式时，按对应处方精准回滚（`rollback_checkpoint`）并重新规划：

1. **伪影类型：`over_smoothed_texture`（油画涂抹 / 清晰度显著下降）**
   - 典型表征：抗噪边缘清晰度 `EdgeClarity` 下降超 20%，或 `clarity_retention_ratio < 0.80`。
   - 回滚策略：回滚至 `denoise_continuous` 执行前的 Checkpoint。
   - 修正处方：将 NLM `strength` 下调 30%~40%，将 `detail_preserve` 提高至 `0.45~0.55`，并在色彩复原之后追加 `enhance_multiscale_detail(fine_gain=1.30, mid_gain=0.48)`。

2. **伪影类型：`ringing_or_oversharpen`（反卷积振铃 / 过度锐化白边）**
   - 典型表征：高频过冲像素占比过高，边缘出现锯齿或黑白双边。
   - 回滚策略：回滚至 `deblur_or_sharpen` 执行前的 Checkpoint。
   - 修正处方：放弃 `wiener` 或减少 `rl` 迭代次数至 `4`，增大 `enhance_multiscale_detail` 的 `noise_gate` 至 `3.5` 并下调 `fine_gain` 至 `0.85`。

3. **伪影类型：`residual_scratches`（划痕或交叉线残留）**
   - 典型表征：`residual_features.scratch_ratio > 0.009` 或主线交叉点未补全。
   - 回滚策略：回滚至 `detect_and_inpaint_scratches` 执行前的 Checkpoint（通常是 `ckpt_1` AMF 之后）。
   - 修正处方：确保 `allow_cross=True`，将 `sensitivity` 上调 12~18（如从 35 升至 50）。

4. **伪影类型：`residual_color_cast`（泛黄残留或色偏反弹）**
   - 典型表征：`ColorCast_K > 1.35` 或 `|Lab_b_mean| > 16`。
   - 回滚策略：回滚至 `restore_color` 执行前的 Checkpoint。
   - 修正处方：若此前用 `lab_clahe` 去黄不足，切换为 `gray_world` 或 `hybrid(strength_pct=92)`；若 `msrcr` 导致发灰，切换为 `hybrid(strength_pct=80)`。

5. **伪影类型：`dynamic_range_clipping`（高光过曝或暗部死黑）**
   - 回滚策略：回滚至 `restore_color` 之前，将 `strength_pct` 下调至 `65` 或切换为 `lab_clahe`。
