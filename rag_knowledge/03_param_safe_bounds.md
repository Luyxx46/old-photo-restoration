# 规则 03：传统算法防失真参数安全区间（Safe Parameter Bounds）

## 防“油画涂抹感”核心参数规范
- `denoise_continuous(method="nlm")`：
  - 轻度噪声 (`sigma <= 8`)：`strength = 3.2 ~ 4.8`，`detail_preserve = 0.45`；
  - 中度噪声 (`8 < sigma <= 15`)：`strength = 4.8 ~ 6.8`，`detail_preserve = 0.40`；
  - 重度噪声 (`sigma > 15`)：`strength = 6.8 ~ 9.0`，`detail_preserve = 0.35`；
  - **严禁**无条件设置 `strength > 10` 且 `detail_preserve = 0`，否则会导致砖瓦、毛发与五官严重糊化。

## 防反卷积“振铃波纹”参数规范
- `deblur_or_sharpen(method="rl")`：
  - 复合含噪老照片：`num_iter` 严格控制在 `4 ~ 7`，`sigma = 1.1 ~ 1.6`；
  - 若 `num_iter >= 10` 易在屋檐、文字等高对比边周围放大噪声并产生波纹。
- `deblur_or_sharpen(method="wiener")`：
  - `nsr` 不可低于 `0.006`，含噪图像建议 `nsr = 0.015 ~ 0.03`。

## 划痕检测灵敏度安全域
- 常规清晰/中度划痕：`sensitivity = 32 ~ 45`，`allow_cross = True`。
- 若初次检测残余明显划痕，可在反思轮提升至 `48 ~ 62`；若背景本身含大量白色细纹（如树枝、栅栏），应控制在 `25 ~ 35` 防止误修正常纹理。

## 终末导向滤波清晰度精修安全域
- 标准精修：`fine_gain = 1.0 ~ 1.35`，`mid_gain = 0.35 ~ 0.50`，`noise_gate = 2.5 ~ 3.2`；
- 用户要求“极致清晰/突出细节”：`fine_gain = 1.35 ~ 1.65`，`mid_gain = 0.50 ~ 0.65`；
- 用户要求“柔和自然/人像磨皮感”：`fine_gain = 0.45 ~ 0.75`，`mid_gain = 0.20 ~ 0.30`。
