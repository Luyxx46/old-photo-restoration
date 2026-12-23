# 规则 02：传统旧照片修复算法选型路由表

## 划痕与局部破损修复路由
- **细划痕、折线、人像五官交叉区域**：首选 `method="structure_aware"`（Telea FMM + Navier-Stokes 等照度线距离加权双法融合 + 局部微反差回注，边缘平滑且彻底避免误借用邻近深色发丝/眼眸块），其次可选 `telea` 或 `ns`。
- **宽大折痕、非人像大面积周期纹理缺损**：可选 `method="criminisi"`（手写 Criminisi 2004 优先权样本块纹理合成）。
- **交叉折痕/网状划痕**：必须保持 `allow_cross=True`（启用欧氏距离局部宽度 + 低凸包实度判据，否则交叉节点会被漏检）。
- **极端语义盲区（可选 Stage 7）**：若三条以上粗划痕完全遮死人脸嘴唇/眼睛等高语义区，且用户已主动开启 Stage 7 与配置图像编辑 API，仅对交叉核心 ROI（<8% 面积）调用 `semantic_local_inpaint` 做泊松无缝局部补绘，严禁重绘整图。

## 去噪算法路由
- **椒盐 + 高斯混合噪声**：先 `denoise_amf(s_max=5~7)`，后 `denoise_continuous(method="nlm", detail_preserve=0.40)`。
- **纯高斯/胶片颗粒噪声**：直接 `denoise_continuous(method="nlm", detail_preserve=0.40)`，利用全局自相似纹理块保边降噪。
- **轻度噪声需极速保边**：可选 `method="bilateral"` 或 `method="wavelet"`。

## 去模糊算法路由
- **失焦模糊 / 复合退化**：优先 `deblur_or_sharpen(method="rl", num_iter=5~7)`（阻尼 Richardson-Lucy 迭代反卷积，抗振铃优于维纳滤波）。
- **低噪清晰失焦场景**：可选 `method="wiener", nsr=0.01~0.02`。
- **仅轻度发软无明显失焦核**：选用 `method="usm"` 或直接用终末 `enhance_multiscale_detail`。

## 色彩校正路由
- **综合泛黄 + 褪色 + 边缘暗角**：首选 `restore_color(method="hybrid", strength_pct=75~90)`，兼顾客观色差 ΔE2000 与自然影调。
- **纯氧化泛黄、无明显暗角**：`method="gray_world"` 具有最高的全参考 PSNR/SSIM 保真度。
- **极重度暗角与阴影发死**：可选 `method="msrcr"`（手写多尺度 Retinex）。
- **用户要求“保留复古胶片暖色调”**：调用 `restore_color(method="hybrid", strength_pct=40~55)` 或 `lab_clahe`。
