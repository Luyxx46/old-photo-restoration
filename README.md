# OldPhotoRestoration — 旧照片智能复原工作台

基于 **纯传统六阶段物理逆序数字图像处理引擎** 与 **通用多模型 4-Agent 反思回滚闭环** 的旧照片复原桌面软件与算法框架。

---

## 核心特性

### 1. 纯传统六阶段物理逆序修复引擎（核心底座）
严格遵循“脉冲噪声 → 局部破损 → 连续颗粒 → 光学模糊 → 色彩退化 → 终末清晰度”的物理退化逆过程，全链路可解释、零深度学习篡改：
- **Stage 0 · 退化定量诊断 (`diagnostics.py`)**：Immerkaer 快速高斯噪声方差估计、极值脉冲占比、抗噪边缘清晰度、CIELAB 色偏因子 $K$ 与动态范围分析。
- **Stage 1 & 3 · 串联防涂抹去噪 (`denoise.py`)**：手写向量化自适应中值滤波（AMF）剔除椒盐脉冲 + 基于 Scharr 梯度 $p_{85}$ 边缘残差回注的保纹理非局部均值去噪（NLM），兼配双边滤波与小波阈值对照。
- **Stage 2 · 交叉划痕检测与去割裂修补 (`inpainting.py`)**：欧氏距离变换局部半宽 + 低凸包实度（`Solidity < 0.36`）联合判据召回多线交叉折痕；顶帽门控吸边 + Telea/Navier-Stokes 距离自适应双法融合 + 接缝带 C1 连续平滑（可选手写 Criminisi 样本块合成），彻底消除人像反卷积竖向割裂线。
- **Stage 4 & 6 · 光学去模糊与无光晕提锐 (`deblur_sr.py`)**：镜像反射填充阻尼 Richardson-Lucy 反卷积（辅以维纳滤波、CIELAB-USM）+ 划痕接缝抑振；终末手写 $O(N)$ 多尺度导向滤波（Guided Filter）带噪声门限恢复清晰度。
- **Stage 5 · 色彩与影调复原 (`color_restore.py`)**：Gray World 白平衡、手写多尺度 Retinex（MSRCR）、CIELAB-CLAHE 与混合自适应校色。

### 2. 通用多模型 4-Agent 自主修复闭环（含 VLM 看图）
- **4-Agent 协同反思**：`Orchestrator（意图解析）→ Diagnosis（定量+VLM看图诊断）→ Planner + 离线 BM25 RAG（规则检索与工具编排）→ Evaluator（指标+定量伪影巡检+VLM看图质检 → Checkpoint 精准回滚）`。
- **通用多模型兼容**：内置 DeepSeek、阿里云百炼（通义千问）、智谱 GLM、Kimi、豆包 Ark、SiliconFlow、OpenAI、Gemini、本地免 Key Ollama/vLLM 及自定义 OpenAI 兼容接口，支持自动检测/拉取模型列表与思考模型解析。
- **标准 MCP 协议**：提供零外部依赖的 JSON-RPC 2.0 over stdio MCP Server（[agent_bridge/mcp_server.py](agent_bridge/mcp_server.py)），暴露 11 项标准化修复/诊断/巡检/回滚工具。

### 3. 可选 Stage 7：局部掩膜 AI 语义精修（默认关闭）
- 针对多线交叉彻底抹除五官等纯传统信息论极限场景，默认关闭以坚守纯传统合规；
- 按需开启并配置兼容图像编辑接口（如阿里云百炼 `wanx2.1-imageedit` / OpenAI `gpt-image-1`）后，仅裁剪 `< 1%` 交叉核心或用户手动画笔圈选的局部区域，先由 VLM 看图生成保守局部提示词，再经外环 Lab 色彩对齐、色度漂移守卫、OpenCV 泊松无缝克隆与非掩膜区硬锁定回贴。

---

## 目录结构

```text
OldPhotoRestoration/
├── app_studio.py              # Polar Light 极简亮白桌面工作台主入口 (pywebview + Edge WebView2)
├── pipeline.py                # 可配置六阶段纯传统物理逆序流水线
├── build_software.py          # 一键打包独立免安装 Windows .exe 与纯净分发 .zip
├── core_algorithms/           # 纯传统算法库与双轨 IQA 评测引擎（FR + NR）
├── agent_bridge/              # MCP 工具注册表、有状态 Checkpoint 会话、定量伪影巡检器与 MCP Server
├── agent_workflow/            # 通用多模型推理客户端、4-Agent 编排器、可选 Stage 7 与消融实验脚本
├── agent_prompts/             # 4-Agent 角色系统提示词与 Group A/B/C 消融模板
├── rag_knowledge/             # 4 份传统 DIP 领域规则手册与纯 Python BM25 检索器
├── web_ui/                    # 极简亮白前端界面 (HTML / CSS / JS)
└── assets/demos/              # 6 组内置测试样图
```

---

## 快速开始

### 1. 环境准备
```bash
conda create -n oldphoto_dip python=3.10 -y
conda activate oldphoto_dip
pip install -r requirements.txt
```

### 2. 启动桌面工作台
```bash
python app_studio.py
```

### 3. 启动标准 MCP 工具服务（可选）
```bash
python agent_bridge/mcp_server.py
```

### 4. 一键打包独立免安装版与纯净压缩包
```bash
python build_software.py
```
> 打包脚本会自动过滤 `agent_config.json` 与运行日志，额外在 `dist/` 生成可直接分发的纯净免安装 `.zip`。

---

## 版本更新规范（Git Workflow）

- 主分支：`main`（始终保持可运行、可打包的稳定状态）
- 语义化版本标签：`v3.1.0` 等（`git tag -a v3.1.0 -m "..."`）
- 安全约定：本地 API Key 仅保存于被 `.gitignore` 忽略的 `agent_config.json` 或系统环境变量中，绝不进入 Git 版本历史。
