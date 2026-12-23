# 第二阶段：AI Agent 旧照片自主修复工作流接入实施指南

> **目标**：基于第一阶段已完成的 `core_algorithms/` 纯传统引擎、`agent_bridge/tool_registry.py` 状态会话与 Zen Studio v3.0 桌面软件，零返工升级为满足 **DIP 挑战题（90↑）** 全部要求的 **多智能体（4-Agent + VLM + RAG + MCP）自主旧照片修复系统**。

---

## 一、已有地基盘点（已完成约 60% 底层工程）

目前本项目根目录下已经为 Agent 铺好了完整底座，**无需重写任何图像算法**：

| 已有资产 | 文件位置 | 在 Agent 工作流中的作用 |
| :--- | :--- | :--- |
| **纯传统算法工具箱** | `core_algorithms/*.py` | 12+ 经典与手写传统算法（AMF、交叉线划痕检测、Telea/NS/Criminisi、保纹理 NLM、R-L/Wiener、MSRCR/LAB-CLAHE、导向滤波清晰度精修） |
| **有状态工具调度与回滚器** | `agent_bridge/tool_registry.py` | `RestorationAgentSession` 已实现统一 `invoke(tool_name, args)` 分发、版本树 `ckpt_0..N` 保存与 **`rollback_checkpoint`** 回滚 |
| **标准工具 Schema** | `agent_bridge/mcp_tool_schemas.json` | 直接兼容 OpenAI Function Calling / MCP Tool 规范，含参数枚举与上下界约束 |
| **结构化轨迹日志** | `logs/studio_execution_trace.jsonl` | 自动记录 `tool_name`、`params_used`、`elapsed_ms` 与前后指标，满足挑战题审计要求 |
| **极简桌面软件宿主** | `app_studio.py` + `web_ui/` | 已预留“Agent 工具轨迹”抽屉面板，只需增加自然语言对话输入与思考流展示即可无缝融合 |

---

## 二、Agent 工作流完整架构（4-Agent + RAG + 反思闭环）

严格避免“把传统算法写死成固定流程”，让智能体真正具备**感知 → 检索 → 动态规划 → 工具执行 → 视觉与数值双重反思 → 回滚调参**的自主决策闭环：

```mermaid
flowchart TD
    U["用户自然语言需求 + 待修旧照<br/>例：'去掉人脸划痕和泛黄，保留真实质感，不要抹糊'"] --> A1

    subgraph Agents["4-Agent 协作状态机 (Max 3 Rounds)"]
        A1["1. 主控调度 Agent (Orchestrator)<br/>解析用户偏好(保真/锐利/复古) · 控制迭代预算 · 输出总结"]
        A2["2. 多模态诊断 Agent (Diagnosis)<br/>VLM 视觉语义理解(五官/折痕/模糊) + 调 diagnose_image 定量诊断"]
        A3["3. 规划执行 Agent (Planner + RAG)<br/>检索传统 DIP 知识库 · 动态编排工具序列与参数 · 逐步调用"]
        A4["4. 评价反思 Agent (Evaluator & Critic)<br/>调 evaluate_state 算指标 + VLM 检查伪影(涂抹/振铃/色偏)"]
    end

    RAG[("本地 RAG 知识库<br/>物理逆序约束 / 算法适用边界<br/>参数安全域 / 伪影排障手册")]
    MCP["MCP / Function Calling 工具层<br/>RestorationAgentSession (含 Checkpoint 回滚)"]

    A1 -->|"任务约束 JSON"| A2
    A2 <-->|"diagnose_image"| MCP
    A2 -->|"多模态诊断单 JSON"| A3
    RAG -.->|"Top-K 传统 DIP 经验"| A3
    A3 <-->|"动态工具调用链 (生成 ckpt_1..k)"| MCP
    A3 -->|"最新 Checkpoint 图 + 日志"| A4
    A4 <-->|"evaluate_state"| MCP
    A4 -->|"FAIL: 发现油画涂抹/振铃/残痕<br/>下发 rollback_checkpoint + 调参/换算法指令"| A3
    A4 -->|"PASS: 指标提升且视觉无伪影"| A1
    A1 --> OUT["输出最终高清修复图 + 决策溯源报告 + 优化前后对比"]
```

---

## 三、分步工程实现方案（建议采用 Python 原生 + OpenAI 兼容 API + FastMCP）

### 为什么推荐「Python 原生状态机 + FastMCP」而非纯低代码平台？
- **无缝嵌入现有 v3.0 桌面软件**：用户直接双击 `.exe` 即可演示完整 Agent 闭环，无需打开浏览器切来切去；
- **灵活对接任意模型**：只需配置一个环境变量（`API_KEY` + `BASE_URL`），即可自由切换 **Qwen-VL / DeepSeek / GLM-4V / Gemini / GPT-4o**（支持视觉多模态的模型推荐 `qwen-vl-plus` / `qwen2.5-vl-72b` / `glm-4v-plus` / `gemini-2.5-flash`，国内调用便宜且稳定）；
- **直接满足 MCP 加分项**：用 `mcp` (`FastMCP`) 将 `RestorationAgentSession` 封装为标准 MCP Server，既可被自己的 Python Orchestrator 调用，也可直接接入 Dify / 扣子 / Cursor / Claude Desktop 演示！

### 建议新增目录结构（挂在 `OldPhotoRestoration/` 下）

```text
OldPhotoRestoration/
├── agent_bridge/
│   ├── tool_registry.py         # [已有] 补充 enhance_multiscale_detail 工具注册
│   ├── mcp_server.py            # [新增] 基于 FastMCP 的标准 MCP Server 暴露层
│   └── llm_client.py            # [新增] 统一 OpenAI-compatible 文本 + 多模态图像调用封装
├── rag_knowledge/               # [新增] 传统 DIP 领域知识库与轻量检索器
│   ├── 01_physical_order.md     # 复合退化物理逆序法则
│   ├── 02_algorithm_routing.md  # 算法适用边界（细痕Telea vs 宽洞Criminisi等）
│   ├── 03_param_safe_bounds.md  # 各算法防涂抹/防振铃参数安全区间
│   ├── 04_artifact_playbook.md  # 四大常见伪影（油画感/振铃/色偏/残痕）反思修复手册
│   └── retriever.py             # 轻量中文分块 + TF-IDF/BM25 检索器（无需重型向量库）
├── agent_prompts/               # [新增] 满足挑战题“至少 3 组核心提示词”提交要求
│   ├── 01_orchestrator.md       # 主控智能体 System Prompt
│   ├── 02_diagnosis_vlm.md      # 多模态诊断智能体 System Prompt
│   ├── 03_planner_rag.md        # 算法规划智能体 System Prompt（CoT + RAG 约束）
│   ├── 04_evaluator_critic.md   # 质量评价与反思回滚智能体 System Prompt
│   └── ablation_baselines/      # 消融对比用 Group A (朴素零样本) & Group B (无反思) Prompt
├── agent_workflow/              # [新增] 4-Agent 状态机引擎与批量消融评测
│   ├── orchestrator.py          # 主工作流循环（含 1~3 轮 Reflection + Rollback）
│   └── run_agent_ablation.py    # 在 >=10 张测试图上跑 Group A / B / C 消融与单算法对比
```

---

## 四、四个核心模块的具体实现要点

### Step 1：补全工具层并封装 MCP Server（半天）
1. 在 `agent_bridge/tool_registry.py` 中新增工具 `enhance_multiscale_detail`（导向滤波清晰度精修）并给 `denoise_continuous` 加上 `detail_preserve` 参数，使 Agent 也能主动开启“保纹理防涂抹”和“清晰度精修”。
2. 编写 `agent_bridge/mcp_server.py`（约 70 行，安装 `pip install mcp`）：
   ```python
   from mcp.server.fastmcp import FastMCP
   mcp = FastMCP("oldphoto-traditional-dip")

   @mcp.tool()
   def diagnose_photo(session_id: str) -> dict:
       """定量分析当前老照片的噪声、模糊、划痕与色偏指标"""
       ...

   @mcp.tool()
   def run_inpainting(session_id: str, method: str = "telea", sensitivity: float = 38.0, allow_cross: bool = True) -> dict:
       """检测并修补老照片划痕与折痕"""
       ...
   ```
   这样即可在答辩和演示视频中展示真实的 **MCP 工具注册与调用**。

### Step 2：构建轻量 RAG 传统 DIP 知识库（半天）
不需要部署复杂的 Milvus/Docker，用 **4 份精炼 Markdown 知识卡片 + Python 轻量检索器**（关键词 + BM25 / 向量余弦相似度）即可稳定跑通且完全离线可复现：
- 当 Diagnosis Agent 检出 `{"scratches": "high", "yellowing": "severe", "portrait": true}` 时，检索器自动召回：
  - *“人像面部细划痕优先 `telea`，严禁在大面积人脸五官区用大块 `criminisi`”*；
  - *“NLM 亮度滤波 $h$ 建议控制在 $0.5\hat{\sigma}_n$（不超过 8.0）并开启 `detail_preserve=0.4`，避免油画涂抹”*；
  - *“反卷积振铃处理：若 `deblur_wiener` 边缘出现波纹，回滚切换 `deblur_richardson_lucy`（`num_iter<=6`）或仅用 `enhance_multiscale_detail`”*。

### Step 3：设计 4-Agent 反思回滚闭环（1–2 天）
关键在于让 **Evaluator & Critic Agent** 真正能触发“有意义的第 2 轮/第 3 轮优化”：
1. **第一轮执行（Round 1）**：Planner 按诊断结果和 RAG 经验生成初始工具链（例如 `AMF → Telea → NLM(h=8.0) → Wiener → HybridColor`），逐步调用并生成 `ckpt_1 .. ckpt_5`。
2. **双重质检（Quantitative + VLM Visual Critic）**：
   - **定量检查**：对比 `ckpt_0` 与 `ckpt_5` 的 `PSNR / SSIM`（有参考）或 `EdgeClarity / NSS_Score / ColorCast_K`（无参考）。
   - **视觉自检**：把 `原图` 和 `ckpt_5` 拼成左右对比图发给多模态 VLM，用结构化 JSON 让它打分并排查 4 类经典伪影：
     ```json
     {
       "pass": false,
       "overall_score": 6.5,
       "artifacts_detected": ["over_smoothed_texture", "residual_yellow_cast"],
       "rollback_to": "ckpt_2",
       "action_plan": "NLM h=8.0 导致建筑瓦片模糊且清晰度下降，回滚至 ckpt_2，改用 NLM(h=4.5, detail_preserve=0.42) + 终末导向滤波清晰度精修(fine_gain=1.1)。"
     }
     ```
3. **自动回滚与再执行（Round 2）**：Orchestrator 收到 `"pass": false` 后，自动调用 `rollback_checkpoint("ckpt_2")`，把 `action_plan` 注入 Planner，重新执行优化后的后半段分支生成 `ckpt_6..ckpt_8`，再由 Evaluator 复检。若第 2 轮分数高于第 1 轮则采纳并结束，否则保留历史最高分 Checkpoint（**单调不劣化保证**！）。

### Step 4：设计 3 组 Prompt 消融与 10+ 图像对比实验（1 天）
直接对标挑战题评分点：
- **Prompt Group A（朴素零样本 Baseline）**：仅给工具清单和用户一句话，不给物理逆序先验、无 RAG、无反思循环（常见失败：先锐化后去噪、参数乱设）。
- **Prompt Group B（物理逆序 + CoT + RAG）**：强制思维链先解释退化机理再排工具顺序，结合 RAG 限参，但只执行 1 轮无反思。
- **Prompt Group C（完整 4-Agent + VLM 反思回滚闭环）**：在 Group B 基础上启用 Evaluator 双重质检与最多 2–3 轮自动调参/回滚。
- 在 **≥10 张测试图**（覆盖 DIV2K 合成复合退化 + 真实老照片）上自动输出对比表：**原始退化图 vs 单一传统算法 vs Prompt A vs Prompt B vs Prompt C（完整 Agent 最终优化结果）**，以及**反思前（Round 1）vs 反思后（Round 2）**的指标提升曲线！

### Step 5：无缝融入现有 Zen Studio v3.0 极简亮色界面（半天）
保持 v3.0 极简亮色美学不变，在右侧检查器顶部增加轻量分段开关 **`手动精调 | Agent 模式`**：
- 切换到 **`Agent 模式`** 后：
  - 顶部出现简洁的自然语言输入框（例：“把这张泛黄有折痕的老照片修清晰，尽量保留真实纹理”）+ 预设快捷意图胶囊；
  - 点击运行后，下方以干净的时间轴卡片实时流式展示：**① 诊断结论 → ② RAG 检索命中规则 → ③ 工具调用步骤（含参数与耗时）→ ④ Evaluator 质检与反思回滚记录**；
  - 左侧大画布同步实时刷新每一轮生成的 Checkpoint，支持拉帘对比 **原图 vs Round 1 vs Agent 最终优化版**！

---

## 五、5 天落地冲刺节奏建议（对接 1 月 4 日 – 1 月 11 日）

| 天数 | 核心任务 | 验收产出 |
| :--- | :--- | :--- |
| **Day 1** | 补全 `tool_registry.py` + 编写 `llm_client.py` + `mcp_server.py` | 本地跑通大模型 API 调用传统工具函数并写入 JSONL 轨迹 |
| **Day 2** | 撰写 4 份 RAG 传统 DIP 知识文档 + 3 组核心 System Prompt | 完成 `rag_knowledge/` 检索器与 `agent_prompts/*.md` |
| **Day 3** | 实现 `agent_workflow/orchestrator.py`（4-Agent + 反思回滚） | 单张复合退化老照片跑通 Round 1 → 视觉/指标反思 → Rollback → Round 2 优化 |
| **Day 4** | 在 v3.0 前端新增 `Agent 模式` 面板 + 重新打包独立 `.exe` | 可视化展示自然语言交互、工作流流转与反思对比 |
| **Day 5** | 跑完 ≥10 张测试图对比与 3 组 Prompt 消融实验 + 录制 5 分钟演示视频 | 完整实验数据、对比图、架构图、提示词文件与演示视频齐备 |
