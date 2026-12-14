# 流式视频 MLLM 的主动感知与轨迹级幻觉检测

> 研究方案文档 · 版本 v1.0 · 2026-09-20

---

## 目录

1. [研究概述](#1-研究概述)
2. [方案总览](#2-方案总览)
3. [详细技术设计](#3-详细技术设计)
4. [可行性分析](#4-可行性分析)
5. [发表策略](#5-发表策略)
6. [实验设计](#6-实验设计)
7. [必读论文清单](#7-必读论文清单)
8. [执行计划](#8-执行计划)

---

## 1. 研究概述

### 1.1 背景与动机

随着多模态大语言模型（MLLM）在视频理解中的广泛应用，连续、长时间、第一视角等场景对模型提出了更高的实时性、鲁棒性和事实性要求。当前主流 MLLM 普遍面临三类核心问题：

| 问题 | 表现 | 后果 |
|------|------|------|
| **采样冗余** | 视频中大量无变化帧被同等处理 | 计算资源浪费、延迟高 |
| **时序幻觉** | 实体身份漂移、状态不一致、动作错位 | 答案与视频内容不一致 |
| **无自检机制** | 模型生成后无法自我验证 | 幻觉直接输出给用户 |

### 1.2 研究问题

> **如何让流式视频 MLLM 在实时生成回答的同时，主动选择关键帧、跟踪实体轨迹、并对回答进行实时一致性验证？**

### 1.3 核心思路（方向 A + 方向 B）

```
方向 A：主动感知（Active Perception）
  - 让 MLLM 自己决定"看哪几帧"
  - 减少冗余、提升效率

方向 B：轨迹级幻觉检测（Trajectory-Level Hallucination Detection）
  - 用 Kalman Filter 跟踪实体时空状态
  - 比对"模型描述"与"视觉轨迹"的一致性
  - 在生成过程中实时检测幻觉
```

**二者的统一**：A 决定"如何看"，B 决定"看到的是否一致"。结合后形成一个闭环的、自验证的流式视频 MLLM 系统。

---

## 2. 方案总览

### 2.1 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                    流式视频输入（连续帧流）                        │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  模块 1: 主动感知采样器 (Active Sampler)                         │
│  - 由轻量级 MLLM 决定关键帧                                       │
│  - 输出: 选定帧 + 采样理由                                         │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  模块 2: 视觉编码器 (冻结的 Backbone)                             │
│  - LLaVA-Video / LongVU 等                                       │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  模块 3: 流式 LLM (Streaming LLM, 可微调)                         │
│  - StreamingLLM / Attention Sink 机制                            │
└─────────────────────────────────────────────────────────────────┘
                              ↓
                ┌─────────────────┴─────────────────┐
                ↓                                   ↓
┌──────────────────────────────┐    ┌──────────────────────────────┐
│  模块 4: 轨迹跟踪器           │    │  模块 5: Token 级别检测器     │
│  - Kalman Filter             │    │  - DoLa 层间对比             │
│  - 维护实体时空状态            │    │  - 不确定性估计              │
└──────────────────────────────┘    └──────────────────────────────┘
                ↓                                   ↓
                └─────────────────┬─────────────────┘
                                  ↓
                ┌──────────────────────────────────┐
                │  一致性判定 + 自纠正模块           │
                │  - 实体状态 vs 文本描述             │
                │  - 触发 re-sample / re-generate    │
                └──────────────────────────────────┘
                                  ↓
                          最终答案输出
```

### 2.2 三大核心组件

| 组件 | 作用 | 关键技术 |
|------|------|---------|
| **Active Sampler** | 决定"看哪几帧" | GLAIVE、Top-Down Saliency、轻量 LLM 决策 |
| **Trajectory Tracker** | 维护实体时空一致性 | Kalman Filter、ByteTrack 风格的实体关联 |
| **Hallucination Detector** | 实时检测 + 自纠正 | DoLa、Self-RAG、Trajectory-Description 对齐 |

---

## 3. 详细技术设计

### 3.1 主动感知采样器 (Active Sampler)

#### 输入
- 当前视频帧（候选帧池）
- 历史上下文（已选帧 + 已生成文本）
- 用户问题（如有）

#### 输出
- 选中的关键帧（K 帧 / 时间窗口）
- 每个选中帧的"理由"（可选，用于解释）

#### 关键设计
1. **轻量决策网络**：一个小型 LLM（7B 以下）或 MLP
2. **基于不确定性驱动**：选择"信息增益最大"的帧
3. **预算约束**：每窗口固定采样数 K（如 8-16 帧）

#### 训练目标
```
L_active = α · L_quality - β · L_redundancy
  - L_quality: 选出的帧能否支持正确回答
  - L_redundancy: 选出的帧之间多样性
```

#### 实现要点
- **基础**: GLAIVE（NeurIPS 2024）的 gaze prediction 框架
- **改进**: 加入不确定性 + 显式冗余惩罚
- **训练数据**: Ego4D / ActivityNet + 合成对抗样本

### 3.2 轨迹级一致性验证 (Trajectory Consistency)

#### 核心问题
MLLM 生成文本中描述的实体状态（位置、属性、动作）是否与视频中实际观测一致？

#### 关键技术
```
                    ┌─────────────────────┐
                    │  视觉观测            │
                    │  - 帧 t: 检测框 b_t   │
                    │  - 帧 t+1: b_{t+1}    │
                    └──────────┬──────────┘
                               ↓
                    ┌─────────────────────┐
                    │  Kalman Filter      │
                    │  - 状态: x_t =      │
                    │    [pos, vel, attr] │
                    │  - 预测: x_{t+1|t}  │
                    │  - 更新: x_{t+1}    │
                    └──────────┬──────────┘
                               ↓
                    ┌─────────────────────┐
                    │  文本侧解析          │
                    │  - LLM 输出的实体    │
                    │    状态描述          │
                    │  - 提取 (pos, attr)  │
                    └──────────┬──────────┘
                               ↓
                    ┌─────────────────────┐
                    │  一致性得分          │
                    │  - 距离/属性相似度   │
                    │  - 阈值判定幻觉      │
                    └─────────────────────┘
```

#### 实体状态表示
```python
entity_state = {
    "id": str,                  # 实体 ID
    "bbox_2d": [x, y, w, h],    # 2D 位置
    "depth": float,             # 深度（可选）
    "velocity": [vx, vy],       # 速度
    "attributes": {             # 属性字典
        "color": str,
        "pose": str,
        "active": bool,
    },
    "trajectory": List[State],  # 历史轨迹
}
```

#### 一致性度量
```
S_consistency = w1 · d_position + w2 · d_velocity + w3 · d_attribute

其中:
  d_position: |predicted_bbox - text_bbox|
  d_velocity: |predicted_motion - text_motion|
  d_attribute: 1 - sim(visual_attr, text_attr)

若 S_consistency > threshold → 判定为幻觉
```

#### 触发机制
- 检测到不一致时：
  1. **轻量响应**：仅在该实体周围重新采样（active re-perception）
  2. **中等响应**：标记该 token 为不可靠，附注
  3. **重度响应**：触发 re-generation（Self-RAG 风格）

### 3.3 实时幻觉检测器 (Streaming Hallucination Detector)

#### 双层检测

**Layer 1: Token 级不确定性（每 token 一次）**
```
基于 DoLa 的层间对比解码：
  uncertainty(t) = KL(logits_early || logits_late)

若 uncertainty > τ_token → 标记为可疑 token
```

**Layer 2: 轨迹级一致性（每实体一次）**
```
基于 Kalman 预测 vs LLM 输出：
  S_consistency(entity) = similarity(Kalman_pred, LLM_desc)

若 S_consistency < τ_traj → 标记该实体相关 span 为可疑
```

#### 决策融合
```
final_hallucination_score = λ · uncertainty + (1-λ) · (1 - consistency)

若 > τ_final → 触发纠正
```

### 3.4 自纠正机制 (Self-Correction)

参考 Self-RAG 的反思 token 设计：

```python
class CorrectionToken(Enum):
    ISREL = "[IsRel]"     # 答案是否相关
    ISSUP = "[IsSup]"     # 答案是否被证据支持
    ISUSE = "[IsUse]"     # 答案是否有用
    CORRECT = "[Correct]" # 触发重新生成
    ABSTAIN = "[Abstain]" # 主动弃权
```

纠正策略：
- **[Correct]**: 触发局部重写该 span
- **[Abstain]**: 给出"我不知道"或"视频中未明确显示"
- **[IsSup]=No**: 重新调用 trajectory tracker 获取准确状态

---

## 4. 可行性分析

### 4.1 三维度判断

| 维度 | 结论 | 依据 |
|------|------|------|
| **科学原理** | ✅ 可行 | 每个模块都有成熟理论基础 |
| **组件可行性** | ✅ 可行 | 每个模块都有先验工作 |
| **组合可行性** | ✅ 可行 | 无原理性冲突 |

### 4.2 组件级证据

| 组件 | 已有先验工作 | 成熟度 |
|------|--------------|--------|
| Active Perception | GLAIVE (NeurIPS 2024)、FOCUS (2024) | ⭐⭐⭐⭐ |
| Streaming Architecture | VideoLLM-online (CVPR 2025)、StreamingLLM (ICLR 2024) | ⭐⭐⭐⭐⭐ |
| Entity Tracking | ByteTrack、TransTrack、Entity-Aware (CVPR 2025) | ⭐⭐⭐⭐⭐ |
| Uncertainty Estimation | DoLa (NeurIPS 2024)、VCD (CVPR 2024) | ⭐⭐⭐⭐ |
| Self-Correction | Self-RAG (ICLR 2024)、Constitutional AI | ⭐⭐⭐⭐ |

### 4.3 关键假设（需要实验验证）

| 假设 | 验证方法 | 风险 |
|------|---------|------|
| Kalman 预测与 LLM 描述的不一致，可作为强幻觉信号 | 在 VideoHallucer 上验证相关性 | 中（先验支持强） |
| 主动采样不会显著降低回答准确性 | 与 uniform sampling 对比 | 低（FOCUS 已验证） |
| Token 级 + 轨迹级融合比单一信号更好 | 消融实验 | 低（理论上必然） |

### 4.4 与已有工作的边界

```
┌─────────────────────────────────────────────────┐
│  已有工作覆盖：                                  │
│    ✓ 流式视频 MLLM 架构（VideoLLM-online）       │
│    ✓ 视频幻觉评测（VideoHallucer）               │
│    ✓ 主动感知（GLAIVE）                          │
│    ✓ 实体感知时序建模（Entity-Aware）            │
│    ✓ Token 级不确定性（DoLa）                    │
└─────────────────────────────────────────────────┘
                    + 
┌─────────────────────────────────────────────────┐
│  本研究新增（组合）：                            │
│    ★ 首次将"主动感知"与"幻觉检测"系统化耦合     │
│    ★ 首次引入 Kalman 轨迹作为幻觉信号            │
│    ★ 首个支持"流式自验证"的连续视频 MLLM         │
└─────────────────────────────────────────────────┘
```

---

## 5. 发表策略

### 5.1 路线选择

**推荐路线：增量改进 + 模块创新（不重新训练完整 MLLM）**

| 路线 | 学术贡献 | 工作量 | 资源 | 推荐 |
|------|---------|--------|------|------|
| A: 完整 MLLM | ⭐⭐⭐⭐⭐ | 极大 | 巨大 | ❌ |
| B: 增量改进 | ⭐⭐⭐⭐ | 中等 | 中等 | ✅ |
| C: 纯理论 | ⭐⭐ | 小 | 极小 | ❌ |

### 5.2 技术贡献清单

```
必选贡献：
  1. 轨迹级幻觉检测器（外挂模块）
  2. 主动感知采样器（外挂模块）
  3. 完整系统集成 + 主结果

推荐贡献：
  4. 新评测维度（如 streaming hallucination rate）
  5. 闭环自纠正机制
```

### 5.3 Backbone 选择

| 优先级 | 模型 | 优势 |
|--------|------|------|
| 1st | LongVU | 长视频处理能力强 |
| 2nd | LLaVA-Video | 视觉编码强，开放权重 |
| 3rd | VideoChat2 | 经典稳定 |
| 4th | InternVideo2 | 大厂背书，性能强 |

### 5.4 资源估算

| 阶段 | 资源 | 时间 |
|------|------|------|
| Active Sampler 训练 | 1-2 × A100 | 3-5 天 |
| Trajectory Detector 训练 | 2-4 × A100 | 5-7 天 |
| 端到端联合微调 | 4-8 × A100 | 5-10 天 |
| 评测（多 benchmark） | 2 × A100 | 2-3 天 |
| **总计** | **约 2-3 个月（单机多卡）** | |

### 5.5 发表目标分级

| 档次 | 目标会议 | 所需贡献 |
|------|---------|---------|
| A+ | NeurIPS / CVPR oral | 完整框架 + 新 benchmark + 多个 SOTA |
| A | CVPR / NeurIPS | 完整框架 + 模块创新 + 主结果 |
| A- | ICLR / ICCV | 核心模块 + 充分实验 |
| B+ | ACM MM / AAAI | 模块 + 基础实验 |

**推荐：先做 A- 级别，验证后再扩展到 A 级别**。

---

## 6. 实验设计

### 6.1 Benchmark 选择

| Benchmark | 类型 | 必选 |
|-----------|------|------|
| **VideoHallucer** | 时序幻觉 | ✅ 核心 |
| **POPE** | 物体幻觉 | ✅ |
| **HallusionBench** | 综合幻觉 | ✅ |
| **VideoMME** | 长视频 QA | ✅ |
| **EgoSchema** | 第一视角 QA | 推荐 |
| **AMBER** | 自动化幻觉评测 | 推荐 |

### 6.2 必做实验

#### 实验 1: 主结果（Main Results）
- 在 ≥ 3 个 benchmark 上对比
- 至少 1 个专门测幻觉的 benchmark
- 表格清晰，指标全面

#### 实验 2: 消融研究（Ablation）
- 主动感知开/关
- 轨迹检测开/关
- 不同轨迹跟踪方法对比
- 不同不确定性估计方法对比

#### 实验 3: 效率分析（Efficiency）
- 延迟（latency）
- 显存（memory）
- 与 baseline 的 trade-off 曲线

#### 实验 4: 可视化分析
- 主动感知选了什么帧（heatmap）
- 轨迹检测发现了什么幻觉（trajectory plot）
- 定性 case study

#### 实验 5（推荐）：人工评估
- 100-300 样本的人类标注
- GPT-4 自动评估 vs 人类一致性

### 6.3 对比 Baseline

```
必须对比：
  - 完整版你的模型
  - 去掉轨迹检测（仅主动感知）
  - 去掉主动感知（仅轨迹检测）
  - 原始 base model（如 LLaVA-Video）
  - 同类工作（VideoLLM-online + hallucination detector）

可选对比：
  - GPT-4o（闭源，作为参考上限）
  - Gemini-1.5（同上）
```

### 6.4 数据需求

```
训练数据（公开可用）：
  - Ego4D（第一视角）
  - ActivityNet
  - VideoHallucer
  - Charades-Ego
  - 合成数据（LLM 生成对抗性幻觉样本）

测试数据（见 6.1 benchmark 列表）
```

---

## 7. 必读论文清单

### 📚 主题 1：流式 / 实时视频 MLLM

| 论文 | 会议 | 链接 | 核心要点 |
|------|------|------|---------|
| VideoLLM-online | CVPR 2025 | [arxiv.org/abs/2404.00398](https://arxiv.org/abs/2404.00398) | 首个真正 streaming 的视频 MLLM |
| StreamingLLM | ICLR 2024 | [arxiv.org/abs/2309.17453](https://arxiv.org/abs/2309.17453) | attention sink + sliding window |
| Dispider | 2024 | [arxiv.org/abs/2407.06351](https://arxiv.org/abs/2407.06351) | 规划与推理解耦 |
| StreamChat | EMNLP 2024 | [arxiv.org/abs/2409.06280](https://arxiv.org/abs/2409.06280) | streaming video 多轮对话 |

### 📚 主题 2：视觉幻觉检测

| 论文 | 会议 | 链接 | 核心要点 |
|------|------|------|---------|
| POPE | CVPR 2023 | [arxiv.org/abs/2305.10355](https://arxiv.org/abs/2305.10355) | 物体幻觉评测标准方法 |
| HallusionBench | CVPR 2025 | [github.com/tianyi-lab/HallusionBench](https://github.com/tianyi-lab/HallusionBench) | 幻觉诊断 benchmark |
| VideoHallucer | ICLR 2025 | [github.com/YipengTian/VideoHallucer](https://github.com/YipengTian/VideoHallucer) | **最重要** 时序幻觉专项评测 |
| AMBER | CVPR 2024 | [arxiv.org/abs/2403.13038](https://arxiv.org/abs/2403.13038) | 自动化幻觉检测 pipeline |
| Entity-Aware Temporal Modeling | CVPR 2025 | [arxiv.org/abs/2503.10555](https://arxiv.org/abs/2503.10555) | **关键参考** 解决 entity drift |

### 📚 主题 3：主动感知 / 显著性

| 论文 | 链接 | 核心要点 |
|------|------|---------|
| FOCUS | [arxiv.org/abs/2411.14405](https://arxiv.org/abs/2411.14405) | 多阶段选择性注意 |
| GLAIVE | NeurIPS 2024 [arxiv.org/abs/2405.09259](https://arxiv.org/abs/2405.09259) | **直接相关** LLM 主动控制视觉关注 |
| Ego4D | CVPR 2022 [ego4d-data.org](https://ego4d-data.org/) | **必读** 第一视角标志性工作 |
| Active Perception Survey | [arxiv.org/abs/2105.05605](https://arxiv.org/abs/2105.05605) | 综述类基础 |

### 📚 主题 4：记忆机制

| 论文 | 会议 | 链接 | 核心要点 |
|------|------|------|---------|
| MA-LMM | CVPR 2024 | [arxiv.org/abs/2401.02926](https://arxiv.org/abs/2401.02926) | **核心** 长期记忆 + MLLM |
| Apollo | 2024 | [arxiv.org/abs/2411.14413](https://arxiv.org/abs/2411.14413) | 长视频理解统一框架 |

### 📚 主题 5：不确定性与自验证

| 论文 | 会议 | 链接 | 核心要点 |
|------|------|------|---------|
| DoLa | NeurIPS 2024 | [arxiv.org/abs/2312.09240](https://arxiv.org/abs/2312.09240) | **关键参考** 层间对比解码 |
| Self-RAG | ICLR 2024 | [arxiv.org/abs/2310.11511](https://arxiv.org/abs/2310.11511) | **核心** 自我反思 + RAG |
| Constitutional AI | Anthropic 2022 | [arxiv.org/abs/2212.08073](https://arxiv.org/abs/2212.08073) | 自我批评与修正机制 |

### 📚 主题 6：世界模型与因果（补充）

| 论文 | 链接 | 核心要点 |
|------|------|---------|
| DreamerV3 | [arxiv.org/abs/2401.02104](https://arxiv.org/abs/2401.02104) | 通用世界模型 |
| CRAB | CVPR 2024 [arxiv.org/abs/2403.19332](https://arxiv.org/abs/2403.19332) | 视频因果推理评测 |

### 阅读顺序建议

```
Week 1: 主题 1（4 篇）+ 主题 2（5 篇）
  - 先建立 streaming + hallucination 的全景
  
Week 2: 主题 3（4 篇）+ 主题 4（2 篇）
  - 深入主动感知和记忆机制
  
Week 3: 主题 5（3 篇）+ 主题 6（2 篇）
  - 补充不确定性和因果推理
  
Week 4: 精读 ★ 标记的 4 篇
  - GLAIVE、VideoHallucer、Entity-Aware、DoLa、Self-RAG
```

---

## 8. 执行计划

### 8.1 阶段划分

```
阶段 1（2-3 周）：基础搭建
  ├─ 选择 base model（推荐 LLaVA-Video）
  ├─ 实现 Active Sampler 基础版
  └─ 在 1 个 benchmark 上跑通 baseline

阶段 2（3-4 周）：核心模块
  ├─ 实现 Trajectory Detector
  ├─ 实现 Token-level Uncertainty（DoLa 风格）
  ├─ 单独评估每个模块
  └─ 消融实验初稿

阶段 3（2-3 周）：集成
  ├─ 把模块整合到端到端 pipeline
  ├─ 跑完整 benchmark
  ├─ 做消融实验
  └─ 效率分析

阶段 4（1-2 周）：写作
  ├─ 撰写论文
  ├─ 补充可视化、case study
  ├─ 内部审稿
  └─ 投 CVPR/ICLR/NeurIPS

总计：约 2-3 个月可出第一版完整工作
```

### 8.2 关键里程碑

```
M1（第 3 周）：baseline 跑通
  → 在 VideoHallucer 上达到与 LLaVA-Video baseline 相当或更好
  
M2（第 7 周）：核心模块完成
  → Active Sampler 单独显著降低延迟且保持精度
  → Trajectory Detector 单独显著提升幻觉检测
  
M3（第 10 周）：系统集成完成
  → 完整 pipeline 在所有 benchmark 跑完
  
M4（第 12 周）：投稿
  → 完整论文 + 代码 release
```

### 8.3 风险与缓解

| 风险 | 概率 | 影响 | 缓解措施 |
|------|------|------|---------|
| Kalman 信号与幻觉相关性弱 | 中 | 高 | 备用方案：用 LLM-as-judge 替代 |
| 主动采样显著降低精度 | 低 | 高 | 保留 fallback 到全采样 |
| 训练资源不足 | 中 | 中 | 用 LoRA 微调而非全参数 |
| 时序幻觉 benchmark 不够 | 低 | 中 | 自建补充 benchmark |

### 8.4 备选 Plan B（如主方向受阻）

```
如果方向 A+B 在 VideoHallucer 上提升不明显：
  
  Plan B：聚焦 "Self-Correcting Streaming Video MLLM"
  - 弱化 Kalman 路线
  - 强化 Self-RAG 风格的反思机制
  - 强调 streaming efficiency 而非 hallucination detection
```

---

## 9. 项目结构（建议）

```
streaming-mllm-plan/
├── README.md
├── docs/
│   └── plan.md  ← 本文档
├── code/
│   ├── models/
│   │   ├── active_sampler.py
│   │   ├── trajectory_tracker.py
│   │   └── hallucination_detector.py
│   ├── training/
│   │   ├── train_sampler.py
│   │   └── train_detector.py
│   └── eval/
│       └── run_benchmarks.py
├── data/
│   └── (公开数据集，按需下载)
├── experiments/
│   ├── ablation_*.sh
│   └── main_results.sh
└── paper/
    ├── main.tex
    └── figures/
```

---

## 10. 后续行动

```
本周内：
  ☐ 注册 arXiv 账号，了解目标会议投稿时间
  ☐ 申请 Ego4D 数据集访问
  ☐ 下载 base model 权重（LLaVA-Video）
  ☐ 通读 ★ 标记的 5 篇核心论文

下周：
  ☐ 完成 GLAIVE、VideoLLM-online 代码 demo
  ☐ 跑通 baseline（不加入新模块）
  ☐ 与导师讨论方向确认

两周内：
  ☐ Active Sampler 训练初版
  ☐ 在 1 个 benchmark 上验证提升
```

---

## 附录 A：投稿时间表

| 会议 | 投稿截止（参考） | 通知 | 召开 |
|------|------------------|------|------|
| CVPR 2026 | 2025-11 | 2026-02 | 2026-06 |
| ICLR 2026 | 2025-09 | 2025-12 | 2026-04 |
| NeurIPS 2026 | 2026-05 | 2026-09 | 2026-12 |
| ICCV 2025 | 2025-03 | 2025-07 | 2025-10 |

---

## 附录 B：术语表

| 术语 | 定义 |
|------|------|
| MLLM | Multimodal Large Language Model，多模态大语言模型 |
| Active Perception | 主动感知，模型自主决定感知策略 |
| Trajectory | 实体在时空中的运动轨迹 |
| Kalman Filter | 卡尔曼滤波器，用于状态估计 |
| Attention Sink | Transformer 中的注意力汇聚现象 |
| Streaming | 流式，逐帧/逐 token 实时处理 |
| Entity Drift | 实体漂移，MLLM 描述中实体身份不一致 |
| Hallucination | 幻觉，生成内容与事实不符 |
| Self-RAG | 自我反思的检索增强生成 |

---

## 版本日志

| 版本 | 日期 | 修改 |
|------|------|------|
| v1.0 | 2026-09-20 | 初版方案 |

---

*本文档由研究讨论整理生成，将随研究进展持续更新。*
