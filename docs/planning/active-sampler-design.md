# Active Sampler 设计方案

> 主动感知采样器（Active Perception Sampler）
> 流式视频 MLLM 流水线中"帧级别输入筛选"模块
> 版本 v1.0 · 2026-09-21
> 父文档：`research-plan.md`

---

## 目录

1. [定位与边界](#1-定位与边界)
2. [设计目标与假设](#2-设计目标与假设)
3. [流水线接口](#3-流水线接口)
4. [模块详细设计](#4-模块详细设计)
5. [训练方案](#5-训练方案)
6. [与下游机制的耦合处理](#6-与下游机制的耦合处理)
7. [风险与缓解](#7-风险与缓解)
8. [验证实验设计](#8-验证实验设计)
9. [实现清单](#9-实现清单)

---

## 1. 定位与边界

### 1.1 在流水线中的位置

```
原始视频流（连续帧流，30-60 FPS）
    │
    ▼
┌─────────────────────────────────────────┐
│ Active Sampler                          │  ← 本模块
│ - 输入：候选帧池（滑动窗口内 N 帧）       │
│ - 输出：Top-K 关键帧索引 + 置信度         │
└─────────────────────────────────────────┘
    │
    ▼
视觉编码器（冻结的 CLIP / SigLIP / LongVU backbone）
    │
    ▼
Cross-Attention 注入 + Parallel 3D-RoPE
    │
    ▼
LLM（带 wait/respond 决策头）
    │
    ▼
反应生成模块（异步）
```

### 1.2 与现有机制的关系

| 机制 | 作用位置 | 解决的问题 | 与 Active Sampler 的关系 |
|------|---------|-----------|-------------------------|
| Active Sampler（本模块） | 视觉编码器**之前** | 是否处理这一帧（输入筛选） | — |
| Cross-Attention 注入 | 视觉编码器**之后** | 视觉 token 如何与文本融合 | 上下游：依赖本模块输出的 token |
| Parallel 3D-RoPE | LLM 位置编码层 | 视听 token 时序对齐 | 上下游：要求时间戳连续或显式空洞处理 |
| wait/respond 决策 | LLM 决策头 | 是否开口说话 | 横向：两者都可触发"沉默"但层面不同 |
| 感知-决策-反应解耦 | 系统架构 | 生成时不阻塞视频摄入 | 正交：本模块工作在感知线程内 |
| 记忆库压缩 | LLM 上下文管理 | 历史 token 存不下怎么办 | 上下游：本模块减少下游压缩负担 |

**关键结论**：Active Sampler 是输入端筛选器，与下游机制是互补关系，不替代任何一项。但它带来两个新约束，需要在 §6 显式处理。

### 1.3 解决的问题

- **计算效率**：高 FPS 视频流中大量帧视觉内容几乎相同，全量编码浪费算力。
- **记忆库负担**：进入记忆库的 token 越少，压缩模块（MA-LMM 风格）所需合并次数越少。
- **下游决策压力**：把"该看哪"和"该说哪"在时序上解耦，避免决策模块被淹没在无信息帧中。

### 1.4 不解决的问题（明确边界）

- **不处理响应时机**（由 wait/respond 决策头负责）。
- **不处理视觉 token 与文本 token 的融合**（由 Cross-Attention + 3D-RoPE 负责）。
- **不处理历史上下文压缩**（由记忆库模块负责）。
- **不保证时序连续性**（这是其引入的新风险，见 §6.1）。

---

## 2. 设计目标与假设

### 2.1 设计目标

| 目标 | 指标 | 优先级 |
|------|------|--------|
| 显著降低进入下游的帧率 | 在保持任务精度的前提下，采样率降至 1/4 - 1/8 | 必须 |
| 不显著降低任务精度 | 相对全量采样，下游 QA 准确率损失 < 3% | 必须 |
| 单帧决策延迟低 | 单次决策 < 10ms（在 A100 上） | 必须 |
| 可与下游模块联合训练 | 端到端可微或支持强化学习 | 推荐 |
| 可解释 | 每个选中帧可输出"采样理由"或置信度 | 推荐 |

### 2.2 核心假设

| 假设 | 当前支持强度 | 验证方法 |
|------|-------------|---------|
| H1：视频帧间存在大量冗余，主动筛选不会显著丢信息 | 中（FOCUS/GLAIVE 支持） | 对比均匀采样 vs 主动采样 |
| H2：关键帧的"信息增益"可由轻量网络预测 | 中（需要专门训练） | 消融：随机 / 差异阈值 / 学习式 |
| H3：弱监督信号（下游任务准确率）足以训练采样器 | 弱（主流做法是 RL） | RL vs 模仿学习对比 |
| H4：漏看关键帧的代价 > 多看冗余帧的代价 | **未知（关键风险点）** | 失败 case 分析 |

---

## 3. 流水线接口

### 3.1 输入

```python
@dataclass
class ActiveSamplerInput:
    candidate_frames: torch.Tensor   # [N, 3, H, W]   滑动窗口内候选帧
    candidate_timestamps: torch.Tensor  # [N]           各帧时间戳（秒）
    history_selected: torch.Tensor    # [K_prev, 3, H, W]   已选中的历史关键帧
    history_timestamps: torch.Tensor  # [K_prev]       已选帧时间戳
    memory_state: torch.Tensor        # [D_mem]        记忆库当前压缩状态
    user_query: Optional[torch.Tensor]  # [D_query]    用户问题 embedding（无问题则 None）
    budget: int                       # K             本窗口允许选中帧数
```

**说明**：
- 候选帧池来自最近一个时间窗（如最近 2 秒内 30-60 帧）。
- 已选历史帧用于去冗余。
- 记忆库状态提供"模型当前已掌握的信息"信号，避免重复选已被记忆覆盖的画面。
- `user_query` 可选：有用户提问时偏向选与问题相关的帧；无问题时偏向选信息增益最大的帧。

### 3.2 输出

```python
@dataclass
class ActiveSamplerOutput:
    selected_indices: torch.Tensor    # [K]            候选帧中被选中的索引
    selected_frames: torch.Tensor    # [K, 3, H, W]   选中的帧（便于下游直接用）
    selected_timestamps: torch.Tensor  # [K]          选中帧时间戳
    selection_scores: torch.Tensor   # [N]            每个候选帧的"信息增益"分数
    selected_reasons: List[str]      # [K]            可选：每个选中帧的采样理由
```

### 3.3 接口约束

- **同步性**：Active Sampler 与感知线程同步运行，每收到一个新候选窗口即触发一次决策。
- **异步性**：与反应生成模块完全异步，采样器不被文本生成阻塞。
- **可旁路**：必须保留一个 `bypass_mode=True` 的开关，跳过采样器全量透传帧，用于消融实验和 fallback。

---

## 4. 模块详细设计

### 4.1 整体架构

```
候选帧 [N, 3, H, W]
    │
    ▼
[冻结的轻量视觉编码器] ─────────────┐
    │                              │
    ▼                              │
candidate_feats [N, D_v]          │
    │                              │
    ├──────────────┐               │
    ▼              ▼               │
[帧间差异评分]  [与记忆相似度]      │
    │              │               │
    └──────┬───────┘               │
           ▼                       │
[用户问题交叉注意力] ←── user_query│
           │                       │
           ▼                       │
[去冗余评分: 与已选帧相似度]         │
           │                       │
           ▼                       │
[Top-K 选择（可微指针网络）] ←── budget K
           │                       │
           ▼                       │
selected_indices, scores ─────────┘
```

### 4.2 各子模块

#### 4.2.1 视觉特征提取

- **backbone**：冻结的 SigLIP-base（~400M）或 CLIP-ViT-L/14（~300M），preprocessor 与下游 MLLM 的视觉编码器保持一致以减少分布差异。
- **输出**：每帧一个全局 embedding `candidate_feats ∈ R^{N×D_v}`，外加 patch tokens `patch_feats ∈ R^{N×P×D_v}` 用于后续细节打分。

#### 4.2.2 帧间差异评分

```python
diff_score[t] = 1 - cos_sim(candidate_feats[t], candidate_feats[t-1])
```

作用：识别"画面刚发生变化"的帧（动作开始、物体出现）。候选帧中差异分数高的优先考虑。

#### 4.2.3 与记忆库相似度

```python
novelty_score[t] = 1 - max_{m in memory_state} cos_sim(candidate_feats[t], m)
```

作用：识别"记忆库中尚未掌握的信息"，避免选已经被压缩存储的旧画面。

#### 4.2.4 用户问题交叉注意力（可选分支）

```python
query_relevance[t] = cross_attention_score(candidate_feats[t], user_query)
```

仅当 `user_query` 非空时启用。有问题的视频问答场景下，让采样器偏向选与问题相关的画面。

#### 4.2.5 去冗余评分（已选帧对比）

为避免选中彼此相似的多帧，使用一个动态维护的"已选集合"：

```python
redundancy_penalty[t] = max_{s in history_selected} cos_sim(candidate_feats[t], s)
```

Top-K 选择时，对已被选中帧施加 mask penalty，避免重复。

#### 4.2.6 决策网络（核心）

两种可选方案，根据实验决定：

**方案 A：可微 Top-K + MLP 打分器**

```python
class ScoreNet(nn.Module):
    def __init__(self, d_v, d_mem, d_query):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d_v + 1 + 1 + (d_query if d_query else 0), 256),
            nn.GELU(),
            nn.Linear(256, 1)
        )
    
    def forward(self, candidate_feats, diff_scores, novelty_scores, 
                redundancy_penalties, user_query):
        # 拼接每个候选帧的所有特征
        feats = torch.cat([
            candidate_feats,                        # [N, D_v]
            diff_scores.unsqueeze(-1),              # [N, 1]
            novelty_scores.unsqueeze(-1),           # [N, 1]
            redundancy_penalties.unsqueeze(-1),     # [N, 1]
            user_query.expand(N, -1) if user_query is not None else torch.zeros(N, 0)
        ], dim=-1)
        return self.proj(feats).squeeze(-1)  # [N] 每帧分数
```

Top-K 选择：
```python
# 在推理时
scores = score_net(...)
# 用 Gumbel-Top-K 或普通 topk + softmax 加权采样
topk_scores, topk_indices = torch.topk(scores, k=budget)
```

**方案 B：小型 Transformer 决策器（处理候选帧间关系）**

```python
class TransformerSampler(nn.Module):
    def __init__(self, d_v, nhead=4, num_layers=2):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_v, nhead=nhead)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Linear(d_v, 1)
    
    def forward(self, candidate_feats):
        # candidate_feats: [N, D_v]
        # 加位置编码以保留时序信息
        x = self.encoder(candidate_feats.unsqueeze(1)).squeeze(1)  # [N, D_v]
        return self.head(x).squeeze(-1)  # [N]
```

**推荐**：先用方案 A 跑通 baseline，方案 B 在需要捕捉候选帧间长程关系时（如场景转换检测）启用。

### 4.3 输出后处理

```python
def post_process(scores, selected_indices, timestamps):
    # 1. 时间戳空洞处理（关键，见 §6.1）
    # 如果选中帧时间戳跨度太大，补充"占位帧"以保持 3D-RoPE 连续
    filled_timestamps = fill_temporal_gaps(selected_indices, timestamps)
    
    # 2. 帧数动态调整
    # 如果选中帧 < budget，补充中等分数帧
    # 如果选中帧 > budget，保留 top-K
    
    # 3. 采样理由生成（可解释性）
    # 基于 diff_score / novelty_score / query_relevance 给出自然语言解释
    reasons = generate_reason_strings(selected_indices, scores)
    
    return selected_indices, filled_timestamps, reasons
```

---

## 5. 训练方案

### 5.1 训练范式选择

| 范式 | 优点 | 缺点 | 推荐度 |
|------|------|------|--------|
| 强化学习（REINFORCE / PPO） | 端到端优化下游任务 | 训练不稳定、reward 设计难 | ⭐⭐⭐⭐ |
| 模仿学习（GLAIVE 风格） | 训练稳定 | 需要"专家标注"或"伪标签" | ⭐⭐⭐⭐ |
| 监督学习（直接预测 GT 关键帧） | 最简单 | GT 关键帧不易获取 | ⭐⭐ |
| 弱监督（用下游 QA 准确率蒸馏） | 与任务对齐 | 信号稀疏 | ⭐⭐⭐ |

**推荐主方案**：模仿学习 + 弱监督联合训练。

### 5.2 模仿学习的伪标签生成

由于人工标注"哪些帧是关键帧"成本极高，采用如下伪标签流程：

```python
def generate_pseudo_labels(video, base_mllm):
    """
    1. 用 base_mllm 在均匀采样帧上回答问题
    2. 记录每个帧被 attention 集中的次数（attribution map）
    3. 选 attention 权重 top-K 帧作为"专家选择"
    """
    uniform_frames = uniform_sample(video, n=64)
    attribution = compute_attention_attribution(uniform_frames, base_mllm)
    expert_indices = topk(attribution, k=budget)
    return expert_indices
```

GLAIVE（NeurIPS 2024）的做法是用 LLM 作为教师生成 gaze prediction，本方案复用此思路。

### 5.3 弱监督损失

```python
L_active = α · L_quality - β · L_redundancy
```

各项定义：

```python
# L_quality: 下游任务的"质量"
# 用 base_mllm 在选中帧 vs 全帧上的回答差异作为软标签
L_quality = KL_divergence(
    p_base_mllm_answer_given_selected_frames,
    p_base_mllm_answer_given_all_frames
)

# L_redundancy: 选中帧之间的多样性
L_redundancy = mean_pairwise_cosine_similarity(selected_frames)

# 模仿学习损失
L_imitation = cross_entropy(
    sampler_scores,
    expert_indices_distribution
)

# 总损失
L_total = L_imitation + λ · L_quality - μ · L_redundancy
```

### 5.4 训练数据

| 数据集 | 用途 | 规模 |
|--------|------|------|
| Ego4D | 第一视角长视频，训练主动感知 | ~10K 视频 |
| ActivityNet | 多动作视频，训练动作边界检测 | ~20K 视频 |
| VideoHallucer | 含对抗样本，训练鲁棒性 | ~5K 视频 |
| 合成对抗数据 | 用 LLM 生成"诱导性问题"，增强训练 | ~2K |

### 5.5 训练资源

- 1-2 × A100（80G）
- 训练时长：3-5 天
- 视觉编码器冻结，仅训练决策网络 + LoRA 微调 base MLLM（如需端到端）

---

## 6. 与下游机制的耦合处理

### 6.1 与 Parallel 3D-RoPE 的时间戳空洞问题（关键风险）

**问题**：如果 Active Sampler 跳过了 t=1.5s 的帧，但保留了 t=1.0s 和 t=2.0s 的帧，那么 3D-RoPE 时间轴上 t=1.5s 时刻没有视觉 token，但模型在这一时刻可能要生成文本（如用户在 1.5s 提问），会出现"时间戳空洞"。

**三种处理方案**：

#### 方案 α：占位帧（推荐）

```python
def fill_temporal_gaps(selected_indices, timestamps, candidate_pool):
    """
    在选中帧之间补充低成本的占位帧（仅用 patch 平均值，无完整编码）
    占位帧不进入决策网络打分，但占住 3D-RoPE 时间戳
    """
    selected_set = set(selected_indices)
    full_timeline = []
    for t in candidate_pool.timestamps:
        if t in selected_set:
            full_timeline.append((t, 'real'))
        else:
            full_timeline.append((t, 'placeholder'))
    return full_timeline
```

- 优点：保持时间轴连续
- 缺点：占位帧增加少量计算（可只编码不存储）

#### 方案 β：时间戳跳跃编码

```python
# 3D-RoPE 允许"跳号"，模型学习处理不连续时间戳
selected_timestamps_used_as_is = selected_timestamps  # 不补充
```

- 优点：完全不增加计算
- 缺点：模型需要在训练时见过时间戳空洞样本，否则推理时性能下降

#### 方案 γ：禁用 3D-RoPE 时间轴共享，仅用空间轴

- 优点：完全绕开问题
- 缺点：失去时序对齐能力，方案 3.3 节（主动决策）中"何时该说"的判断可能受影响

**推荐**：方案 α（占位帧）。在计算开销可承受的前提下保留时间轴连续性。

### 6.2 与记忆库压缩模块的协同

Active Sampler 减少输入帧数后，记忆库压缩模块的工作模式需调整：

```python
# 原 MA-LMM 风格压缩
def compress_memory(memory_bank):
    # 在固定容量的记忆库上做合并
    pass

# 与 Active Sampler 协同后
def compress_memory(memory_bank, sampler_selected_history):
    # 优先保留 Active Sampler 标记为"高信息增益"的帧
    # 低增益帧更快被合并
    weights = sampler_selected_history.information_gain_scores
    return weighted_merge(memory_bank, weights)
```

### 6.3 与 wait/respond 决策的协调

两者都涉及"沉默"概念，但作用层面不同：

| 维度 | Active Sampler | wait/respond 决策 |
|------|---------------|------------------|
| 决策对象 | 是否处理这一**帧** | 是否生成这一**文本** |
| 触发时机 | 视频摄入时（视觉输入层） | 文本生成时（语言输出层） |
| 沉默的语义 | "不编码此帧" | "不生成此 token" |
| 错误代价 | 漏看关键帧 | 错过回答时机 |

**必须保证两者的沉默策略不冲突**：当 wait/respond 决策为"wait"时，Active Sampler 不应主动选过多帧浪费算力；可以通过共享一个"当前任务紧迫度"信号来协调：

```python
task_urgency = wait_respond_module.get_urgency()  # 0-1
budget = base_budget * (0.5 + task_urgency)  # 紧迫时多采样
```

### 6.4 与视觉编码器的接口

- **冻结 vs 微调**：推荐视觉编码器保持冻结，因为 Active Sampler 的目的是筛选而非改变视觉表征分布。
- **共享 vs 独立**：可以与下游 MLLM 共享同一个视觉编码器（节省显存），也可以使用独立的轻量编码器（避免干扰下游）。**推荐独立轻量编码器**，理由是 base MLLM 的视觉编码器（如 LLaVA-Video）通常较大，调用开销高。

---

## 7. 风险与缓解

| 风险 | 概率 | 影响 | 缓解措施 |
|------|------|------|---------|
| 漏看关键帧（误过滤） | 中 | 高 | 保留 bypass_mode + 动态 budget（信息量大时多采样） |
| 与 3D-RoPE 时间戳空洞冲突 | 高 | 中 | 采用 §6.1 方案 α 占位帧 |
| 训练不稳定（RL 模式） | 中 | 中 | 模仿学习 + 弱监督联合，RL 作为备选 |
| 训练数据偏差（伪标签质量低） | 中 | 中 | 用人工抽检 + 多教师集成 |
| 决策网络计算开销超过节省 | 低 | 中 | 决策网络 < 100M 参数，推理 < 10ms |
| 与下游任务联合训练时梯度冲突 | 中 | 中 | 分阶段训练：先单独训采样器，再联合微调 |

### 7.1 失败 fallback 策略

```python
class ActiveSamplerWithFallback:
    def __init__(self, base_sampler, fallback_threshold=0.3):
        self.base_sampler = base_sampler
        self.fallback_threshold = fallback_threshold
    
    def sample(self, candidate_frames):
        scores = self.base_sampler.score(candidate_frames)
        max_score = scores.max()
        
        # 如果所有候选帧分数都低（信息增益都不够），触发 fallback
        if max_score < self.fallback_threshold:
            return candidate_frames, mode='fallback_uniform'
        
        # 否则正常 Top-K
        return topk_frames, mode='active'
```

---

## 8. 验证实验设计

### 8.1 主实验

| 实验 | 目的 | 对比 |
|------|------|------|
| Active vs Uniform 采样 | 验证效率-精度 trade-off | LLaVA-Video 均匀采样 / 主动采样 |
| 不同 K 值的影响 | 找最优 budget | K = 4, 8, 16, 32 |
| 不同 backbone 的决策网络 | 验证轻量化可行性 | MLP vs Transformer vs 复杂网络 |

### 8.2 消融实验

| 消融项 | 验证目标 |
|--------|---------|
| 去掉 diff_score | 帧间差异是否必需 |
| 去掉 novelty_score | 记忆库新颖性是否必需 |
| 去掉 user_query 分支 | 无问题时性能 |
| 去掉 redundancy_penalty | 多样性约束是否必需 |
| 冻结 vs 微调视觉编码器 | 是否需要端到端微调 |

### 8.3 失败案例分析

必须做：
- 收集 50-100 个 Active Sampler 漏看关键帧导致回答错误的 case
- 分析漏看模式：是场景转换漏看？动作边界漏看？快速运动漏看？
- 据此调整训练数据和损失函数权重

### 8.4 评测指标

| 指标 | 计算方式 |
|------|---------|
| 任务精度 | QA 准确率（VideoMME / VideoHallucer） |
| 采样率 | 实际选中帧数 / 候选帧数 |
| 计算节省 | 相对均匀采样的 FLOPs 减少比例 |
| 延迟 | 单次决策 wall-clock time |
| 幻觉率 | VideoHallucer / POPE / HallusionBench 分数 |
| 漏看率 | 关键帧被漏掉的概率（人工抽检） |

---

## 9. 实现清单

### 9.1 文件结构

```
streaming-mllm-plan/
├── code/
│   ├── models/
│   │   └── active_sampler.py      ← 本模块主体
│   ├── data/
│   │   └── pseudo_label_generator.py  ← 伪标签生成
│   ├── training/
│   │   └── train_active_sampler.py    ← 训练脚本
│   └── eval/
│       ├── eval_active_vs_uniform.py  ← 主评测
│       └── failure_case_analysis.py   ← 失败案例分析
└── docs/
    ├── research-plan.md
    └── active-sampler-design.md   ← 本文档
```

### 9.2 核心接口（伪代码）

```python
# code/models/active_sampler.py

class ActiveSampler(nn.Module):
    def __init__(
        self,
        visual_encoder: nn.Module,           # 冻结的轻量视觉编码器
        score_net: nn.Module,                # 决策网络 (MLP or Transformer)
        d_v: int = 768,
        d_mem: int = 512,
        d_query: int = 4096,
        budget: int = 8,
        fallback_threshold: float = 0.3,
    ):
        super().__init__()
        self.visual_encoder = visual_encoder
        self.score_net = score_net
        self.budget = budget
        self.fallback_threshold = fallback_threshold
    
    def forward(
        self,
        candidate_frames: torch.Tensor,
        candidate_timestamps: torch.Tensor,
        history_selected: torch.Tensor,
        memory_state: torch.Tensor,
        user_query: Optional[torch.Tensor] = None,
    ) -> ActiveSamplerOutput:
        # 1. 编码候选帧
        with torch.no_grad():
            candidate_feats = self.visual_encoder(candidate_frames)  # [N, D_v]
        
        # 2. 计算各评分
        diff_scores = self.compute_diff_scores(candidate_feats)
        novelty_scores = self.compute_novelty_scores(candidate_feats, memory_state)
        redundancy_penalties = self.compute_redundancy(candidate_feats, history_selected)
        query_relevance = self.compute_query_relevance(candidate_feats, user_query)
        
        # 3. 综合打分
        scores = self.score_net(
            candidate_feats, diff_scores, novelty_scores,
            redundancy_penalties, query_relevance
        )
        
        # 4. Top-K 选择（含 fallback）
        if scores.max() < self.fallback_threshold:
            return self.uniform_fallback(candidate_frames, candidate_timestamps, scores)
        
        topk_scores, topk_indices = torch.topk(scores, k=self.budget)
        selected_frames = candidate_frames[topk_indices]
        selected_timestamps = candidate_timestamps[topk_indices]
        
        # 5. 后处理（时间戳空洞填充）
        filled_timeline = self.fill_temporal_gaps(
            topk_indices, selected_timestamps, candidate_timestamps
        )
        
        return ActiveSamplerOutput(
            selected_indices=topk_indices,
            selected_frames=selected_frames,
            selected_timestamps=selected_timestamps,
            selection_scores=scores,
            selected_reasons=self.generate_reasons(topk_indices, scores),
        )
```

### 9.3 开发里程碑

| 里程碑 | 交付物 | 时间 |
|--------|--------|------|
| M1 | ScoreNet + 简单 Top-K 跑通 | 第 1 周 |
| M2 | 伪标签生成 pipeline | 第 2 周 |
| M3 | 模仿学习训练完成 | 第 3 周 |
| M4 | 弱监督联合训练 | 第 4 周 |
| M5 | 与下游模块集成（时间戳空洞处理） | 第 5 周 |
| M6 | 主实验 + 消融完成 | 第 6-7 周 |

---

## 10. 待确认事项

- [ ] 决策网络最终选方案 A（MLP）还是方案 B（Transformer）—— 取决于实验
- [ ] 占位帧策略（方案 α）的具体实现成本是否可接受 —— 需要实测
- [ ] 与 base MLLM 的视觉编码器是否共享 —— 显存 vs 干扰 trade-off
- [ ] wait/respond 决策的"紧迫度信号"如何共享 —— 接口设计待细化
- [ ] 伪标签生成中"专家"的选取标准 —— 待与 base MLLM 选择一并决定

---

## 附录：术语速查

| 术语 | 含义 |
|------|------|
| 候选帧池 | 当前时间窗内待筛选的原始帧 |
| 信息增益 | 一帧能为下游任务带来的新信息量估计 |
| 时间戳空洞 | Active Sampler 跳过的帧在 3D-RoPE 时间轴上留下的空缺 |
| 占位帧 | 用于填补时间戳空洞的低成本帧 |
| 伪标签 | 由 base MLLM 或人工生成的"哪些帧是关键帧"标注 |
| Fallback | 主动采样器失效时切换到均匀采样的安全机制 |

---

## 版本日志

| 版本 | 日期 | 修改 |
|------|------|------|
| v1.0 | 2026-09-21 | 初版设计方案 |

---

*本文档与 `research-plan.md` 配套使用，详细实施过程中如发现需要调整，将在此文档中更新并同步主文档。*
