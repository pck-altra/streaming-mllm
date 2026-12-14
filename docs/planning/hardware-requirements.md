# 硬件需求清单

> 流式视频 MLLM + Active Sampler 完整研究项目的硬件资源需求汇总
> 版本 v1.0 · 2026-09-21
> 父文档：`research-plan.md`、`active-sampler-design.md`

---

## 0. 快速结论

| 工作内容 | 最低配置 | 推荐配置 | 估算成本 |
|---------|---------|---------|---------|
| **Baseline 推理（VideoLLM-online-8B）** | RTX 3090 24G | A100 40G | 200-300 元（云） |
| **Active Sampler 训练** | RTX 3090 24G | A100 40G | 150-250 元（云） |
| **完整评测（3 个 benchmark × 4 种 ablation）** | A100 40G | A100 80G | 400-600 元（云） |
| **整体项目累计** | — | **A100 40G × 60-80 小时** | **800-1200 元** |

**本地设备评估**：M4 MacBook 24GB 内存 + Metal 3 GPU **无法满足任何 GPU 推理任务**（PyTorch CUDA、flash-attn 均不支持），仅适合写代码、调逻辑。

---

## 1. 整体需求一览

### 1.1 三类硬件任务

```
┌────────────────────────────────────────────────────┐
│ A. Baseline 推理与评测（必须）                       │
│    - VideoLLM-online-8B 原版推理                    │
│    - VideoHallucer / POPE / HallusionBench 评测     │
│    - 需要 CUDA + 24GB+ 显存                         │
├────────────────────────────────────────────────────┤
│ B. Active Sampler 训练（必须）                       │
│    - 决策网络 + LoRA 微调 base MLLM                  │
│    - 模仿学习 + 弱监督联合                           │
│    - 需要 CUDA + 24GB+ 显存                         │
├────────────────────────────────────────────────────┤
│ C. 论文实验矩阵（必须）                              │
│    - 主实验 4 种 ablation × 3 个 benchmark           │
│    - 失败案例分析、采样率-精度曲线                   │
│    - 需要 CUDA + 40GB+ 显存（A100 起步）             │
└────────────────────────────────────────────────────┘
```

### 1.2 依赖项对硬件的硬性要求

| 依赖 | 硬件要求 | 来源 |
|------|---------|------|
| `pytorch-cuda=12.1` | **NVIDIA GPU + CUDA 12.1+** | VideoLLM-online 安装脚本 |
| `flash-attn` | **NVIDIA Volta+ 架构**（V100/A100/3090/4090 等） | flash-attn 官方 |
| `bitsandbytes` | NVIDIA GPU（4-bit 量化用） | bitsandbytes 官方 |
| `deepspeed` | 多卡训练时需要（可选） | VideoLLM-online 安装脚本 |
| `peft` | 无特殊硬件要求 | HuggingFace |
| `transformers 4.55.4` | 无特殊硬件要求 | HuggingFace |

**Apple Silicon（Metal / MPS）全面不兼容**：上述任何一个依赖都会失败。

---

## 2. Baseline 推理需求

### 2.1 官方推荐配置

来源：[showlab/VideoLLM-online GitHub README](https://github.com/showlab/videollm-online)

> "high speed (5 ~ 10 FPS on NVIDIA 3090 GPU, 10 ~ 15 FPS on A100 GPU) on long-form videos (10 minutes)"

| 组件 | 官方配置 | 备注 |
|------|---------|------|
| GPU | NVIDIA 3090 / A100 | 单卡即可 |
| 显存 | 24GB+（3090） / 40-80GB（A100） | 10 分钟视频需要 KV cache |
| 内存 | 32GB+ | 数据加载、预处理 |
| 磁盘 | 50GB+ | 模型权重 + 缓存 |
| 操作系统 | Linux（Ubuntu 20.04+） | 官方脚本是 Linux 静态二进制 |
| Python | ≥ 3.10 | 推荐 3.10-3.12 |

### 2.2 模型权重占用

| 版本 | LLM | 视觉编码器 | 推理显存（FP16） |
|------|-----|-----------|----------------|
| videollm-online-8b-v1 | Llama-3-8B-Instruct | SigLIP-large-patch16-384 | ~20-22GB |
| videollm-online-8b-v1+ | Llama-3-8B-Instruct | SigLIP-large-patch16-384 | ~22-25GB |

视频越长 KV cache 占用越大，10 分钟视频约需额外 3-5GB。

### 2.3 4-bit 量化降配方案

如果只有 8-12GB 显存（如 4060 Laptop），可用 4-bit 量化：

| 组件 | 配置 |
|------|------|
| GPU | RTX 3060 12G / RTX 4060 8G（勉强）/ T4 16G（推荐） |
| 量化 | bitsandbytes NF4 4-bit |
| 视频长度限制 | ≤ 2 分钟（约 240 帧 @ 2FPS） |
| 推理速度 | 1-2 FPS |
| 精度损失 | 5-10% |

**注意**：4-bit 量化下，Active Sampler 的训练和评测都需要重新校准（伪标签质量会受影响），不推荐用于最终实验。

### 2.4 Baseline 推理所需时长

| 任务 | 时长（3090 24G） | 时长（A100 40G） |
|------|----------------|----------------|
| 跑通官方 demo | 0.5 小时 | 0.5 小时 |
| 跑通 OVO benchmark（VideoHallucer） | 3-5 小时 | 2-3 小时 |
| 跑通 POPE | 1-2 小时 | 1 小时 |
| 跑通 HallusionBench | 1-2 小时 | 1 小时 |
| **Baseline 评测合计** | **6-9 小时** | **4-5 小时** |

---

## 3. Active Sampler 训练需求

### 3.1 训练方案对硬件的需求

| 训练组件 | 模型规模 | 显存需求（FP16） | 推荐显存 |
|---------|---------|----------------|---------|
| 决策网络 ScoreNet（MLP） | ~5M 参数 | <1GB | 集成到主训练里 |
| 决策网络 ScoreNet（Transformer） | ~50M 参数 | 2-3GB | 集成到主训练里 |
| LoRA 微调 Llama-3-8B | rank=16, ~20M 参数 | 10-15GB | 24GB+ |
| LoRA 微调 + 决策网络联合 | rank=16 + ScoreNet | 12-18GB | 24GB+ |
| 全量微调决策网络 + 冻结 LLM | ScoreNet + frozen Llama | 20-22GB | 24GB+ |
| 伪标签生成（base MLLM 推理） | Llama-3-8B 推理 | 20-22GB | 24GB+ |

**推荐**：决策网络 + LoRA 联合训练，单卡 24GB 起步。

### 3.2 训练数据规模

| 数据集 | 规模 | 用途 |
|--------|------|------|
| Ego4D Narration Stream | 113K 片段 | 模仿学习伪标签 |
| Ego4D GoalStep Stream | 21K 片段 | 模仿学习伪标签 |
| ActivityNet | 20K 视频 | 辅助训练 |
| VideoHallucer | 5K 视频 | 对抗样本训练 |

### 3.3 训练时长估算

| 训练阶段 | 数据量 | 3090 24G | A100 40G | A100 80G |
|---------|--------|---------|---------|---------|
| 伪标签生成（base MLLM 推理） | 134K 片段 × 64 帧 | 30-40 小时 | 15-20 小时 | 10-15 小时 |
| 决策网络预训练（模仿学习） | 134K 片段 × 100 epoch | 15-20 小时 | 8-12 小时 | 5-8 小时 |
| 决策网络 + LoRA 联合微调 | 134K 片段 × 30 epoch | 12-18 小时 | 6-10 小时 | 4-6 小时 |
| **合计** | — | **60-80 小时** | **30-40 小时** | **20-30 小时** |

### 3.4 多卡训练

如果预算允许多卡：

| GPU 数量 | 训练加速比 | 适用场景 |
|---------|----------|---------|
| 1 × A100 40G | 1× | 推荐起步 |
| 2 × A100 40G | ~1.7× | 减少训练时间 |
| 4 × A100 40G | ~3× | 大幅减少训练时间（需 DeepSpeed） |
| 1 × A100 80G | ~1.3× | 单卡大显存，长 batch 训练 |

DeepSpeed ZeRO-2 在 2-4 卡上效果最佳，更大规模需要 ZeRO-3 + 优化器分片。

---

## 4. 完整评测实验需求

### 4.1 实验矩阵

参考 `research-plan.md` §6 主结果实验设计：

| 实验 | 配置数 | 每个配置推理时长 | 合计（3090） |
|------|-------|----------------|------------|
| 主实验：4 种配置 × 3 benchmark | 12 | 6-9 小时 | 72-108 小时 |
| 消融实验：5 个子项 × 3 benchmark | 15 | 6-9 小时 | 90-135 小时 |
| 失败案例分析 | 50-100 视频 | 1-2 小时 | 1-2 小时 |
| 采样率-精度曲线 | 4 个 budget × 3 benchmark | 2-3 小时 | 24-36 小时 |
| **合计** | — | — | **200-280 小时** |

### 4.2 推荐配置

| 资源 | 推荐 |
|------|------|
| GPU | **A100 40G × 1** |
| 内存 | 64GB |
| 磁盘 | 200GB（模型权重 + 数据集 + checkpoint + 日志） |
| 网络 | ≥ 100Mbps（下载数据集） |

### 4.3 时长优化

| 优化手段 | 加速比 | 备注 |
|---------|-------|------|
| vLLM / TGI 推理框架 | 2-3× | 替换 HuggingFace generate |
| 4-bit 量化推理 | 1.5-2× | 仅 ablation 阶段用 |
| 多卡并行 | N× | 线性加速 |
| Batch size 调优 | 1.2-1.5× | 视显存上限调整 |

启用 vLLM 后，主实验矩阵可压缩到 30-50 小时。

---

## 5. 云 GPU 平台推荐

### 5.1 国内平台

| 平台 | A100 40G 单价 | 优势 | 劣势 |
|------|-------------|------|------|
| **AutoDL** | ~5-7 元/小时 | 价格便宜、镜像丰富、社区活跃 | 需要学生认证或邀请 |
| **恒源云** | ~5-6 元/小时 | 价格便宜、套餐灵活 | 界面略复杂 |
| **矩池云** | ~6-8 元/小时 | 学术用户友好 | 价格略高 |
| **阿里云 PAI** | ~10-15 元/小时 | 稳定、企业级 | 价格贵 |
| **腾讯云 TI** | ~10-12 元/小时 | 生态完整 | 价格贵 |

### 5.2 国际平台

| 平台 | A100 单价 | 优势 | 劣势 |
|------|---------|------|------|
| **Google Colab Pro+** | ~$10/月 + 按量 | 无需配置、Jupyter 友好 | 显存 40G 但不稳定 |
| **AWS Sagemaker** | ~$3-5/小时 | 生态完整 | 需要信用卡 |
| **Lambda Cloud** | ~$1.1/小时 | 价格便宜 | 需要国际信用卡 |
| **Vast.ai** | ~$1-2/小时 | 最便宜 | 机器质量参差 |

### 5.3 推荐方案

**首选 AutoDL**：国内可直接访问、价格低、镜像多、支持 A100 / 3090 / 4090 多档选择。

**次选恒源云**：价格略低但用户体验稍差。

**备选 Colab Pro+**：如果只是验证 demo 阶段，月费 $10 比小时制更划算。

---

## 6. 总体预算估算

### 6.1 时间预算

| 阶段 | 推荐 GPU | 推荐时长 |
|------|---------|---------|
| 环境搭建 + baseline 跑通 | A100 40G | 1-2 天 |
| Baseline 评测 | A100 40G | 2-3 天 |
| Active Sampler 实现 + 单元测试 | 本地 + 云端 | 1 周 |
| 决策网络预训练 | A100 40G | 3-5 天 |
| 联合微调 | A100 40G | 3-5 天 |
| 主实验 + 消融实验 | A100 40G | 2-3 周 |
| 论文写作 | 本地 | 持续 |
| **总时长** | — | **6-8 周** |

### 6.2 现金预算（云 GPU）

| 档位 | 估算成本 | 适用场景 |
|------|---------|---------|
| 极简版（只跑主实验） | 600-800 元 | 时间紧迫、预算有限 |
| **推荐版（主实验 + 消融）** | **800-1200 元** | **标准研究项目** |
| 充足版（含失败案例分析、超参搜索） | 1500-2000 元 | 顶会投稿冲刺 |

### 6.3 折中方案

如果预算紧张，可分阶段执行：

1. **第 1 个月（500 元）**：baseline 跑通 + 评测 + Active Sampler 实现
2. **第 2 个月（500 元）**：决策网络训练 + 主实验
3. **第 3 个月（300 元）**：消融 + 论文实验补全

---

## 7. 硬件不满足时的降级策略

### 7.1 显存不足（< 24GB）

| 措施 | 显存节省 | 精度影响 |
|------|---------|---------|
| 4-bit 量化（bitsandbytes） | -50% 模型显存 | 5-10% 任务精度损失 |
| 8-bit 量化 | -25% 模型显存 | 2-3% 精度损失 |
| 模型并行（多卡） | 按卡数分配 | 无 |
| 视频长度截断（≤ 2 分钟） | -50% KV cache | 限制任务场景 |

### 7.2 算力不足（< A100）

| 措施 | 加速效果 | 适用 |
|------|---------|------|
| 启用 vLLM 推理 | 2-3× | 推理场景 |
| 启用 FlashAttention-2 | 1.5-2× | 训练场景 |
| 启用 DeepSpeed ZeRO-2 | 多卡线性加速 | 多卡训练 |
| 减小 batch size | 不加速但能跑 | 显存不足时 |

### 7.3 时间不足

| 措施 | 节省时间 | 影响 |
|------|---------|------|
| 只跑主实验不做消融 | -50% | 论文实验部分薄弱 |
| 用 v1 替代 v1+ | -10% | 视觉表征略弱 |
| 用 1 个 benchmark 替代 3 个 | -65% | 评测覆盖度不足 |
| 减少 ablation 配置数 | -30-50% | 削弱论证力度 |

**强烈不推荐**用任何形式的降级作为最终实验方案，会显著影响论文质量。

---

## 8. 数据与存储需求

### 8.1 数据集磁盘占用

| 数据集 | 视频数 | 大小 |
|--------|-------|------|
| Ego4D | ~10K | ~500GB（原始）+ ~50GB（预处理后 2FPS） |
| ActivityNet | ~20K | ~100GB |
| VideoHallucer | ~5K | ~30GB |
| VideoMME | ~900 | ~50GB |
| POPE | 静态图 | ~10GB |
| HallusionBench | 静态图 | ~5GB |
| **合计** | — | **~750GB 原始 / ~150GB 预处理后** |

### 8.2 模型权重

| 模型 | 大小 |
|------|------|
| Meta-Llama-3-8B-Instruct | ~16GB |
| SigLIP-large-patch16-384 | ~1.5GB |
| VideoLLM-online-8b-v1+ (PEFT) | ~50MB（仅 LoRA 权重） |
| Active Sampler 决策网络 | ~50-200MB |
| **合计** | **~20GB** |

### 8.3 推荐存储配置

| 用途 | 推荐容量 | 备注 |
|------|---------|------|
| 数据集 | 500GB | 原始 + 预处理各一份 |
| 模型权重 | 50GB | 所有版本 |
| Checkpoint + 日志 | 100GB | 训练中间产物 |
| **总磁盘** | **650GB+** | 推荐 1TB SSD |

云端推荐至少 200GB 系统盘 + 500GB 数据盘。

---

## 9. 环境配置清单

### 9.1 软件栈

```bash
# Python
Python 3.10.x 或 3.11.x（不推荐 3.12+，依赖兼容性问题）

# CUDA
CUDA 12.1 + cuDNN 8.9

# PyTorch
pip install torch==2.7.1 torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu121

# 核心依赖
pip install transformers==4.55.4 accelerate peft
pip install flash-attn==2.7.4.post1 --no-build-isolation
pip install bitsandbytes
pip install deepspeed  # 多卡训练用

# 视频处理
pip install moviepy decord
apt-get install -y ffmpeg  # 最新版

# 评测与可视化
pip install wandb tensorboard
pip install opencv-python

# 其他
pip install Levenshtein editdistance submitit gradio omegaconf
```

### 9.2 关键版本约束

| 包 | 版本要求 | 原因 |
|---|---------|------|
| `pytorch` | 2.7.1+cu128（官方最新更新） | VideoLLM-online 2025-09-03 更新指定 |
| `transformers` | 4.55.4 | 与 PEFT 兼容 |
| `flash-attn` | ≥ 2.7.4 | Ada Lovelace 优化 |
| `peft` | ≥ 0.11 | LoRA 训练 |
| `bitsandbytes` | ≥ 0.43 | 4-bit 量化 |

### 9.3 国内镜像加速（可选）

```bash
# pip 清华源
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# HuggingFace 国内镜像
export HF_ENDPOINT=https://hf-mirror.com
```

---

## 10. 当前本地环境评估

### 10.1 已确认情况

| 项 | 状态 |
|---|------|
| OS | macOS Darwin 24.5.0 |
| CPU | Apple M4 |
| 内存 | 24GB |
| 磁盘可用 | 158GB |
| Python | 3.14.5（**过新，依赖兼容性差**） |
| Conda | 24.11.3（已装） |
| ffmpeg | 8.0（已装） |
| PyTorch / CUDA 依赖 | **未安装** |
| Apple Silicon GPU | Metal 3（**不支持 CUDA**） |

### 10.2 适配性结论

**本地不能运行任何 GPU 推理任务**：
- ❌ VideoLLM-online 8B 推理
- ❌ Active Sampler 训练
- ❌ Benchmark 评测

**本地能做的事**：
- ✅ 阅读代码、画数据流图
- ✅ Active Sampler 决策网络的 CPU 实现（mock 数据测试）
- ✅ 伪标签生成脚本的逻辑测试（不用真模型）
- ✅ 论文写作
- ✅ 数据预处理脚本开发

### 10.3 推荐的本地 + 云端分工

| 任务 | 本地 | 云端 |
|------|-----|------|
| 代码编写 | ✅ | — |
| 单元测试（mock 数据） | ✅ | — |
| 数据预处理 | ✅（小数据集） | ✅（大数据集） |
| 模型推理 | ❌ | ✅ |
| 模型训练 | ❌ | ✅ |
| 论文写作 | ✅ | — |

---

## 11. 行动清单

按优先级：

- [ ] **P0**：在云平台（推荐 AutoDL）租用 A100 40G，启动 base 环境镜像
- [ ] **P0**：下载 Meta-Llama-3-8B-Instruct + SigLIP-large-patch16-384 + videollm-online-8b-v1+ 权重
- [ ] **P0**：跑通官方 gradio demo，确认 baseline 能工作
- [ ] **P0**：跑通 VideoHallucer / POPE / HallusionBench 三个 baseline 评测
- [ ] **P1**：本地实现 Active Sampler 决策网络 + 单元测试
- [ ] **P1**：云端生成伪标签（用 base MLLM）
- [ ] **P1**：云端训练决策网络（模仿学习阶段）
- [ ] **P2**：云端联合微调（决策网络 + LoRA）
- [ ] **P2**：云端跑主实验矩阵
- [ ] **P3**：云端跑消融实验
- [ ] **P3**：失败案例分析
- [ ] **P3**：采样率-精度曲线绘制

---

## 版本日志

| 版本 | 日期 | 修改 |
|------|------|------|
| v1.0 | 2026-09-21 | 初版硬件需求清单 |
