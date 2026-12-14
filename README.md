# 流式视频 MLLM 实验

本项目用本地 SmolVLM2-500M 比较视频采样策略，分别记录选出的帧能否覆盖答题证据，以及模型是否答对。

| 实验 | 设计 | 实验记录 |
|---|---|---|
| 第一周 | 10 段视频，4 Hz 和 1 Hz 均匀采样 | [结果与配置](experiments/week1/README.md) |
| 第二周 | 30 段视频，每题 2 帧，对比均匀、帧差与助手审图选帧 | [结果与配置](experiments/week2/README.md) |

[研究计划](docs/planning/research-plan.md) · [主动采样器设计](docs/planning/active-sampler-design.md) · [硬件估算](docs/planning/hardware-requirements.md) · [开题汇报材料](docs/presentation)

## 本地运行

原实验环境为 Windows、RTX 4060 Laptop GPU、llama.cpp b13263 Vulkan 版和 Python 3.11。代码在本地启动推理服务。若已有两周实验的本地部署，按下表把资源放入仓库对应位置即可。

| 本地路径 | 所需内容 |
|---|---|
| experiments/week1/runtime/llama/ | llama-server.exe 与同版本依赖库 |
| experiments/week1/model/ | SmolVLM2-500M-Video-Instruct-Q8_0.gguf 与 mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf |
| experiments/week1/data/ 与 experiments/week2/data/ | 对应题单引用的原始视频 |
| experiments/week1/questions.csv | video, query_s, evidence_start_s, evidence_end_s, question, option_a, option_b, gold |
| experiments/week2/annotations.csv | video, query_s, question, option_a, option_b, gold, week1, evidence_slots, review_slots |

题单编码为 UTF-8，gold 取 A 或 B。第二周的 evidence_slots 使用 JSON 嵌套列表，每个子列表对应一个所需证据阶段可接受的候选编号。review_slots 是两个递增的候选编号。两者均从 0 开始，候选帧频率为 4 Hz。复现报告中的数值需使用原实验的本地题单与视频。

从仓库根目录用 Python 运行：

```powershell
python -m pip install numpy==1.26.4 opencv-python-headless==4.11.0.86
python experiments/week1/run.py
python experiments/week2/run.py
```

若复用原部署中的便携 Python，将其放在 experiments/week1/runtime/python/，即可双击各周的 run.cmd。运行结果写入各周目录的 predictions.csv 和 server.log。

[GGUF 权重](https://huggingface.co/ggml-org/SmolVLM2-500M-Video-Instruct-GGUF/tree/ccd7aae53bcb1997355c2f094959e72b3642ce17) · [llama.cpp 运行时](https://github.com/ggml-org/llama.cpp/releases/tag/b13263) · [UCF101 视频子集](https://huggingface.co/datasets/sayakpaul/ucf101-subset)
