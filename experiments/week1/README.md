# 第一周本地视频问答基线

在 Windows 上双击 run.cmd，或在本目录的 PowerShell 中执行 `.\run.cmd`。保留整个 week1 目录。所需模型、运行时、视频和题单的本地路径见[仓库首页](../../README.md)。脚本在本机回环地址的临时端口启动 llama-server，完成后退出。成功复跑会更新 predictions.csv 和 server.log。

## 实验口径

- NVIDIA RTX 4060 Laptop GPU，8 GB 显存。llama.cpp b13263，Vulkan0。SmolVLM2-500M-Video-Instruct 的语言权重为 Q8_0，视觉投影器为 F16。模型仓库版本 ccd7aae53bcb1997355c2f094959e72b3642ce17。Python 3.11.9、OpenCV 4.11.0、NumPy 1.26.4。
- 从 UCF101_subset/test 中按类别名排序取前十类，每类取文件名排序第一段。英文二选一问题、答案和证据区间由本次审阅视频画面后编写。查看 questions.csv。证据区间是可核查的参考片段，其他时刻也可能包含线索。
- 每段视频预先指定提问时刻，从视频起点以 4 Hz 或 1 Hz 取样。采样时刻向下取最近的源视频帧，截止时刻包含在可见范围内。1 Hz 组所用帧是 4 Hz 组的子集。输入为按时间排序的 JPEG 多图，使用视频前缀模拟流式可见性。每题独立推理。
- 模型看到所选画面、问题及选项。文件名、类别、人工答案与证据标注均不进入提示。每组先预热一次。交替安排两组先后顺序。温度 0，种子 42，最多生成 8 个 token，禁用提示缓存。用原始回答开头的 A/B 评分。每次从打开视频计时到取得回答，包含解码、选帧、JPEG 编码、本地传输和推理，不含模型启动和等待视频播放的时间。
- predictions.csv 的 indices 为从 0 开始的源视频帧号，timestamps_s 为相应秒数。evidence_hit 表示至少一帧落入标注区间，correct 为二选一判分。每组每题计时一次。

## 首次运行结果

| 采样 | 答对 | 总输入帧数 | 命中证据区间 | 每题耗时中位数 |
|---|---:|---:|---:|---:|
| 4 Hz | 8/10 | 117 | 10/10 | 0.735 秒 |
| 1 Hz | 8/10 | 32 | 9/10 | 0.233 秒 |

眼妆题仅高频组答对，平衡木题仅低频组答对，卧推器械题两组均错。低频组在投篮球题未命中所标注的出手区间却答对。首轮只用于验证本地推理、时间约束及配对评测流程。样本小、题型固定，单次耗时会随本机负载变化。

[模型](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) · [GGUF 权重](https://huggingface.co/ggml-org/SmolVLM2-500M-Video-Instruct-GGUF) · [视频来源](https://huggingface.co/datasets/sayakpaul/ucf101-subset) · [运行时](https://github.com/ggml-org/llama.cpp/releases/tag/b13263)

