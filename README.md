# Draftout

Local development workspace for `verl`, copied from Vision-OPD. The existing
modifications inside `verl/` are preserved; this is not a fresh upstream checkout.

## Development

The existing conda environment is `vision-opd`. It uses the source in this directory
through an editable installation:

```bash
conda activate vision-opd
cd /data/xiyan.zhao/work/Draftout
python -m pip install --no-deps --no-build-isolation -e .
```

Changes to Python source are used by newly started processes. Restart running
Python processes or notebook kernels after editing code.

To verify the installed source location from outside the repository:

```bash
cd /tmp
python -c "import verl; print(verl.__file__)"
```

The expected path is `/data/xiyan.zhao/work/Draftout/verl/__init__.py`.
`requirements.txt` retains the dependency snapshot inherited from Vision-OPD.

## Checkpoint merging

The retained helper invokes `verl.model_merger`. Supply a checkpoint directory
containing an `actor/` subdirectory:

```bash
bash /data/xiyan.zhao/work/Draftout/scripts/merge_checkpoint.sh /path/to/checkpoint
```

The helper replaces existing top-level files in the checkpoint directory with
merged model files and preserves the `actor/` shards.

## License

Apache-2.0; see `LICENSE` and the notices in individual source files.

## EmoSet / Emotion6 / EMO8 纯推理评估

入口为 `emotion_eval/infer.py`，默认加载本地
`/data/xiyan.zhao/work/model/Qwen3.5-2B`，只执行图像分类推理和评分。
默认关闭 thinking、贪心生成，不训练、不更新权重。模型调用使用
[Transformers 的 Qwen3.5 多模态接口](https://huggingface.co/docs/transformers/v5.5.0/en/model_doc/qwen3_5)。
三个数据集统一以 BF16 加载模型：Python 入口默认 `--dtype bfloat16`，启动脚本也显式传入该设置。

- **EmoSet**：读取 `dataset/EMOSET/test.json`，共 **17,716** 张；
  真值来自每张图片对应的 `annotation/*.json` 的 `emotion`，并核对测试清单中的类别。
- **Emotion6**：按已确认的范围，评估 `dataset/Emotion6/Emotion6/images/` 下全部 **1,980** 张；
  真值使用图片父目录名：`anger, disgust, fear, joy, sadness, surprise`。
  本地没有独立测试划分，因此结果标记为全量评估；不使用 `ground_truth.txt` 的情绪分布。
- **EMO8**：将 `dataset/EMO8/train/`（7,141 张）、`val/`（889 张）、`test/`（900 张）
  合并为评估集，共 **8,930** 张，全部只用于推理。真值来自类别目录名，其中 `sad` 映射为
  `Sadness`，其余七类与 EmoSet 同名。结果中的 split 为 `all_train_val_test_as_test`；
  样本 ID 保留 `train/`、`val/`、`test/` 前缀，避免不同划分下同名文件相互覆盖。
- 模型只接收 RGB 图片和固定分类提示词；图片文件名、路径、真值不会进入提示词。

类别统一使用 `emotion_eval/data.py` 中 `LABELS` 的写法，目前为首字母大写。
读取标注、目录类别及解析模型回答时忽略大小写，例如 `awe`、`Awe`、`AWE` 都映射为 `Awe`；
图片路径和文件名保持原样。Prompt 要求按候选列表的大小写输出，评分也兼容大小写差异。

启动脚本默认使用已有的 `vision-opd` 解释器（当前为 Python 3.12、
PyTorch 2.10.0、Transformers 5.5.0、torchvision 0.25.0、Pillow 12.0.0、Accelerate 1.12.0）。
无需安装本项目或训练依赖；默认 base Python 的 Transformers 版本不支持此模型。
可用 `PYTHON_BIN=/path/to/python` 覆盖解释器。模型和处理器均只从本地加载。

在启动脚本中修改 `model_path` 可以选择模型，默认是
`/data/xiyan.zhao/work/model/Qwen3.5-4B`；运行 2B 时改为
`/data/xiyan.zhao/work/model/Qwen3.5-2B`。也可用 `MODEL_PATH` 环境变量或命令行 `--model` 覆盖，例如：

```bash
bash scripts/run_emotion_baseline.sh \
  --model /data/xiyan.zhao/work/model/Qwen3.5-4B \
  --output-dir outputs/qwen35_4b_emotion
```

这里指定独立输出目录可保留 2B 的结果；不指定时沿用默认目录并覆盖所选数据集的旧结果。

在 `scripts/run_emotion_baseline.sh` 中修改 `datasets=(...)` 即可选择要运行的数据集：

| 脚本参数 | 评估范围 |
| --- | --- |
| `datasets=(emoset)` | 只运行 EmoSet 官方测试集，17,716 张 |
| `datasets=(emotion6)` | 只运行 Emotion6 全部 1,980 张 |
| `datasets=(emo8)` | 只运行 EMO8 全部 8,930 张，合并 train、val、test |
| `datasets=(emoset emotion6)` | 只运行 EmoSet 和 Emotion6 |
| `datasets=(emoset emotion6 emo8)` | 三个数据集都运行（默认） |

也可通过命令行 `--datasets emoset`、`--datasets emotion6`、`--datasets emo8` 或
`--datasets emoset emotion6 emo8` 覆盖脚本中的选择，也可以任意组合。

每批处理的图片数由脚本中的 `batch_size` 控制（当前为 `64`），可直接修改这个变量，
也可用命令行 `--batch-size 8` 覆盖；`--batch_size 8` 是等价写法。
例如：

```bash
bash scripts/run_emotion_baseline.sh --batch-size 8 --output-dir outputs/emotion_bs8
```

批量大小需按可用显存调整。默认从头运行并覆盖所选数据集的旧结果；如需保留旧结果，
请使用新的 `--output-dir`。显式使用 `--resume` 时，`batch_size` 必须与原运行一致。

脚本默认设置 `CUDA_VISIBLE_DEVICES=0`，可直接编辑这行的默认卡号，
也可在启动命令前设置环境变量覆盖。`--device cuda:0` 表示可见 GPU 中的第一张；
例如 `CUDA_VISIBLE_DEVICES=1` 时，`cuda:0` 对应物理 GPU 1。

Baseline 与 DeepSeek 共用 `emotion_eval/prompts.py` 中的 `DEEPSEEK_EMOTION_PROMPT`，可直接修改。
模型先在 `<draft>...</draft>` 中用 2–4 句话解释图像依据，再以 `\boxed{类别}` 给出最终答案。
三个数据集使用同一模板，各自填入对应的候选类别；EmoSet 的提示词与 DeepSeek 完全一致。
`{labels}` 是唯一会被自动替换的占位符，请保留它；程序按当前数据集填入合法类别列表。
模板中的 `\boxed{{LABEL}}` 使用双大括号转义，填入类别列表后变为 `\boxed{LABEL}`。
推理代码导入该字符串，填入类别后作为 `prompt` 参数传给 `predictor.predict()`。
修改提示词后直接运行会从头覆盖旧结果；如需保留旧结果，请使用新的 `--output-dir`。
`--resume` 要求提示词与原运行一致，不能续跑旧版仅输出标签的实验。
新实验可运行 `bash scripts/run_emotion_baseline.sh --output-dir outputs/qwen35_emotion_draft_sampled`。

启动脚本默认采用非 thinking 图像任务的采样参数：`do_sample=true`、`temperature=0.7`、
`top_p=0.8`、`top_k=20`、`min_p=0`、`presence_penalty=1.5`、`repetition_penalty=1`，基础 seed 为 42。
Transformers 5.5 没有原生 presence penalty；本项目用 logits processor 对已生成 token 一次性扣分，
不惩罚提示词中的 token。参数可通过同名命令行选项覆盖，例如 `--temperature 0.7 --seed 42`。
直接运行 Python 入口仍默认贪心；启动脚本恢复旧贪心行为需要同时传 `--no-do-sample --presence-penalty 0`。

只用物理 GPU 0、3，依次运行 2B 和 4B 的三数据集采样基线：

```bash
bash scripts/run_emotion_sampling_baselines.sh
```

该脚本每个模型分成两份在双卡上并行，batch 为每卡 64，输出分别是
`outputs/qwen35_2b_emotion_draft_sampled_seed42` 和 `outputs/qwen35_4b_emotion_draft_sampled_seed42`。
可添加 `2B` 或 `4B` 仅运行一个模型；默认使用 `--resume`，聚合前验证完整样本覆盖。
采样结果保存版本 3 的完整解码配置；随机种子由基础 seed 和原始 batch 样本 ID 派生。
中断续跑保持原始 batch，部分写入的 batch 会重算后仅补写缺失记录；更改 batch、seed 或采样参数会拒绝续跑。

```bash
cd /data/xiyan.zhao/work/Draftout

# 仅检查三个数据集的路径、标注和类别数量，不加载模型、不修改输出
bash scripts/run_emotion_baseline.sh --dry-run

# GPU 小样本试跑：每个数据集前 5 张，使用独立输出目录
CUDA_VISIBLE_DEVICES=0 bash scripts/run_emotion_baseline.sh \
  --device cuda:0 --limit 5 --output-dir outputs/emotion_smoke

# 完整评估三个数据集，从头运行并覆盖旧结果
CUDA_VISIBLE_DEVICES=0 bash scripts/run_emotion_baseline.sh \
  --device cuda:0 --batch-size 1

# 仅评估 Emotion6；改成 --datasets emoset 即只评估 EmoSet
bash scripts/run_emotion_baseline.sh --datasets emotion6 --device cuda:0

# 仅评估 EMO8：train、val、test 全部作为测试集
bash scripts/run_emotion_baseline.sh --datasets emo8 --device cuda:0

# 中断后使用相同参数续跑，跳过已保存的图片
CUDA_VISIBLE_DEVICES=0 bash scripts/run_emotion_baseline.sh \
  --device cuda:0 --batch-size 1 --resume
```

不使用启动脚本时，激活 `vision-opd` 后在项目根目录运行
`python -m emotion_eval.infer ...`。默认 `--device auto` 选择一个可用 GPU，
没有 GPU 则使用 CPU；全量 CPU 推理会很慢。CPU 小样本验证可用：

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 bash scripts/run_emotion_baseline.sh \
  --device cpu --limit 2 --batch-size 2 --max-pixels 65536 \
  --output-dir outputs/emotion_cpu_smoke
```

推理时每个数据集显示一个 `tqdm` 进度条，包含已完成图片数、总图片数、处理速度、
预计剩余时间和累计准确率。每完成一批图片后刷新；使用 `--resume` 时从已保存的数量继续显示。

启动脚本默认输出目录是 `outputs/qwen35_emotion_draft_sampled/`（可用 `OUTPUT_DIR` 覆盖）；
直接运行 Python 入口仍默认 `outputs/qwen35_emotion/`。每个数据集分别保存：

- `predictions.jsonl`：逐图路径、真值、预测类别、单独的 `draft` 解释、完整 `raw_output` 和是否正确，每条立即写出。
- `metrics.json`：Accuracy、Macro-F1、每类 precision/recall/F1/support、混淆矩阵。
- `config.json`：模型路径、提示词、推理参数及样本清单摘要，用于核对断点续跑。

所选数据集完成后额外写出 `summary.json`。指标范围为 0–1；评分只读取解释之后的唯一
`\boxed{合法类别}`，解释中提及的情绪不参与评分。缺少非空 `<draft>...</draft>`、答案框不完整、
多个最终答案或格式之外有额外文字的输出记为 `prediction: null` 并计错，不从分母剔除。
Macro-F1 始终覆盖数据集全部类别，
无样本类别记为 0，所以 `--limit` 仅适合验证流程，不能当作完整测试指标。
混淆矩阵行为真值、列为预测，最后一列是无效输出。

直接运行 Python 入口时，`--batch-size` 默认为 1；启动脚本使用其 `batch_size` 变量（当前为 `64`）。
`--max-pixels` 默认为 1,048,576，
`--min-pixels` 默认为 65,536，均指缩放后的图片像素面积。
`--max-new-tokens` 默认为 512，覆盖解释与最终答案。完整参数见 `bash scripts/run_emotion_baseline.sh --help`。
如另有 Emotion6 测试划分，可传 `--emotion6-test-list /path/to/test.txt`，
每行是相对 `images/` 的路径，例如 `anger/1.jpg`。

默认从头运行，覆盖所选数据集的 `config.json`、`predictions.jsonl` 和 `metrics.json`，
并更新 `summary.json`。如需保留旧结果，请使用新的 `--output-dir`。`--dry-run` 不修改输出。
只有显式传入 `--resume` 才会续跑；续跑须保持数据清单、提示词和推理参数一致。
加载/推理错误会停止程序，已写出的预测可使用 `--resume` 续跑；
中断导致的最后一条不完整 JSONL 会在续跑时移除并重新推理。

数据加载、答案解析、指标和续跑逻辑可通过标准库测试验证：

```bash
python -m unittest discover -s tests -v
```

## DeepSeek-V4.1-Flash：三个数据集全量评估

入口为 `scripts/run_deepseek_emotion.sh`，Python 模块为 `emotion_eval.deepseek`。
默认评估三个数据集，共 **28,626** 张，与上方本地 baseline 的评估范围一致：

| 数据集 | 默认范围 | 真值来源 |
| --- | --- | --- |
| EmoSet | 官方 `test.json`，17,716 张，split 为 `official_test` | 每图 annotation 的 `emotion`，并核对测试清单类别 |
| Emotion6 | `Emotion6/Emotion6/images/` 全部 1,980 张 | 六个类别目录名：`anger, disgust, fear, joy, sadness, surprise` |
| EMO8 | train 7,141 + val 889 + test 900，共 8,930 张 | 类别目录名，`sad` 映射为 `Sadness` |

Emotion6 为与现有 baseline 对比，继续沿用目录标签，不使用 `ground_truth.txt` 中的人工情绪分布；
本地没有独立测试划分，结果标记为全量评估。如需指定测试划分，可传
`--emotion6-test-list /path/to/test.txt`，每行是相对 `images/` 的路径，例如 `anger/1.jpg`。
EMO8 的 split 为 `all_train_val_test_as_test`，样本 ID 保留 `train/`、`val/`、`test/` 前缀。
这些图片全部只用于推理。

旧入口 `scripts/run_deepseek_emoset.sh` 保留为兼容入口，转调新脚本；
**旧入口无参运行也会评估三个数据集全量，不再默认使用 EmoSet 2k 子集。**
只运行 EmoSet 官方测试集时，显式传入 `--datasets emoset`；旧 2k 实验的运行方式见本节末尾。

模型参数默认使用官方 API 名称 `deepseek-flash`，对应 V4.1-Flash 系列；
这是服务端维护的别名，实际返回的模型名称会随结果保存。
模型名称参考 [DeepSeek 官方发布说明](https://api-docs.deepseek.com/news/news260910/)，
图像请求格式参考 [Vision 文档](https://api-docs.deepseek.com/guides/vision/)。
脚本设置 `temperature=0`，使用 `emotion_eval/prompts.py` 中的 `DEEPSEEK_EMOTION_PROMPT`，
按当前数据集填入候选类别。先用 2–4 句话解释图片中的视觉依据，将解释放在 `<draft>...</draft>` 内，
然后以 `\boxed{类别}` 给出唯一答案，例如：

```text
<draft>
The dark, threatening scene and tense posture convey a sense of danger.
</draft>
\boxed{Fear}
```

解释和答案一起生成在 API 的 `content` 中并保存；API 的独立 thinking 模式保持关闭，
相关参数见 [Thinking Mode 文档](https://api-docs.deepseek.com/guides/thinking_mode/)。
评分仅使用 `</draft>` 后的唯一 `\boxed{}` 类别，解释中提到的其他情绪不参与评分。

依赖仅为 **Python 3.10+ 和 Pillow**，无需本地模型或 GPU。
启动脚本默认使用已有的 `vision-opd` Python，可通过 `PYTHON_BIN=/path/to/python` 覆盖。
API key 通过环境变量 `DEEPSEEK_API_KEY`，或启动脚本读取的项目根目录 `.deepseek.env` 提供；
该本地文件已加入 Git 忽略规则。首次使用：

```bash
cd /data/xiyan.zhao/work/Draftout
cp .deepseek.env.example .deepseek.env
# 编辑 .deepseek.env，填入自己的 DEEPSEEK_API_KEY。

# 不需要 API key：校验三个数据集的标签与全部图片解码，不请求 API、不写输出文件。
bash scripts/run_deepseek_emotion.sh --dry-run

# 填好 key 后，每个数据集前 2 张检查真实 API，共 6 张；结果放在独立目录。
bash scripts/run_deepseek_emotion.sh \
  --limit 2 --output-dir outputs/deepseek_emotion_smoke

# 三个数据集全量，共 28,626 张。
bash scripts/run_deepseek_emotion.sh

# 只评估 EmoSet 官方测试集，17,716 张。
bash scripts/run_deepseek_emotion.sh --datasets emoset

# 也可指定任意组合。
bash scripts/run_deepseek_emotion.sh --datasets emotion6 emo8

# 中断或 API 错误后，在同一输出目录继续。
bash scripts/run_deepseek_emotion.sh --resume
```

在 `scripts/run_deepseek_emotion.sh` 顶部可直接修改这些变量；同名命令行参数可覆盖脚本设置：

```bash
datasets=(emoset emotion6 emo8)
workers=4
model_name="deepseek-flash"
max_tokens=512
max_image_side=1024
output_dir="outputs/deepseek_v41_flash_emotion"
```

例如 `datasets=(emotion6)` 只运行 Emotion6，`--workers 8` 调整并发数，
`--model` 对应脚本变量 `model_name`。仅有 API key 配置不会自动发起请求；
执行非 `--dry-run` 命令才会调用 API。
若使用其他 Python，可先执行 `/path/to/python -m pip install Pillow`，再运行
`PYTHON_BIN=/path/to/python bash scripts/run_deepseek_emotion.sh`。
也可在项目根目录直接执行 `python -m emotion_eval.deepseek`，默认同样评估三个数据集全量；
此时自行设置环境变量 `DEEPSEEK_API_KEY`，不会通过启动脚本加载 `.deepseek.env`。

常用参数如下，完整选项见 `bash scripts/run_deepseek_emotion.sh --help`：

| 参数 | 默认值与用途 |
| --- | --- |
| `--datasets` | 默认全部；可传 `all`，或 `emoset emotion6 emo8` 的任意组合 |
| `--data-root` | `/data/xiyan.zhao/work/dataset`，包含 `EMOSET/`、`Emotion6/`、`EMO8/` 的父目录 |
| `--emotion6-test-list` | 默认不用独立清单；可指定相对 Emotion6 `images/` 的逐行路径清单 |
| `--limit` | 默认不截断；指定时每个所选数据集仅运行前 N 张，用于检查流程 |
| `--workers` | `4`，并发请求数 |
| `--model` | `deepseek-flash` |
| `--base-url` | `https://api.deepseek.com` |
| `--max-tokens` | `512`，单张图片解释与最终答案的总生成 token 上限 |
| `--max-image-side` | `1024`，发送图片的最长边上限 |
| `--timeout` | `120`，单次请求超时秒数 |
| `--max-retries` | `3`，可重试错误的最大重试次数 |
| `--output-dir` | `outputs/deepseek_v41_flash_emotion`，各数据集输出目录的父目录 |
| `--resume` | 校验数据和配置后，跳过已有成功 API 响应，继续失败和未完成样本 |
| `--dry-run` | 核对标签并解码全部选中图片，不请求 API、不写输出文件 |

发送前按 EXIF 方向转正图片，只缩小、不放大，转换为 RGB JPEG，质量设为 95，
移除图片元数据。通过 base64 发送图像内容，图片路径、文件名和真值标签不进入提示词。

默认输出根目录为 `outputs/deepseek_v41_flash_emotion/`。
每个数据集分别写入 `emoset/`、`emotion6/`、`emo8/` 子目录，包含：

- `config.json`：模型、提示词、请求参数、图像处理参数和数据指纹。
- `samples.json`：本次实际选择的样本清单。
- `predictions.jsonl`：逐图完整 `raw_output`、单独的 `draft` 解释、预测类别、真值与 token 使用量。
- `errors.jsonl`：失败请求记录，便于排查和续跑。
- `metrics.json`：完成状态、样本进度、Accuracy、Macro-F1、逐类指标、混淆矩阵和 token 使用量。

输出根目录的 `summary.json` 按数据集名称映射本次 `--datasets` 所选数据集的 metrics。
默认汇总三个数据集；单独运行某个数据集时，汇总仅包含该数据集，其他历史目录的结果仍保留。
默认拒绝覆盖已有运行文件；重复实验使用新的 `--output-dir`，恢复已有实验使用 `--resume`。
续跑会校验数据及配置，并跳过已保存的成功 API 响应；旧版仅输出标签的实验不能与新提示词续跑混用。
成功返回但缺少非空 `<draft>...</draft>`、末尾唯一 `\boxed{合法类别}` 或含额外文字的输出
计错且不自动重试，完整原始回答仍会保存。请求错误达到重试上限后，程序等待当前并发批次结束、
保存已完成结果并退出；续跑会重新处理失败和未完成样本。
网络失败保持待处理状态，不充当模型分类错误。每个 `metrics.json` 的 `complete` 为 `true`
时才是该数据集本次清单的完整评估，否则指标仅反映已完成部分；`--limit` 的小样本结果不代表全量性能。

保留旧 EmoSet 2k 实验时，显式传 `--test-list`，且不传 `--datasets`，进入旧版单 EmoSet 模式。
此时 `--data-root` 直接指向含 `test.json` 的 `EMOSET/` 目录，输出文件平铺在指定目录下，
不会增加 `emoset/` 子目录。启动脚本同样支持此模式，并按上述方式加载 API key：

```bash
bash scripts/run_deepseek_emoset.sh \
  --test-list splits/emoset_test_2000.json \
  --data-root ../dataset/EMOSET \
  --output-dir outputs/deepseek_v41_flash_emoset_2k \
  --resume
```

去掉 `--resume` 并使用新的输出目录可从头运行；加 `--dry-run` 可只校验图片。
`splits/emoset_test_2000.json` 从此前 `Qwen3-VL/splits/emoset_test_2000.json` 原样复制，
从官方 17,716 张测试图片中按原始类别比例分层抽样，seed 为 `20260612`，
包含 2,000 张互不重复的图片，不包含训练样本。运行时检查清单属于官方测试集，
并核对图片、annotation 和类别。该旧测试子集与下方 GRPO 训练用的 8,000 张样本相互独立。

## EmoSet 8k 纯 GRPO 训练

入口是 `scripts/run_emoset_grpo.sh`，使用 `draftout`、本仓库 `verl` 和原版
`/data/xiyan.zhao/work/model/Qwen3.5-2B`。当前实验为
`emoset_grpo_2b_8k_bs32`，每步 **32 张图片**，总共 **2 epochs / 500 steps**；默认恢复该实验最新 checkpoint。
实验名末尾的图片 batch 随 `data.train_batch_size` 自动变化，调整 batch 后使用对应的独立目录。
脚本自动激活 `draftout` 并加载当前 R535 驱动所需的 CUDA 兼容库；使用环境内已安装的 FlashAttention 2。
默认只使用物理 **GPU 2**（A100 80GB），进程内部显示为 `cuda:0`。
普通 GRPO 与下方 Draft GRPO 使用相同的 8,000 张训练样本，但提示词与数据目录分别保存，各自训练 2 epochs。
实验使用新的独立目录；没有 checkpoint 时从原版模型开始。

普通 GRPO 使用 `emotion_eval/prompts.py` 的 `GRPO_PROMPT`：

```text
What is the primary emotion conveyed by the image?
Choose exactly one label from: {labels}.
Think step by step about the visible evidence to infer the emotion. Finally, output the chosen label in \boxed{}.
```

训练消息额外包含一个 `<image>` 占位符。`emotion_grpo/reward.py` 中的
`compute_grpo_score` 按唯一合法 `\boxed{类别}` 判定，类别正确得 **1**，错误、缺少、
多个 boxed 或无法解析得 **0**。类别忽略大小写，解释中提到的情绪不参与答案判定。
该奖励不要求 `<draft>`、固定分析长度或 boxed 后没有文字。
独立 thinking 模式关闭，完整输出上限为 **1,024 tokens**；
`max_prompt_length=1024`，`rollout.max_model_len=2048`。

仍使用组内均值、标准差归一化的 GRPO advantage 和 clipped policy loss，
不启用 OPD、teacher、自蒸馏、critic、reward model、KL 或 entropy bonus。
训练 rollout 保留 `temperature=1, top_p=1`，每张图采样 4 个回答；验证使用单回答贪心解码。
学习率为 `1e-6`，训练和 rollout 使用 BF16/FSDP2，参数与优化器状态启用 CPU offload。

数据默认保存在 `outputs/emoset_grpo/data_grpo_8k_seed42/`：

- 官方 train 中固定抽取 **8,000** 张，每类 1,000 张；官方 val 中固定抽取 **256** 张，每类 32 张，seed=42。
- 使用固定种子按类别无放回抽样，当前目录保存提示词与独立数据产物；训练数据不使用官方 test 或旧的 2,000 张测试子集。
- 检查 train/val/test 清单互斥、图片和 annotation 存在、标签一致、训练与验证图片内容无重合。
- 保存 parquet、两份样本 manifest、来源哈希及提示词哈希。重复准备相同数据会校验并复用；
  不同内容需使用新目录，或显式调用数据准备模块的 `--overwrite`。
- 图像经多模态字段传入，文件名和真值不进入文本；图像像素面积保持 65,536–262,144。

```bash
cd /data/xiyan.zhao/work/Draftout

# 只准备数据，不加载模型或启动训练
bash scripts/run_emoset_grpo.sh --prepare-only

# 按单卡 GPU 2 的批次配置进行 CPU 预检
# --check 在计算批次后隐藏所有 GPU，仅检查数据、处理器、配置和奖励
bash scripts/run_emoset_grpo.sh --check

# GPU 2 单卡训练：每步 32 张图 / 128 条回答，2 epochs = 500 steps
bash scripts/run_emoset_grpo.sh

# 或使用两张卡：单卡 micro batch 32，梯度累积 2 次，每步仍为 32 张图
CUDA_VISIBLE_DEVICES=2,3 GRADIENT_ACCUMULATION_STEPS=2 bash scripts/run_emoset_grpo.sh
```

脚本默认卡号是 `2`；执行时显式设置 `CUDA_VISIBLE_DEVICES` 即可选择训练卡。
单卡和双卡命令是可选方案，不要同时写入同一个实验目录。
如需后台运行，可执行以下命令并用 `tail -f` 查看日志：

```bash
mkdir -p outputs/emoset_grpo/logs
nohup env CUDA_VISIBLE_DEVICES=2 \
  bash scripts/run_emoset_grpo.sh \
  > outputs/emoset_grpo/logs/grpo_2b.log 2>&1 &
tail -f outputs/emoset_grpo/logs/grpo_2b.log
```

默认 checkpoint 目录是
`outputs/emoset_grpo/checkpoints/emoset_grpo_2b_8k_bs32/`。
不同图片 batch 的 checkpoint 记录了不同的数据游标、步数和优化器调度；
脚本按实际图片 batch 区分实验目录，避免自动混用进度。
每 25 steps 验证并保存，最多保留两份 actor checkpoint；同时保存训练配置、
验证输出以及 `prompt_contract.json`。恢复时校验 prompt 和奖励规则，拒绝旧 prompt
或缺少契约的 checkpoint。中断后以相同模型、数据、GPU 数和 batch 设置重新执行同一命令即可。
`trainer.total_epochs` 是累计轮数，不是追加轮数。

```bash
# 修改训练总轮数或学习率
bash scripts/run_emoset_grpo.sh \
  trainer.total_epochs=2 actor_rollout_ref.actor.optim.lr=5e-7

# 另一份全新实验
bash scripts/run_emoset_grpo.sh \
  trainer.resume_mode=disable trainer.experiment_name=emoset_grpo_2b_8k_bs32_run2

# 可选的真实 GPU 单步训练；--check 不等价于这项 GPU 检查
# 输出到独立的 emoset_grpo_2b_8k_bs32_smoke 目录
bash scripts/run_emoset_grpo.sh --smoke
```

每个训练 step 默认处理 **32 张图片**，每图生成 **4 个回答**，共 **128 条回答**。
单卡 micro batch 为 **32 条回答**、梯度累积为 **4**，随后更新一次模型参数。
`data.train_batch_size=32` 和 `ppo_mini_batch_size=32` 按图片计数；
`BATCH_SIZE=32` 与 actor/log-prob micro batch 按回答计数。
8,000 张训练图每个 epoch 为 **250 steps**，2 epochs 共 **500 steps**。
计算公式为 `每步图片数 = BATCH_SIZE × GRADIENT_ACCUMULATION_STEPS × GPU 数 / ROLLOUT_N`。
每步图片数必须为整数并整除 8,000；脚本会在加载数据前检查。
actor/log-prob micro batch、有效 batch 和 GPU 数统一由脚本推导，不能单独用 Hydra 覆盖。
其他 Hydra 参数可按上述形式追加。

修改 batch 时，保存脚本顶部 `batch_size="${BATCH_SIZE:-32}"` 的默认数字，或在启动命令前设置
`BATCH_SIZE=32 GRADIENT_ACCUMULATION_STEPS=4`。环境变量优先于脚本默认值，脚本生成的批次参数覆盖 YAML。
`--help` 显示当前参数值，启动时的 `Batch 设置` 行显示实际每步图片数和回答数；已经运行的进程不会重新读取这些修改。

Qwen3.5 使用保留 padding 的独立批次维度，关闭动态 batch，SP=1。
`BATCH_SIZE=1` 时才自动启用单样本去 padding；所有批次仍须满足整除约束。
也可通过环境变量覆盖 `PYTHON_BIN`、`MODEL_PATH`、`EMOSET_ROOT`、`DATA_DIR`。

此前的非 DeepSeek 输出已于 2026-11-12 清理，包括 GRPO checkpoint、合并模型、
验证和测试输出、基线结果及日志；DeepSeek 结果和外部原版模型保留。
本节的 8k 配置使用新的数据和实验目录。

## 普通 GRPO 使用原版 EMO-R3 参数（GPU 4）

新增入口 `scripts/run_emoset_grpo_emor3_aligned.sh`，配置为
`verl/trainer/config/emoset_grpo_emor3_aligned.yaml`。对齐目标是
`../emo-r3/examples/qwen3_5_2b_emoset.yaml` 的原版 EMO-R3 参数。
模型从原版 Qwen3.5-2B 开始，保留普通 GRPO 的 `GRPO_PROMPT` 和 boxed 正确性 0/1 奖励。
使用同一份 8,000 张训练图、256 张验证图，不生成反思回答。

```bash
cd /data/xiyan.zhao/work/Draftout

# CPU 预检配置、数据、图像处理器和奖励；不加载权重
bash scripts/run_emoset_grpo_emor3_aligned.sh --check

# 新实验，默认使用物理 GPU 4
CUDA_VISIBLE_DEVICES=4 bash scripts/run_emoset_grpo_emor3_aligned.sh
```

| 设置 | 新实验默认值 |
| --- | --- |
| Batch | 每步 8 图 × 4 回答；微批 16 回答，累积 2 次 |
| 训练长度 | 2 epochs / 2,000 steps；每 25 步验证、保存 |
| 优化器 | fused AdamW，lr `2e-6`，weight decay `0.01`，betas `0.9/0.999`，无 warmup、constant LR |
| KL | actor loss 加 `0.01 × low_var_kl`，reference 为原版模型；任务 reward 仍为 0/1 |
| PPO | clip 下界 `0.2`、上界 `0.3`，dual clip `3`，token-mean loss，1 PPO epoch |
| 精度 | FSDP1；actor/reference 参数、reduce、buffer 均 BF16；actor 参数和优化器 offload |
| 训练采样 | n=4，temperature=1，top-p=1，top-k=-1，seed=42 |
| CUDA Graph | 开启 `FULL_DECODE_ONLY`，capture sizes `[1,2,4,8,16,32]` |
| vLLM | memory utilization `0.35`，max model length `3072`，batched tokens `4096`，max seqs `32` |
| 验证 | batch=64，n=1，temperature=`0.6`，top-p=`0.95`，采样生成 |

验证采样也按原版 EMO-R3 对齐，因此训练中的验证曲线与原普通 GRPO、
“EMO-R3 对齐普通 GRPO”实验的 greedy 验证不属于同一生成协议。
最终模型比较应统一使用 greedy 测试集评测。

`actor.use_rollout_log_probs=true` 在本配置中表示更新时使用独立 actor 前向计算的
`old_log_probs`：vLLM log-prob 和 bypass 均关闭，避免单 minibatch 时改用当前 log-prob 的 detach 值。
两仓仍存在执行实现差异：本仓库使用 async rollout，原版 EMO-R3 使用 sync rollout；
reference 在本仓库通过 FSDP CPUOffload 卸载，原版 EMO-R3 手动卸载。

checkpoint、逐条验证结果、日志和缓存保存在独立的
`outputs/emoset_grpo_emor3_aligned/` 下。默认实验名为
`emoset_grpo_2b_8k_bs8_emor3_aligned`，Ray 临时目录为
`/tmp/grpo_emor3_${UID}`（按当前用户 UID 展开），独立启动本地 Ray 集群。
Ray 会继续追加 session 和 socket 文件名，临时目录须保持简短，避免超过 Linux 的 107 字节 socket 路径限制。
默认 `resume_mode=disable`；如已有 checkpoint，会拒绝覆盖。
恢复同一实验时追加 `trainer.resume_mode=auto`；新实验的 prompt 契约还记录参数配方，
防止续跑原普通 GRPO checkpoint 或混入另一套训练参数。

## Draft 使用原版 EMO-R3 参数（GPU 2）

入口 `scripts/run_emoset_draft_grpo_emor3_aligned.sh` 使用独立配置
`verl/trainer/config/emoset_draft_grpo_emor3_aligned.yaml`。
它继承上方普通 GRPO → EMO-R3 实验的优化器、KL、PPO、精度、采样及验证设置：
lr `2e-6`、WD `0.01`、actor KL `0.01`、clip `0.2/0.3`、dual clip `3`、
token-mean、fused AdamW、FSDP1、BF16、FULL_DECODE_ONLY CUDA Graph。
前缀缓存按原版 EMO-R3 关闭。验证使用 temperature `0.6`、top-p `0.95`、n=1、batch=64。

Draft 方法保持 2 draft × 2 continuation、20 步格式预热及分段 advantage，
EMA β=`0.9`、shrink_min=`0.1`、eps=`1e-6`。KL 正则同时用于预热和正式 Draft 阶段，
任务奖励仍是预热阶段严格格式正确性、正式阶段 boxed 正确性 0/1。
默认每步 8 图 / 32 回答，微批 16、累积 2，训练 2 epochs / 2,000 步，含预热。

```bash
cd /data/xiyan.zhao/work/Draftout
bash scripts/run_emoset_draft_grpo_emor3_aligned.sh --check
CUDA_VISIBLE_DEVICES=2 bash scripts/run_emoset_draft_grpo_emor3_aligned.sh
```

输出根目录为 `outputs/emoset_draft_grpo_emor3_aligned/`，默认实验名
`emoset_draft_grpo_2b_8k_bs8_emor3_aligned`。从原版模型开始，默认拒绝覆盖已有 checkpoint；
续跑同一实验时追加 `trainer.resume_mode=auto`，同时校验参数契约及 Draft EMA 状态。
Ray 临时文件使用 data 分区的短路径 `/data/xiyan.zhao/work/.ray_de`，独立启动本地集群。

## 2×2 Draft GRPO：全局收缩与分段 advantage

入口是 `scripts/run_emoset_draft_grpo.sh`，复用原训练脚本、数据、vLLM rollout、
奖励接口和 PPO clipped loss。配置位于 `verl/trainer/config/emoset_draft_grpo.yaml`，
优化版独立实验目录为 `outputs/emoset_grpo/checkpoints/emoset_draft_grpo_2b_8k_warmup20_fallback_graph_apc/`。
此前已经完成的 `emoset_draft_grpo_2b_8k_warmup20_fallback/` 及其测试结果保留，默认不会从其第 2000 步自动恢复。
与普通 GRPO 使用相同的 8,000 张训练图和 256 张验证图，总共训练 2 epochs。
原来的 `run_emoset_grpo.sh` 仍可用于普通 GRPO。

优化版 rollout 开启 `enforce_eager=false`、`compilation_config.mode=0` 和
`FULL_DECODE_ONLY` CUDA Graph，capture sizes 为 `[1,2,4,8,16,32]`，与 EMO-R3
的 decode graph 设置对齐。优势公式、奖励、学习率、数据、像素、微批 16 和梯度累积 2 不变。
每个 draft 生成完毕后立即并发提交自己的两条续写，无须等待另一条 draft；最后仍按
`draft_id/branch_id` 返回完整 2×2 分组。所有已提交的生成在异常或取消时都会等待结束，
不会让残留请求与下一次参数更新交叠。

同一张图的 draft 和续写共享服务器亲和性，每次实际引擎请求仍使用独立 ID。
前缀缓存使用当前 Qwen3.5 支持的 `mamba_cache_mode=align`，每次模型权重更新前及
rollout 休眠前同步清理 KV 与视觉编码缓存；同轮各分支间保留缓存。
**align 只能复用完整缓存块，不能复用任意长度的 draft 边界。** 本环境的 Qwen3.5
会将缓存块自动上调到 544 tokens，显式设更小的 `block_size` 也不会缩小它。
引擎还保留最后一个输入 token 用于计算 logits，所以输入恰好 544 tokens 时也没有可复用的完整块。
抽查旧训练的正常共享前缀均短于该长度，因此开启 APC 不代表这些续写已经命中 KV 缓存，
也不能据此承诺提速。没有为凑满缓存块添加 token、改动精度或改变分组。

rollout JSONL 新增 `draft_cached_tokens`、`continuation_cached_tokens` 和
`continuation_prompt_tokens`，前两项直接来自引擎统计：`0` 是零命中，`null` 是该后端未提供统计；
没有续写请求的 fallback 分支分别记录 `null` 和 0。`draft_cached_tokens` 会随两条续写重复，
统计时应按 `(image_id,draft_id)` 去重。实际速度与命中率需在 GPU smoke 后检查，CPU 预检不代表已经测得加速。

使用当前 `EMOTION_ANALYSIS_DRAFT_PROMPT`，在 `<draft>...</draft>` 内只列 1–3 个分析角度，
然后用一段正文联合分析，最后给出 boxed 答案。数据独立保存在
`outputs/emoset_grpo/data_draft_8k_seed42/`，与普通 GRPO 的样本 ID 一致。
**从头训练先完成 20 次普通 GRPO 更新**；预热也使用 Draft 提示词，
仍要求非空 draft、独立分析、唯一末尾 boxed 且分类正确才得 1 分。
这 20 步计入累计 `global_step`，第 21 步切到 Draft GRPO。
**断点恢复默认不重新预热**（`draft_grpo.warmup_on_resume=false`）：例如恢复第 100 步，
第 101 步直接进行 Draft 更新，沿用 checkpoint 中的模型、优化器和 EMA 状态。
验证不计入 warmup，始终使用原单回答贪心流程，并记录分类准确率及格式通过率。

Draft GRPO 阶段在同一策略快照下，每图采样两个 draft，在 `</draft>` 处停止，各自沿完全相同的
assistant token 前缀独立续写两次。中间不增加 user 消息，也不更新参数。4 条完整轨迹
通过原图像处理和 padding 流程，再计算旧策略 log-prob 和原 PPO loss。总输出预算仍为
1,024 tokens，由 draft 和后缀共享，包含 EOS。缺少起止标签、提前 EOS、空 draft、
标签与分析混入同一 token 等格式异常会进入兜底，`draft_token_count=0`，整条输出
（含原先生成的标签、解释、答案和 EOS）都使用 `suffix_adv`，不分配 draft token loss。
原始输出不会补写标签、重新编码或反复采样到格式正确：

- 异常前缀未结束时，保留全部 token，沿同一个 assistant 前缀独立续写两次；剩余预算按
  实际前缀 token 数扣除。前缀虽然共享，也属于解释/后缀，两份均使用各自的 `suffix_adv`。
- 已 EOS 或已用完总预算时，原回答保留为 branch 0，从原始图像和问题独立生成一条
  完整回答作为 branch 1。两条都按无 draft 处理，不复制终止回答充当两次采样。
- 初次返回零 token 时，从原 prompt 分别生成两条完整回答。完整回答阶段不再检查 draft
  格式；无法解析 boxed 答案仍得 0 分。后缀达到长度上限时也沿用原奖励处理。

所有图片仍保留 2×2 个 ID 和 4 条轨迹，收齐后才更新模型。EOS 兜底保留的原回答已条件于
格式失败，新增回答则来自原 prompt，因此这类组是容错近似，不再严格满足同一有效 draft
下两次续写的统计解释；仍按原公式计入 MS_B/MS_W 和 EMA，不额外归一化或调整权重。
`draft/fallback_draft_count` 和 `draft/fallback_draft_fraction` 按全局 batch 的 draft 组
计数（分母为 `2B`）；rollout JSONL 保存 `draft_fallback`、`draft_fallback_reason`，并输出
包含 image/draft ID 的警告。有效 draft 的 rollout 和 advantage 行为不变。

格式兜底不会吞掉后端故障：CUDA/Ray 错误、请求被中止、超出请求预算、log-prob 长度不匹配
或完整回答始终没有 token 等情况仍明确报错。
任一生成任务失败时，等待其余已提交的生成任务结束后再卸载 rollout 显存，
并记录原始异常；清理期间的错误不会覆盖最早的生成异常。

Draft GRPO 阶段奖励只取唯一可解析的 `\boxed{Label}` 是否正确，格式不额外加减分。
`image_id/draft_id/branch_id/draft_token_count` 随轨迹传递，batch 重排后仍按 ID 恢复
`R[B,2,2]`。先在每张图内部中心化，再对整个 rollout batch 汇总平方和：

```python
draft_mean = R.mean(dim=2)
image_mean = draft_mean.mean(dim=1)
MS_B = 2 * (draft_mean - image_mean[:, None]).square().sum() / B
MS_W = (R - draft_mean[:, :, None]).square().sum() / (2 * B)
ema_ms_b = beta * ema_ms_b + (1 - beta) * MS_B
ema_ms_w = beta * ema_ms_w + (1 - beta) * MS_W
s = (1 - ema_ms_w / ema_ms_b.clamp_min(eps)).clamp(shrink_min, 1)
value = image_mean[:, None] + s * (draft_mean - image_mean[:, None])
draft_adv = value - image_mean[:, None]
suffix_adv = R - value[:, :, None]
```

统计、EMA 和分段 advantage 使用 BF16、无梯度，EMA 初值为 0。
`num_drafts=2`、`num_continuations_per_draft=2`、`ema_beta=0.9`、`shrink_min=0.1`、
`eps=1e-6`；本版固定 2×2，从头训练时有 20 步 warmup。
Ray driver 收齐所有 rollout worker 的轨迹后统一统计；若直接在分片调用估计器，
`global_batch=False` 会 all-reduce 平方和与图像数，各 rank 需要持有每张图片完整的 2×2 分支。

draft 的全部生成 token（含起止标签）使用 `draft_adv`，其后包括 EOS 使用 `suffix_adv`；
prompt 不进入 response loss，padding 的 advantage 和 mask 为 0。同一 draft 的两个副本
均保留，沿用原 `seq-mean-token-mean` 聚合；Draft GRPO 阶段不做 GRPO group normalization、
advantage whitening、前缀去重或阶段加权。KL 等配置继承原 recipe，当前默认关闭。

每个 checkpoint 保存 `draft_advantage_state.json`，恢复时加载 EMA，默认跳过 warmup。
如需恢复旧的每次启动预热行为，可显式设置 `draft_grpo.warmup_on_resume=true`。
是否重新预热属于当前启动策略，可兼容旧 checkpoint；prompt、奖励、EMA 参数及其他方法契约仍需匹配。
方法契约会拒绝直接混入旧普通 GRPO checkpoint，避免相同 prompt 下混用奖励和估计器状态。
格式兜底契约标识为 `invalid_draft_policy=all_suffix_preserve_sample_v1`，与旧的格式失败即退出
实验分开记录。代码修改不会热更新已启动的 Ray worker，需重新启动入口后生效。

```bash
cd /data/xiyan.zhao/work/Draftout

# CPU 预检：真实数据/图像处理、配置和两阶段奖励检查
bash scripts/run_emoset_draft_grpo.sh --check

# 正式训练；已有同一 Draft GRPO 实验 checkpoint 时自动恢复
bash scripts/run_emoset_draft_grpo.sh

# 可选 GPU 检查：独立 smoke 实验，20 步普通 GRPO + 1 步 Draft GRPO 更新
bash scripts/run_emoset_draft_grpo.sh --smoke

# 最小 CPU 正确性检查
CUDA_VISIBLE_DEVICES='' /data/xiyan.zhao/anaconda3/envs/vision-opd/bin/python \
  -m unittest discover -s tests -p 'test_draft_*.py' -v
```

Draft GRPO 入口固定只用物理 GPU 2、单卡 batch 16、梯度累积 2；每步 8 张图 / 32 条完整回答。
8,000 张训练图每个 epoch 为 1,000 步，2 epochs 共 2,000 步。
从头训练的 20 步普通 GRPO 预热包含在这 2,000 步中，随后执行 1,980 步 Draft GRPO。
可通过 `BATCH_SIZE` 和 `GRADIENT_ACCUMULATION_STEPS` 覆盖。
日志包含 `draft/reward_mean`、`draft/MS_B`、`draft/MS_W`、`draft/s`、
`draft/mean_abs_draft_adv`、`draft/mean_abs_suffix_adv`，以及 `draft/warmup`、
`draft/session_step`。完整输出与分支 ID 写入实验目录的 `rollout/<step>.jsonl`；
验证输出在 `validation/<step>.jsonl`。同一步恢复重评会沿用现有逻辑覆盖对应验证文件。
正式训练与 smoke 启动会同时保存完整 stdout/stderr 到
`outputs/emoset_grpo/logs/train_draft_日期时间_PID.log`，默认启用 `HYDRA_FULL_ERROR=1`。
可用 `DRAFT_TRAIN_LOG` 指定日志文件；CPU 预检和数据准备不创建训练日志。
