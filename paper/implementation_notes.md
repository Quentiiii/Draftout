# Draftout 实验记录核对

下表来自项目中保存的四组最终检查点评测，各单元格为 ACC / Macro-F1（%）。链接指向原始 CSV。四个数据集等权平均，先平均再舍入。未改动来稿。

| 模型 | G | EmoSet | Emotion6 | Emo8 | Abstract | 平均 |
|---|---:|---:|---:|---:|---:|---:|
| [Qwen3.5-2B](../outputs/emoset_draft_grpo_2b_module2/evaluation/step2000_greedy/results.csv) | 4 | 74.83 / 75.24 | 57.42 / 49.65 | 53.45 / 49.16 | 28.93 / 26.55 | 53.66 / 50.15 |
| [Qwen3.5-2B](../outputs/emoset_draftout_2b_g8_2x4_alpha0.05_64k/evaluation/step1000_greedy/results.csv) | 8 | 72.89 / 73.56 | 56.52 / 49.47 | 52.00 / 48.07 | 27.86 / 24.43 | 52.32 / 48.89 |
| [Qwen3.5-4B](../outputs/emoset_draft_grpo_4b_original_grpo_lr2e6_module2_alpha0.05/evaluation/step2000_greedy/results.csv) | 4 | 73.42 / 73.53 | 56.97 / 48.62 | 54.23 / 49.74 | 21.79 / 18.58 | 51.60 / 47.62 |
| [Qwen3.5-4B](../outputs/emoset_draftout_4b_g8_2x4_alpha0.05_64k/evaluation/step1000_greedy/results.csv) | 8 | 67.04 / 67.39 | 56.26 / 48.64 | 54.37 / 50.73 | 25.00 / 22.58 | 50.67 / 47.34 |

## 提交前建议核对的地方

1. 论文主表的四行 Draftout 均有部分指标与上述 CSV 不一致。尤其是 4B、G=8 的 72.66% 与训练结束时的 256 张验证集准确率相符。本地官方测试集为 67.04%。如主表引用另一轮实验，请以那轮记录核对模型、检查点和评测划分。
2. 已完成的[消融实验](../outputs/ablation_2b_g4/README.md)使用 2B。原表计划在 4B 上消融 DTR、SAC、SR。SAE + SD 开启分阶段优势并关闭方差收缩，和 DTR + SR 关闭整个 SAC 的设定不同。
3. [4B、G=8 记录](../outputs/emoset_draftout_4b_g8_2x4_alpha0.05_64k/logs/)中第 200、350、375 步的续训未加载 AdamW 状态。若采用本地结果，建议在复现说明中写明这一点。
4. [原始打分代码](../verl/trainer/ppo/ray_trainer.py#L2642)复用的是旧策略在原提示下对已采样序列重算的对数概率。可将 Method 中的对应句改为 “For the first contrast, we reuse the token log probabilities that the old policy recomputes under the original prompt for the PPO update.”
5. [GRPO 实现](../verl/trainer/ppo/core_algos.py#L320)使用样本标准差，并在分母加 1e-6。若 Preliminary 要严格对应实现，标准差的方差项分母写 G−1，并将优势公式的分母改为 σ + 1e-6。另请更正其中的下标笔误。

## 可放在附录的补充说明

We resize each image to contain between 65,536 and 262,144 pixels and disable the built-in thinking mode of both backbones. We use per-GPU microbatches of 16 responses for Qwen3.5-2B and eight for Qwen3.5-4B. We accumulate gradients over two microbatches for G = 4 and four for G = 8. For the Qwen3.5-4B run with G = 8, we resumed training after updates 200, 350, and 375, reinitializing the AdamW optimizer state at each restart.
