# CLIP + DINOv2 局部互补性审计

日期：2026-12-03  
状态：本轮审计最终结果  
主指标：TPR at 1% FPR

## 一句话结论

`CLIP + DINOv2` 在 WildFake 同一数据集内表现出稳定互补性，但 DINOv2
局部 patch 统计没有形成跨域通用增益。更准确的项目叙事是：**保留双编码器
系统，把 DINOv2 作为有条件的局部/辅助专家，而不是删除它；未知域则依靠
CLIP fallback、校准和拒判控制风险。**

本轮决策：

```text
RETAIN_DUAL_ENCODER_CONDITIONALLY
USE_CLIP_FALLBACK_FOR_UNKNOWN_DOMAIN
```

这不是“DINOv2 完全没用”。在 WildFake 同域测试中，冻结 CLIP 与冻结
DINOv2 mean-token 的联合 probe 将宏平均 TPR@1% FPR 从 `0.557` 提升到
`0.741`。但固定 50:50 融合在 OpenFake Reddit、Synthbuster+ 和
StyleGAN3 上明显低于 CLIP-only，说明同域互补不能自动迁移为通用能力。

![CLIP + DINOv2 audit](figures/clip_dino_local_audit.png)

## 1. 实验问题

本轮不是继续增加门控层，而是先回答三个更基础的问题：

1. DINOv2 的局部 patch 信息是否比 CLIP 单独使用更有效？
2. 当 CLIP 判断错误时，DINOv2 是否真的能修复这些错误？
3. 这种互补性能否从 WildFake 迁移到现代生成器、低分辨率图像、独立
   GAN 人脸集和真实网络图片？

## 2. 特征与实验契约

| 项目 | CLIP | DINOv2 |
|---|---|---|
| 冻结编码器 | CLIP ViT-B/32 | DINOv2-small |
| 本轮主特征 | layer-10 CLS，768 维 | patch-token mean，384 维 |
| 局部诊断特征 | — | 29 维 patch 统计 |
| 大模型训练 | 否 | 否 |
| 下游训练 | L2 logistic probe | L2 logistic probe |

训练与验证：

- WildFake + OpenFake 的非测试 OOF 共 `27,992` 行；
- WildFake 使用生成器组隔离的 5-fold OOF；
- OpenFake 因真实来源组不足，使用标签分层 OOF；
- 测试集不参与专家拟合、门控拟合、正则选择或阈值选择；
- 外部测试使用冻结后的 CLIP/DINO probe 和 score-only gate。

评估集：

| 测试 | 角色 | 行数 |
|---|---|---:|
| WildFake test | 旧域与非回归检查 | 4,508 |
| OpenFake core test | 现代生成器留出测试 | 1,250 |
| OpenFake Reddit | 真实网络图片压力测试 | 1,250 |
| CIFAKE clean test | 32×32 低分辨率，移除 378 个重复后 | 19,622 |
| Synthbuster+ | 13 个现代生成器 | 2,800 |
| StyleGAN3 | 独立人脸 GAN 包 | 20,000 |

## 3. WildFake 五种子局部 patch 对照

该实验在同一 WildFake 数据集中运行五个
`stratified_group_condition_split` 划分。每个生成器和 condition 都出现在
训练、验证和测试中，因此这张表测量的是**同数据集内的泛化**，不是
全新生成器泛化。

| 方法 | Macro AUROC | Macro TPR@1% FPR |
|---|---:|---:|
| CLIP | 0.9666 ± 0.0030 | 0.5573 ± 0.0283 |
| DINO mean | 0.9574 ± 0.0026 | 0.4613 ± 0.0401 |
| DINO 29-d patch stats | 0.8553 ± 0.0028 | 0.1344 ± 0.0199 |
| Fixed 50:50 | 0.9768 ± 0.0024 | 0.6767 ± 0.0348 |
| CLIP + DINO mean concat | **0.9824 ± 0.0014** | **0.7411 ± 0.0242** |
| CLIP + patch stats concat | 0.9752 ± 0.0021 | 0.6580 ± 0.0140 |

相对 CLIP 的配对 family bootstrap：

| 方法 | Δ AUROC | 95% interval |
|---|---:|---:|
| CLIP + DINO mean concat | **+0.0158** | `[+0.0094, +0.0242]` |
| Fixed 50:50 | +0.0101 | `[+0.0061, +0.0147]` |
| CLIP + patch stats concat | +0.0086 | `[+0.0048, +0.0135]` |
| DINO mean only | −0.0092 | `[-0.0184, -0.0006]` |
| DINO patch stats only | −0.1114 | `[-0.1376, -0.0888]` |

结论：

- 在同域 WildFake 上，DINO mean 与 CLIP 确实有可利用的互补信息。
- 人工构造的 29 维局部 patch 统计单独使用时远弱于 CLIP。
- 将 29 维局部统计加入 CLIP 仍有小幅收益，但小于加入 DINO mean。
- 因而“DINOv2 的 patch 局部统计是通用局部伪造痕迹”这一说法不成立；
  更合理的是，DINO mean 提供了与 CLIP 不完全相同的整体表征。

在 matched-real 诊断中，CLIP + DINO mean 仍从 CLIP 的
`0.4216 ± 0.0549` 提升到 `0.5942 ± 0.0564` TPR@1% FPR，说明这部分同域
收益不完全由“所有真实图一起比较”造成；但内容匹配不能消除全部来源偏差。

## 4. 六个外部数据集的冻结对照

下表所有方法使用相同图片和相同冻结 experts。`Fixed` 为 50:50 late
fusion；`Gate` 为 score-only residual logistic gate。

### TPR at 1% FPR

| 测试 | CLIP | DINO mean | Fixed | Gate |
|---|---:|---:|---:|---:|
| WildFake | 0.2380 | 0.2936 | 0.3091 | **0.3159** |
| OpenFake core | 0.5419 | 0.1560 | 0.5107 | **0.5517** |
| OpenFake Reddit | 0.4284 | 0.0882 | 0.3049 | **0.4294** |
| CIFAKE 32px | 0.0924 | 0.0734 | 0.1010 | **0.1041** |
| Synthbuster+ | **0.2492** | 0.0385 | 0.0658 | 0.1073 |
| StyleGAN3 | **0.0228** | 0.0029 | 0.0042 | 0.0059 |

### AUROC

| 测试 | CLIP | DINO mean | Fixed | Gate |
|---|---:|---:|---:|---:|
| WildFake | 0.8546 | 0.9266 | **0.9279** | 0.9240 |
| OpenFake core | 0.9297 | 0.8222 | 0.9408 | **0.9508** |
| OpenFake Reddit | 0.8391 | 0.6656 | 0.8154 | **0.8512** |
| CIFAKE 32px | **0.7631** | 0.6205 | 0.6483 | 0.6836 |
| Synthbuster+ | **0.8125** | 0.6439 | 0.6736 | 0.7142 |
| StyleGAN3 | **0.5749** | 0.4200 | 0.4428 | 0.4775 |

解释：

- 固定融合只在 WildFake 和 CIFAKE 的 TPR@1% 上超过 CLIP，不满足
  “至少 4/6 个外部测试稳定提升”的通用增益门槛。
- Gate 在 4/6 测试的 TPR 上不低于 CLIP，但在 Synthbuster+ 和 StyleGAN3
  发生严重回退，因此仍不满足“无严重族级回退”的条件。
- 同域有效不能证明跨域有效。

## 5. 固定融合到底修复了什么错误

每个方法在各自 1% FPR 工作点比较：

| 测试 | CLIP 漏掉的 AI 被修复 | CLIP 原本正确的 AI 被破坏 | 净错误变化 |
|---|---:|---:|---:|
| WildFake | 404 | 197 | **−207 errors** |
| OpenFake core | 53 | 72 | +19 errors |
| OpenFake Reddit | 54 | 180 | +126 errors |
| CIFAKE 32px | 568 | 485 | **−83 errors** |
| Synthbuster+ | 30 | 507 | +477 errors |
| StyleGAN3 | 18 | 204 | +186 errors |

负的“净错误变化”表示错误减少。这个诊断说明：

- WildFake 上 DINO 确实补回了大量 CLIP 漏检；
- Synthbuster+ 上每修复 30 个 AI 漏检，会破坏 507 个原本正确的 AI 判断；
- StyleGAN3 上每修复 18 个，会破坏 204 个；
- 跨域融合的主要问题不是“权重不会分配”，而是第二专家提供的信息方向
  已经改变。

## 6. 与 pre 内容的关系

pre 中的双编码器设计不需要撤回。应调整为：

1. CLIP 与 DINOv2 都冻结；
2. 两者分别训练轻量评分器，并保留 fixed fusion、concat 和 learned gate 对照；
3. DINO mean 在 WildFake 同域实验中有稳定收益；
4. DINO 的局部 patch 统计没有形成通用局部伪造机制；
5. 对未知域，固定 50:50 和 learned gate 都可能削弱 CLIP，因此系统必须允许
   CLIP-dominant fallback 或 `abstain`。

推荐英文口径：

> We keep both encoders in the project because DINOv2 provides genuine
> same-domain evidence. However, the local patch statistics do not form a
> universal artefact detector. Across external domains, fusion is unstable,
> and fixed or learned weighting can even destroy correct CLIP decisions.
> Therefore the dual encoder remains a conditional expert, and unknown domains
> use a CLIP fallback or abstention.

## 7. Claim boundary

| 结论 | 标签 |
|---|---|
| WildFake 同域 CLIP + DINO mean 提升 TPR | `CONDITIONAL_GAIN` |
| 29 维 DINO patch stats 是通用局部伪造痕迹 | `NEGATIVE_OR_INCONCLUSIVE` |
| Fixed 50:50 在六个外部测试上普遍优于 CLIP | `NO_STABLE_GAIN` |
| Score-only gate 在所有外部测试上稳定优于 CLIP | `NO_STABLE_GAIN` |
| 未知域应保留 CLIP fallback 或 abstain | `SAFE_ARCHITECTURAL_BOUNDARY` |

## 8. 局限

- 外部测试已经在此前项目中检查过，因此本轮是冻结重分析，不是全新的盲测。
- 29 维 patch 统计的五种子审计只在 WildFake 上有完整缓存；不能对外部六个
  数据集给出同等完整统计。
- WildFake 五种子划分保留生成器身份，因此衡量同数据集内泛化；全新生成器
  结论来自外部测试。
- CIFAKE 和 StyleGAN3 缺少可用的多生成器族 bootstrap 结构，相关区间不能
  像 Synthbuster+ 那样解释。
- DINO mean 是 patch token 的平均，不等同于只使用单个局部 patch；因此
  “mean 有效”不能反推“局部检测有效”。
- 固定融合和 gate 的分数未做跨域概率校准；本文比较排序和固定 FPR 指标，
  不把模型分数解释为真实概率。

## 9. 复现

```bash
PYTHONPATH=src python scripts/build_moe_combined_oof.py \
  --ignore-quality \
  --json-out experiments/moe/oof_scores_combined.json \
  --npz-out experiments/moe/oof_scores_combined.npz \
  --clip-artifact artifacts/models/moe_clip_expert_v1.npz \
  --dino-artifact artifacts/models/moe_dino_expert_v1.npz

PYTHONPATH=src python scripts/fit_moe_gates.py \
  --oof experiments/moe/oof_scores_combined.npz \
  --ignore-quality \
  --report-json experiments/moe/gate_selection_report_mean_score_only.json \
  --artifact-npz artifacts/models/moe_gate_v1_mean_score_only.npz

PYTHONPATH=src python scripts/audit_clip_dino_local_patch.py \
  --out experiments/local_audit/wildfake_patch_5seed.json \
  --seeds 5 --bootstrap 1000

PYTHONPATH=src python scripts/evaluate_clip_dino_complementarity.py \
  --synthbuster /Users/zhangjintong/HKUST/ai-image-detection/data/external/synthbuster_features.npz \
  --out experiments/moe/clip_dino_external_audit.json \
  --bootstrap 1000

PYTHONPATH=src python scripts/make_clip_dino_audit_figure.py
```
