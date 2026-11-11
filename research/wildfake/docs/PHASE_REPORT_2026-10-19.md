# AI 图像检测探索阶段报告

日期：2026-10-19<br>
工作目录：`/Users/zhangjintong/HKUST/HKUST-CV/Uncharted`

## 结论摘要

当前探索没有证明“AI 图像检测问题已经解决”。更可靠的结论是一个
**两侧边界**：

1. 多生成器训练和 CLIP+DINO 对未见扩散模型有真实正向效果，但性能仍会
   在真实网络数据和跨数据源时明显退化。
2. 高质量 GAN 人脸是独立的最硬缺口。StyleGAN/StarGAN 的检测接近内容/
   来源匹配问题，局部 patch、mean-token 和低范数 token 都只能在某些
   内容匹配设置下提供部分信号。
3. 大量看似有效的人脸信号可以在“只用真实源训练”的 source control 中
   被解释掉，或因容器/数据源变化而消失。

## 数据

- WildFake-Sample：30,000 张，26 个生成器，6 个真实源。
- OpenFakeTiny：2,500 训练 / 1,250 测试，现代商业和开源模型。
- GenImage：独立 ADM、GLIDE、BigGAN、ImageNet 对照。
- Kaggle StyleGAN3：20,000 张，10k 真实 + 10k 假脸。
- ProGAN 外部样本：200 真实 + 200 假图。
- OpenFake Reddit：1,250 张真实网络分布图。

原始大文件已清理；保留紧凑特征缓存、JSON 结果和脚本。当前工作区约
0.95GB。

## 关键结果

### WildFake 全量 30k，5 seeds

| 方法 | all-real macro | matched-real | GAN | StyleGAN | StarGAN |
|---|---:|---:|---:|---:|---:|
| 29-stat patch | .841 | .703 | .777 | .650 | .538 |
| CLIP+DINO | .935 | .904 | .838 | .535 | .669 |
| DINO mean | .930 | .880 | .860 | .730 | .597 |
| mean+CLIP fusion | **.951** | **.926** | **.871** | .682 | .646 |

同源训练（其他生成器 + 匹配真实源）后 fusion 为 .941；但 source-only
control 仍有 .734。StyleGAN/StarGAN 的 fusion/source-only 分别为
.80/.66 和 .66/.48。这说明融合有内容匹配的生成线索，同时也存在明显
来源混杂。

### 全量 low-token，5 seeds

| 方法 | all-real | matched-real |
|---|---:|---:|
| low8 | .902 | .829 |
| low16 | .907 | .838 |
| low32 | .911 | .846 |
| uniform mean | .930 | .880 |
| CLIP | .935 | .904 |

低范数 token 在局部 3,220 张数据上得到 .880，在独立 StyleGAN3 上得到
.849，但全量 replay 没有超过 mean/CLIP。该机制已降级为 GAN 辅助诊断，
不是候选通用检测器。

额外的 negative controls：

- low-token high-norm 版本低于 low-norm 版本；
- label shuffle：.460 ± .012；
- GenImage ADM/GLIDE low32：.433/.319；
- ProGAN 外部 low32：.884，mean：.936；
- OpenFake 单独 token-norm：.497。

### 容器和 canonical 控制

- native mean all-real/matched：.930/.880；
- canonical 128×128 JPEG90 mean：.913/.838；
- native fusion：.951/.926；
- canonical fusion：.943/.908；
- canonical matched fusion：.908，source-only：.745。

容器损失约 .013–.038 AUROC，但没有消除信号；canonicalization 也没有
消除 source control。

### 外部 GAN / 脸部迁移

- StyleGAN/FFHQ → StarGAN/CelebA-HQ：patch .868，mean .901，CLIP .758；
- 反向 StarGAN/CelebA-HQ → StyleGAN/FFHQ：patch .779，mean .694，CLIP .587；
- 独立 StyleGAN3 包内训练：CLIP/mean/fusion .993/.973/.993；
- WildFake-trained 迁移到 StyleGAN3：.669/.686/.708。

包内近满分不等于跨包泛化；这是本轮最重要的外部否定结果之一。

### 外部扩散

- OpenFake 16 个现代生成器：patch .691，mean .774，CLIP .823，
  CLIP+mean concat .846；
- OpenFake Reddit：WildFake-trained CLIP .599；
- GenImage ADM/GLIDE：CLIP .885/.872，mean .633/.661，patch .659/.432。

CLIP 是主要外部稳定 backbone；局部 mean/patch 融合没有稳定迁移。

## 已撤回或降级的结论

- 早期 patch/mean 的局部 .777/.885/.941 等数字包含真实图重叠或小子集
  选择偏差，不能引用为全量结果。
- 低范数 token 的局部 StyleGAN3 pilot 没有在全量 replay 中复现。
- 源域/内容分类器在多个设置中足以解释大部分分数；不能把 source-only
  高分当成生成过程检测成功。

## 开放问题

1. diffusion prior residual 是否能提供不同于 CLIP 的独立信号？
2. 真实网络图片的目标域 FPR 是否能在不重排排序的情况下改善？
3. 哪些 GAN 人脸线索能在多真实源、多容器、跨数据源后仍保留？
4. 是否存在可用的跨生成器过程测量，而不是新的内容分类器？

## 复现

- [REPRODUCE.md](REPRODUCE.md)
- [STATE.md](STATE.md)
- [MECHANISM_REGISTRY.md](MECHANISM_REGISTRY.md)
- `scripts/verify_artifacts.py`：当前 19 项检查全部通过。
- `results/`：保留 JSON 结果和紧凑特征缓存。
