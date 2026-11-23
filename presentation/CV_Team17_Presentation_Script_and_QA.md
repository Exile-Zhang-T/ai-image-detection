> **Superseded by v5**：2026-11-24 起，展示主线改为“系统构建与优化”，请使用 `presentation/CV_Team17_Presentation_Script_and_QA_v5.md`。本文件保留为历史版本。

# Team 17 展示文案与问答手册

**课程项目：MAIE5421 / ARIN5201 Computer Vision，Topic 6**

**展示题目：What Are We Measuring?**

**团队：**Jiacheng Bao、Jinzhang Li、Bingkun Zhang、Jintong Zhang、Yiran Zong

**展示日期：**2026 年 11 月 27 日，周五，15 组中的第 6 组

**建议版本：**Rehearsal Draft v1

---

## 0. Canvas 已确认的展示要求

- 团队人数为 5-6 人，本项目现有 5 人。
- 每组展示约 10 分钟。
- 不需要向 Canvas 提交 slides。
- 不要求所有组员必须到场。
- 展示时不需要提交技术报告初稿。
- Final Project Presentation 占总评 20%。
- 课程常规时间为周五 19:00-21:50，地点为 G012, LSK Building。排期表没有单列每组具体开始时间；按 19:00 开始、每组约 10 分钟估算，Team 17 约为 19:50-20:00，仍应提前到场。
- Canvas 作业页显示技术报告截止为 12 月 12 日 23:59，但公告和教师 FAQ 写的是 12 月 13 日。对外只承诺较早的 12 月 12 日 23:59，并向 TA 确认系统日期。

---

## 1. 十分钟执行表

| 时间 | 讲者 | 页面 | 目标 |
|---|---|---|---|
| 0:00-1:55 | Jintong Zhang | 1-3 | 提出问题，并说明为什么“已知生成器上的高分”不能证明泛化 |
| 1:55-3:50 | Yiran Zong | 4-6 | 用容器、重采样和真实域配对说明 benchmark 混杂 |
| 3:50-5:35 | Jinzhang Li | 7-8 | 说明真正保留下来的信号和冻结模型方法 |
| 5:35-7:30 | Bingkun Zhang | 9-10 | 展示五 seed S5/S6 和跨生成器证据 |
| 7:30-9:40 | Jiacheng Bao | 11-13 | 说明失败边界、校准风险和最终结论 |

**总时长控制：**9 分 40 秒，保留约 20 秒缓冲。若现场允许 Q&A，则正文进一步压到 9 分钟左右。

---

## 2. 正式讲稿

### 幻灯 1-3｜Jintong Zhang｜0:00-1:55

**幻灯 1：标题页**

各位老师、同学好，我们是 Team 17。我们的题目是 **What Are We Measuring?**。我们研究 AI 生成图像检测，但重点不只是“能不能做一个分类器”，而是进一步追问：论文里看起来很高的准确率，到底有多少来自真实可泛化的检测能力，又有多少来自 benchmark 自身的设计。

我们的成员是 Jiacheng Bao、Jinzhang Li、Bingkun Zhang、Jintong Zhang 和 Yiran Zong。

**幻灯 2：问题设定**

一个检测器在训练中见过的生成器上得到 0.99 AUROC，并不能说明它能识别下一种生成器。原因很直接：真实图像和生成图像可能来自不同的分辨率、文件格式、压缩方式和内容分布。模型可能学到了这些捷径，而不是生成伪影。

所以我们的研究分成两个问题。第一，哪些 benchmark 因素会改变结论？第二，在控制这些因素后，哪一种视觉表征以及哪一种系统设计仍然站得住？

**幻灯 3：四个混杂因素**

我们发现四类因素都足以改变结果：容器与分辨率、重采样方式、真实图像域配对，以及数据 shard 之间的差异。其中 shard variance 约为正负 0.07，而 seed variance 约为正负 0.01，也就是说只看随机 seed 会严重低估不确定性。

下面请 Yiran 展开前三类混杂因素。

### 幻灯 4-6｜Yiran Zong｜1:55-3:50

**幻灯 4：容器与分辨率**

先看数据本身。ImageNet real 图像主要是 500 乘 377 的 JPEG，而 BigGAN、VQDM、ADM 和 GLIDE 是 128 或 256 的 PNG。只根据格式和尺寸，分类器就可以做出很准确的判断。这种差异不是生成模型留下的语义伪影，而是数据收集流程造成的 shortcut。

**幻灯 5：重采样**

第二，重采样会直接改变结论。对 ADM，bilinear 到 Lanczos 让 AUROC 从 0.657 上升到 0.855；GLIDE 从 0.716 上升到 0.920。原因是 BigGAN 原始尺寸较小，而目标生成器通常被降采样，bilinear aliasing 变成了不可迁移的线索。统一使用抗锯齿的上采样后，差距明显缩小。

**幻灯 6：真实域配对**

第三，交叉生成器测试经常同时改变生成器和真实图像域。按生成器分别配对时，CLIP 的平均 AUROC 是 0.913；严格执行 leave-one-generator-out 后只剩 0.407，部分 GAN 甚至低于随机。

这说明“泛化到新生成器”和“泛化到新真实域”不能混为一谈。接下来由 Jinzhang 介绍，在控制尺寸与格式之后，哪些表征仍然有效。

### 幻灯 7-8｜Jinzhang Li｜3:50-5:35

**幻灯 7：匹配数据后仍然保留的信号**

我们在 CNNDetection 和 ProGAN 的 matched-size 数据上重新测试。所有图像都是 256 乘 256 PNG，训练和测试都是相同格式，只保留内容类别差异。此时 CLIP global 在未见类别上仍有 0.924 AUROC，而 40 个全局统计量只有 0.534，频域形状只有 0.504。

因此，低频统计和生成器格式确实会造成虚高，但 CLIP 表征中仍然存在可迁移的语义与结构证据。

**幻灯 8：冻结检测器的结构**

最终部署模型包含两个冻结分支。第一支使用 CLIP ViT-B/32 的 layer-10 CLS，768 维；输入经过 128 乘 128 Lanczos 和 JPEG quality 90。第二支使用 DINOv2-small 的 native RGB patch-token mean，384 维。

两支分别训练 balanced L2 logistic probe，正则系数固定在 0.01 和 1.0，最后对两个分支分数做 50 比 50 平均。冻结 backbone、只训练 probe，是为了用较低算力隔离表征本身的价值。

阈值取 validation real score 的第 99 百分位，即 0.86056。seed-0 冻结模型在 70/15/15 分布内测试中达到 0.9761 AUROC、68.37% TPR，对应约 0.94% FPR。CLI 输出 `model_score`，不把它称为 calibrated probability。

### 幻灯 9-10｜Bingkun Zhang｜5:35-7:30

**幻灯 9：五 seed S5/S6**

这里比较两个只差 DINO 预处理的系统。S5 使用 native DINO mean，S6 使用 canonical DINO mean。五个 seed 都独立重新拟合 probe，并使用各自的 train、validation、test split。

S5 test AUROC 是 0.9768 加正负 0.0025，1% FPR 下 TPR 是 0.6760；S6 分别是 0.9707 和 0.5607。S6 减 S5 的 AUROC 是负 0.0061，五个 seed 的差值全部为负；TPR 下降 0.1152，也就是约 11.52 个百分点。

因此，在这个控制条件下，把 DINO 输入 canonicalise 会稳定损害融合系统。这个结论只适用于 WildFake 的分布内协议，不外推到 LOGO。

**幻灯 10：跨生成器结果**

跨生成器部分不能只看一个平均数。WildFake 26-generator macro 的 strict LOGO 是在一个 fold seed（seed 0）上跑的：平均 AUROC 是 0.9346，而 0.0992 是 26 个 generator AUROC 的跨 generator 标准差，不是 seed 标准差。GAN macro 是 0.8421，diffusion macro 是 0.9634，它们的正负号同样表示组内 generator 间的波动。

但边界同样明显：独立 StyleGAN3 只有 0.708，OpenFake Reddit 是 0.599，严格 real-source holdout 中 LAION-5B 只有 0.5794。这些协议和冻结 S5/S6 的分布内数字不能直接逐项比较，但它们共同说明：扩散模型上较强，不代表任意 GAN 或真实域都能检测。

### 幻灯 11-13｜Jiacheng Bao｜7:30-9:40

**幻灯 11：失败边界**

第一类失败是高质感 GAN 人脸。StyleGAN 的 LOGO AUROC 只有 0.5315。第二类是真实域变化，LAION-5B 的 LORSO 只有 0.5794。第三类是社交媒体分布，Reddit transfer 只有 0.599。

我们还主动保留一个数据治理限制：历史 GenImage cache 的完整 row identity 和原始 producer revision 没有被证明，因此这部分标记为 UNVERIFIED。我们不会用“代码能跑”代替“历史结果已复现”。

**幻灯 12：阈值与校准**

模型阈值是根据 validation real 的 99 百分位选择的。它给出一个明确的 operating point，但不等于一个跨分布有效的概率。`model_score` 只是用于排序和阈值判定的分数，`calibrated_probability` 保持为 null。

如果部署到新的真实域，必须在目标域上重新校准。否则 ranking 可能还可以，但概率含义会失效。

**幻灯 13：总结**

最后总结三点。第一，benchmark construction 可以比模型改进更大幅度地影响结论。第二，在最终五 seed 对照中，native DINO 比 canonical DINO 更稳定，S5 的 AUROC 是 0.9768，TPR 是 0.6760。第三，跨生成器能力有真实价值，但仍有明确边界，strict LOGO 的标准差接近 0.10。

我们的核心结论是：一个可信的 AI 图像检测结果，必须同时报告数据来源、协议、低 FPR 行为、不确定性以及失败分布。谢谢。

---

## 3. 超时时的删减顺序

1. 幻灯 4 只保留一句：“真实图像是 JPEG，生成图像是 PNG，分类器可以直接利用格式。”
2. 幻灯 5 只保留 ADM 的 0.657 到 0.855；不再逐一念 GLIDE。
3. 幻灯 10 只保留 strict LOGO macro、StyleGAN3、Reddit 三项。
4. 幻灯 11 把三个失败边界合并成一句。
5. 不删减幻灯 9 和 12，因为五 seed 对照和 `model_score` 口径最容易被追问。

---

## 4. 一分钟压缩版

我们的项目不是单纯训练一个 AI 图像分类器，而是检查 AI 图像检测 benchmark 到底测到了什么。我们发现格式、分辨率、重采样、真实域配对和 shard 差异都能显著改变 AUROC。在控制格式和尺寸后，CLIP 仍保留真实的跨类别信号。最终冻结模型使用 CLIP L10 和 native DINO patch mean 两个分支，并做 50 比 50 晚融合。五 seed 结果显示 S5 达到 0.9768 AUROC，同时 canonical DINO 对照 S6 在每个 seed 上都更差。跨生成器结果有强项也有明显边界：diffusion 较好，但 StyleGAN、Reddit 和 real-source shift 仍然困难。我们的结论是必须同时报告协议、低 FPR 性能、真实域变化和不确定性。

---

## 5. 高频 Q&A

### A. 项目定位与贡献

**Q1：用一句话解释这个项目在做什么？**

A：我们在问，AI 图像检测器的高分到底来自真实伪影，还是来自数据格式、预处理和评估协议；然后在这个认识上给出一个受控、可复现的基线。

**Q2：这和普通的二分类器有什么区别？**

A：分类器只是交付物之一。更核心的是 benchmark audit、protocol separation、五个 seed 的对照实验、低 FPR 指标和明确的失败边界。

**Q3：你们最大的创新是什么？**

A：不是提出一个全新的 backbone，而是把 benchmark 混杂因素和模型结论连在一起分析，并保留反例与负结果。例如 canonical DINO 在五 seed 中稳定变差，我们把它保留下来，而不是只报告最好看的数字。

**Q4：这个题目不是已经很成熟了吗？**

A：通用检测已经很活跃，但“高 AUROC 是否等于跨生成器泛化”仍没有被统一回答。我们的实验显示，协议设计本身就足以让结论反转。

### B. 方法与模型

**Q5：为什么冻结 CLIP 和 DINO，而不是端到端 fine-tune？**

A：冻结表征让不同实验共享完全相同的输入特征，能更干净地控制变量，也符合有限算力条件。端到端训练还可能把数据集偏差直接学进 backbone，削弱 benchmark audit 的可解释性。

**Q6：为什么选 CLIP layer 10？**

A：它是冻结实现使用的稳定表征。我们不声称 L10 是唯一最优点，因为不同 shard 上层间排名会变化。这里的目标是固定一个可复现实例，而不是做全局架构搜索。

**Q7：为什么 DINO 用 patch-token mean？**

A：mean token 提供全局的局部纹理汇总，并且 384 维成本较低。五 seed 结果只说明 native-input mean 比 canonical-input mean 好，不证明 mean 一定优于所有 token pooling。

**Q8：为什么做 late fusion，而不是 concat 一个分类器？**

A：两条分支的维度、预处理和尺度不同。独立标准化和独立 probe 后再做 50 比 50 平均，避免一个分支的数值尺度主导另一个分支，也让每个分支可以被单独诊断。

**Q9：50 比 50 是调出来的吗？**

A：不是。它是无额外超参数的固定融合规则。我们没有声称它是最优权重；固定权重能减少在 validation 上过拟合的机会。

**Q10：C=0.01 和 1.0 怎么来的？**

A：每个 seed 在自己的 validation split 上选择 C。frozen seed-0 artifact 对应 CLIP 0.01 和 DINO 1.0。五 seed 表则每个 seed 独立 refit 和重新选择。

**Q11：阈值 0.86056 是什么？**

A：validation real scores 的第 99 百分位，目标是把分布内 real 的 false-positive rate 控制在约 1%。它不是在所有分布上都保证 1% FPR 的阈值。

**Q12：为什么输出 `model_score`，而题目写 confidence probability？**

A：跨域时概率校准会失效，因此我们不把原始 logistic score 冒充 calibrated probability。CLI 输出 score、threshold、prediction，并令 `calibrated_probability=null`。若部署目标明确，应在该目标域上单独拟合 calibration。

**Q12A：你们的 loss function 是什么？**

A：最终系统真正训练的只有两个 logistic probe，loss 是 **class-balanced binary cross-entropy**，并带 L2 正则。也就是加权二元交叉熵加 L2 penalty。CLIP 和 DINO 两个分支分别训练，不联合 fine-tune backbone。

**Q12B：loss 的数学形式是什么？**

A：对单个分支，令 AI 标签 `y=1`、real 标签 `y=0`，probe 输出 `p=P(y=1|x)`，则目标是：

```text
L = -1/N * Σ w_i [ y_i log(p_i) + (1-y_i) log(1-p_i) ]
    + 1/(2C) * ||beta||_2^2
```

第一项是加权二元交叉熵，第二项是 L2 正则。`beta` 是 logistic probe 的权重向量。`C` 越小，正则越强。

**Q12C：`class_weight="balanced"` 具体做什么？**

A：WildFake 30k 中 AI 为 19,500 条，real 为 10,500 条。balanced weight 会按类别频数反比放大少数类，使两类在损失中大致等权。原因是本项目关心真假检测，不希望多数类因为样本更多而主导 probe。

**Q12D：C=0.01 和 C=1.0 是怎么选的？**

A：每个分支分别在候选集合 `{0.001, 0.01, 0.1, 1.0}` 上训练 probe，然后用 validation AUROC 选 C。CLIP 选中 0.01，DINO 选中 1.0。test 不参与 C 或 threshold 的选择。

**Q12E：你们用 SGD、Adam、batch size 和 learning rate 吗？**

A：最终 probe 没有使用神经网络式的 mini-batch SGD。代码直接调用 `sklearn.linear_model.LogisticRegression`，用其默认迭代求解器优化凸的 logistic 目标，`max_iter=4000`。因此没有需要报告的 learning rate、batch size 或训练 epoch。

**Q12F：融合层也有 loss 吗？**

A：没有。两个 probe 各自训练后，融合固定为 `0.5*p_clip + 0.5*p_dino`，再在 validation real 上选阈值。融合层本身没有参数，也没有再次反向传播。

**Q12G：一共训练了多少参数？**

A：两个 logistic probe 共有 `768+1+384+1=1154` 个可训练参数。`StandardScaler` 的 mean/scale 是从训练集统计出来的确定性参数，不通过反向传播学习。CLIP 和 DINO backbone 均冻结。

**Q12H：为什么不用 focal loss、contrastive loss 或 joint loss？**

A：最终比较的目标是受控地表征与预处理，而不是做大规模损失函数搜索。加权交叉熵是凸的、透明且与当前低容量 probe 匹配。focal loss 主要处理难例，contrastive loss 需要额外正负样本构造，joint loss 会引入 backbone 训练和优化策略，都会扩大变量。没有相应消融时，我们不会声称它们更差。

**Q12I：为什么用 validation AUROC 选 C，而不是 validation loss？**

A：最终评价重点是真假排序能力和低 FPR 操作点，因此超参数选择使用与目标更一致的 validation AUROC。训练阶段仍由交叉熵定义分类器。这种做法的代价是 logistic 输出不能被自动视为校准概率，这也正是我们单独保留 `model_score` 的原因。

### C. 实验与统计

**Q13：最重要的实验结果是什么？**

A：两个结果同等重要。第一，benchmark 设计可以造成至少 0.2 级别的 AUROC 变化；第二，在控制数据与 split 后，native DINO 的 S5 在五个 seed 上全部优于 canonical DINO 的 S6。

**Q14：S5 和 S6 具体差在哪里？**

A：只差 DINO 预处理。S5 使用 native RGB，S6 使用 canonical 128/Lanczos/JPEG-90。CLIP 分支、分类器形式、融合方式和数据 split 保持一致。

**Q15：0.0061 AUROC 是不是太小？**

A：单看 AUROC 不大，但五个 seed 的差值全部为负，说明方向一致；在 1% FPR 的操作点上，TPR 下降 0.1152，实际影响更大。

**Q16：为什么看 TPR@1% FPR？**

A：图像真实性检测在实际部署中不能让假图漏检太多，也不能误伤太多真图。低 FPR 下的 TPR 比总体 accuracy 更接近安全审查或内容审核的操作需求。

**Q17：为什么不只报告 accuracy？**

A：accuracy 受类别比例和阈值影响。AUROC 衡量排序，TPR@1% FPR 衡量低误报操作点，两者结合起来更透明。

**Q18：为什么五个 seed 的冻结模型数字和 seed-0 数字略有不同？**

A：五 seed 是每个 seed 独立划分、拟合和选 C 的 refit 结果；部署 artifact 固定 seed-0。两者都是真实结果，但回答的是不同问题。

**Q19：S6 为什么变差？**

A：当前证据能说明 canonicalisation 损害了 DINO 分支在这个协议中的可迁移信息，但不能把原因唯一归因于 JPEG、重采样或分辨率中的某一项，因为 S6 同时改变了这些预处理步骤。

**Q20：跨生成器结果为什么有多个数字？**

A：strict LOGO、GAN-only LOGO、diffusion-only LOGO、external transfer 和 real-source holdout 是不同协议。它们不能直接拼成一个“总泛化分数”。

**Q21：strict LOGO 的均值不错，为什么不能说模型可靠？**

A：26-generator macro 是 0.9346，但标准差接近 0.10；StyleGAN 等具体子集只有约 0.53。平均值掩盖了高风险生成器。

**Q22：为什么选择 WildFake 30k？**

A：它提供 30,000 个对齐特征样本、足够覆盖多种 group 和 condition，并允许五 seed 的 group-by-condition 分层比较。它适合做受控研究，但不能代替所有真实互联网数据。

### D. 数据、偏差与泛化

**Q23：数据里最大的偏差是什么？**

A：真实图像与生成图像在格式、分辨率、压缩和真实域来源上并不天然匹配。我们的 benchmark audit 显示这些差异足以改变模型排名。

**Q24：你们怎么减少 leakage？**

A：split 在 group 和 condition 上分层；source/handoff identity 用于检查行覆盖；real-source holdout 会排除对应真实源。当前 30k handoff 的 identity index 已验证，但历史 GenImage 的 parent-image lineage 仍有部分无法追溯。

**Q25：什么是 W-SEEN、LOGO 和 LORSO？**

A：W-SEEN 是在同分布的生成器集合内做 70/15/15；LOGO 是留出一个生成器族或在生成器间循环；LORSO 是进一步留出真实来源。三者回答的泛化问题不同。

**Q26：为什么 matched-source control 是 target-informed？**

A：选择最近真实域时使用了未标注的 held-out fake features，所以它是诊断性对照，不是严格透明的部署式泛化实验。

**Q27：历史 GenImage 结果是否完全复现？**

A：没有。部分历史 cache row identity、原始 producer revision 和调用路径无法证明，因此标记为 UNVERIFIED。我们保留了已验证的当前 30k handoff 与对应的 S5/S6 结果。

### E. 鲁棒性、部署与伦理

**Q28：对 JPEG、模糊、噪声和缩放是否鲁棒？**

A：我们已经在最终 frozen late-fusion artifact 上补做了分辨率控制。把相同样本缩到 32×32 JPEG 后，BigGAN、ADM、GLIDE 的 AUROC 分别从 0.937、0.719、0.896 掉到 0.553、0.492、0.413；完整 CIFAKE 32×32 test 的融合 AUROC 也只有 0.579。因此低分辨率必须被明确列为失败边界。JPEG、模糊、噪声的其他组合仍不能从历史结果直接外推。

**Q28b：发现失败之后，你们准备怎么改进？**

A：低分辨率单独训练一个专用分支。我们只用 CIFAKE 官方 train 做拟合、选 C 和校准阈值，并先删除 378 张与 test 字节完全相同的 fake 图。去重后，原融合模型 AUROC 是 0.584；32×32 specialist 达到 0.995，TPR@1% FPR 从 2.71% 升到 90.22%。拟合集每类 50 张时 AUROC 已有 0.950，但这里仍另用了固定的开发集和校准集，不能把它说成端到端只需要 100 个标签。因此改进方法是输入域路由加专用 probe，而不是继续盲目使用通用阈值。这个目前是单一固定 split 的 pilot，下一步还要做五 seed 复现；它只适用于有标注的 32×32 域，不宣称解决现代生成器。

**Q29：为什么不能直接把 `model_score` 当概率？**

A：模型 score 是 fusion 后的排序量。不同生成器和真实域下，同样的 score 可能对应完全不同的真实概率。没有目标域校准数据时，不应给用户一个虚假的概率。

**Q30：约 0.94% FPR 和 68.30% TPR 怎么解释？**

A：这是 seed-0 冻结模型在分布内验证/测试口径下的 operating point。它不保证跨域仍然是 1% FPR，跨域结果需要重新统计。

**Q31：模型最难处理什么？**

A：高质感 GAN 人脸、真实图像域变化、社交媒体压缩与内容分布迁移。最典型的是 StyleGAN LOGO 约 0.53、LAION LORSO 约 0.58、Reddit transfer 约 0.60。

**Q32：能否用于社交媒体自动审核？**

A：只作为辅助信号，不单独裁决。展示模型版本、分数、阈值和不确定性，保留人工复核与申诉渠道。

**Q33：有没有隐私或版权风险？**

A：训练数据包含真实图像和多个公共 benchmark，部分原始图像的权利链没有完全闭合，因此我们不重新分发原始图片，只发布代码、配置、聚合结果和受控 artifact。

### F. 工程与可复现性

**Q34：输入和输出是什么？**

A：输入为 JPEG 或 PNG，输出 JSON 包含 `model_score`、`threshold`、`prediction`、`model_version` 和 `calibrated_probability`。其中 `prediction` 是 `ai` 或 `real`，概率字段保持 null。

**Q35：推理能否离线？**

A：可以。设置 `HF_HUB_OFFLINE=1` 并准备本地 CLIP/DINO 权重和 frozen bundle 后，CLI 默认使用 CPU 推理。首次下载权重必须显式开启。

**Q36：你们做了哪些测试？**

A：当前本地测试套件全部通过；需要预训练权重的集成测试默认跳过，但在缓存权重和离线模式下单独运行也通过。另外，外部数据 JSON、单图/批量一致性、路由和 seed-0 reproduction 检查都通过。

**Q37：如果给更多算力和数据，下一步做什么？**

A：第一，在同一个 frozen artifact 上完整重跑四种扰动；第二，扩展到更多真实互联网域和生成器族；第三，按来源分组做严格去重与 parent lineage；第四，在目标域上做可审计的 calibration；第五，补充 explainability 和 selective prediction。

**Q38：这个项目最大的 limitation 是什么？**

A：协议覆盖不均匀。我们有强的分布内和若干 LOGO/迁移证据，但仍缺当前模型的完整扰动矩阵；同时，历史 GenImage cache 的一部分 provenance 无法完全恢复。

---

## 6. 数字速查

| 指标 | 数值 | 口径 |
|---|---:|---|
| 冻结模型 seed-0 AUROC | 0.9761 | WildFake W-SEEN，70/15/15 |
| 冻结模型 seed-0 TPR@1% FPR | 0.6837 | 同上 |
| S5 五 seed AUROC | 0.9768 +/- 0.0025 | WildFake W-SEEN，native DINO |
| S6 五 seed AUROC | 0.9707 +/- 0.0029 | WildFake W-SEEN，canonical DINO |
| S6-S5 AUROC | -0.0061 +/- 0.0007 | 五个 per-seed delta 全为负 |
| S5 TPR@1% FPR | 0.6760 +/- 0.0364 | 五 seed |
| S6 TPR@1% FPR | 0.5607 +/- 0.0520 | 五 seed |
| strict LOGO macro | 0.9346 +/- 0.0992 | LOGO seed0；26-generator 间 SD |
| GAN macro | 0.8421 +/- 0.1712 | LOGO seed0；GAN 间 SD |
| diffusion macro | 0.9634 +/- 0.0254 | LOGO seed0；diffusion 间 SD |
| StyleGAN LOGO | 0.5315 | strict LOGO |
| Independent StyleGAN3 | 0.708 | external transfer |
| OpenFake Reddit | 0.599 | external transfer |
| LAION-5B LORSO | 0.5794 +/- 0.0123 | corrected real-source holdout |
| CIFAKE，20k official test | 0.5794 | 32x32 external test |
| Synthbuster+，2.8k official test | 0.6820 | 13-generator external test |
| CIFAKE routed specialist | 0.9945 | clean test；使用 train labels |

---

## 7. 上台前必须统一的口径

- 不说“彻底解决 AI 图像检测”。
- 不说 `model_score` 是校准概率。
- 不说 S5/S6 的 WildFake W-SEEN 结果是 LOGO。
- 不把不同 panel 或不同协议的结果直接比较。
- 不声称历史 GenImage 全流程已复现。
- 不说 StyleGAN、Reddit、LAION-5B 已经解决。
- 如果被问到弱点，先说明数据、协议和已知失败边界，再说明下一步实验。

---

<!-- pagebreak -->

## 8. 分工口径

正式讲稿只使用已验证的工程事实。若老师追问每位成员的贡献，建议让成员按实际操作回答，并以 `docs/CONTRIBUTION_LOG.md` 为准：JT 负责冻结模型、训练评估和仓库集成；LJ 负责单图 CLI、测试和方法稿；BK 负责 ablation、五 seed 统计与图表；JC 负责 provenance、评测协议与缓存身份审计；YR 的论文/理论分工需要组内再次统一表述后再对外说明。
