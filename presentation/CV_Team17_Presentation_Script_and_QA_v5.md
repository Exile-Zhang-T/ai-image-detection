# Team 17 展示文案与问答手册（v5）

**课程项目**：MAIE5421 / ARIN5201 Computer Vision，Topic 6  
**展示题目**：From 0.99 to “I don’t know” — Building an AI-image detector that knows its domain  
**团队**：Jiacheng Bao、Jinzhang Li、Bingkun Zhang、Jintong Zhang、Yiran Zong  
**展示日期**：2026 年 11 月 27 日，周五，15 组中的第 6 组  
**对应 deck**：`presentation/out/CV_AI_Image_Detection_Talk_v5.pptx`（13 页）  
**版本**：Rehearsal Draft v5（系统主线）

---

## 0. 这次展示的主线

不是“我们跑了很多实验”，而是：

> **我们先把检测器当系统做：建立可审计的评测 → 发现单模型在真实域失败 → 用路由、专用分支、校准和拒判把系统补起来。**

研究/实验只回答“为什么下一步要改系统”。每一页都对应一个工程决策；老师问“学到了什么”时，第 12 页就是答案。

---

## 1. 十分钟执行表

| 时间 | 讲者 | 页面 | 目标 |
|---|---|---|---|
| 0:00–1:50 | Jintong Zhang | 1–3 | 产品问题：检测器是决策系统；0.99 的幻觉 |
| 1:50–3:40 | Yiran Zong | 4–6 | 评测契约、冻结基线、外部失败 |
| 3:40–5:35 | Jinzhang Li | 7–9 | 诊断、32px 专用分支、现代分支 |
| 5:35–7:35 | Bingkun Zhang | 10–11 | 域路由 + 拒判、系统结果 |
| 7:35–9:40 | Jiacheng Bao | 12–13 | 五条教训、路线图、收束 |

**总时长控制**：9 分 40 秒，留约 20 秒缓冲。若现场 Q&A 时间被压缩，按第 3 节删减。

---

## 2. 正式讲稿

### 幻灯 1｜Jintong｜0:00–0:20｜标题

各位老师、同学好，我们是 Team 17。我们的题目是 **From 0.99 to “I don’t know”**。

我们做的不是“再训练一个 AI 图像分类器”。我们做的是一个**知道自己在哪个域、什么时候该拒判**的检测系统。

### 幻灯 2｜Jintong｜0:20–1:00｜检测器是决策系统

一个检测器真正的输出不应该是“一个分数”，而是三种决策：**AI、真实、拒判**。

为什么要有拒判？因为误报和漏报都有成本；在没有证据的域里，最危险的不是错，而是**自信地错**。

所以一个可上线的内核必须回答三个问题：**这是哪个域？有多确定？证据是什么？** 我们旧的输出只有一个 `model_score` 和一个阈值，它不会说“我不知道”。

### 幻灯 3｜Jintong｜1:00–1:50｜0.99 的幻觉

我们一开始也拿到了看起来很好的数字：已知生成器上 0.99。

但我们做了 benchmark audit，发现四类因素都足以改变结论：容器/分辨率、重采样 kernel、真实域配对、数据 shard 差异。比如 GLIDE 从 0.999 掉到 0.920；ADM 从 0.657 到 0.855；CLIP 在同一生成器内是 0.913，严格 leave-one-generator-out 只剩 0.407；shard variance 是 ±0.07，而 seed variance 只有 ±0.01。

**结论**：0.99 有一部分是 benchmark 给的，不是模型给的。所以在改模型之前，我们先改了“我们怎么测”。

### 幻灯 4｜Yiran｜1:50–2:35｜系统改动 1：评测契约

我们建立了一个可审计的评测契约：数据 revision 和 SHA-256 固定；生成器和真实源都不交叉；主指标是 **TPR at 1% FPR**，并带 bootstrap 置信区间；我们跑 label-shuffle 和 real-vs-real 负控制；所有结果按域、按生成器报告；模型 artifact 有版本和 hash。

这一页看起来不“酷”，但它是后面所有数字可信的前提。

### 幻灯 5｜Yiran｜2:35–3:10｜系统改动 2：冻结基线

在这个契约下，我们冻结了一个双分支基线：CLIP L10 的 768 维 CLS，加 DINOv2-small 的 384 维 patch mean；各自标准化、各自训练一个 L2 logistic probe，最后 50:50 平均；阈值取 validation real 的第 99 百分位，0.86056。

在 WildFake 分布内，它给出 AUROC 0.9761、TPR@1% 0.6837。两个 backbone 都是冻结的，只有两个线性 probe 在学习，所以变量干净、结果可复现。

### 幻灯 6｜Yiran｜3:10–3:40｜外部冲击

但把它原封不动放到外部数据上，结果很难看：CIFAKE 32×32 全测试 AUROC 0.579，TPR@1% 只有 2.65%；Synthbuster+ 13 个生成器 AUROC 0.682，TPR@1% 11.35%；OpenFakeTiny 2025–2026 生成器 AUROC 0.847，TPR@1% 39.08%。

更细的 per-generator 结果更刺眼：FLUX.1-dev 的 same-content paired win 只有 50%，等于抛硬币；Imagen 3 是 54.5%，SD3 是 58.5%，而 DALL·E 3 是 93.5%。分数也饱和了：CIFAKE 上 real 的中位分数 0.991，fake 是 0.996，阈值已经没有意义。

我们的判断是：**这不是 ranking 的 bug，是 domain coverage 的问题。**

### 幻灯 7｜Jinzhang｜3:40–4:15｜诊断：两个边界

我们做了两个诊断。

第一，分辨率控制：同一批样本，native 对比缩到 32×32 / JPEG-90。BigGAN 从 0.937 掉到 0.554，ADM 从 0.719 到 0.492，GLIDE 从 0.896 到 0.413。

第二，现代生成器：模型训练数据里没有 2025–2026 的生成器 family，所以它在 FLUX、Imagen 3、SD3 上接近机会水平。

所以不是“一个更大的 probe”能解决，而是两个不同的边界：**低分辨率**和**现代生成器覆盖**。我们建两个分支，而不是一个混在一起的模型。

### 幻灯 8｜Jinzhang｜4:15–4:50｜系统改动 3：32px 专用分支

第一个分支是 32×32 specialist。我们只用 CIFAKE 官方 train split，按 70/15/15 分成 fit/dev/calibration；先移除了 378 张与 test 字节完全相同的 fake 图，避免泄漏。

结果：clean test 上，原融合模型 AUROC 0.584、TPR@1% 2.71%；专用分支 AUROC 0.995、TPR@1% 90.22%。

路由规则很简单：`max(width, height) ≤ 32` 就走 specialist。它是 **domain-specific branch**，不是通用修复。

### 幻灯 9｜Jinzhang｜4:50–5:35｜系统改动 4：现代生成器分支

第二个分支是现代生成器分支。数据是 OpenFakeTiny 的 generator-disjoint `core_train + core_validation`，共 2,500 张（2,001 fit + 499 calibration）；80/20 分 fit/calibration，5-fold 选 C，temperature scaling 在 calibration 上做；`core_test` 完全不参与拟合和选择。

结果：OpenFakeTiny 2025–2026 `core_test` 从 legacy CLIP 的 **0.847 / 0.391** 提到 **0.959 ± 0.004 / 0.584 ± 0.034**（5 seeds 均值 ± SD；production artifact 是 seed 0，0.963 / 0.611）；Reddit 从 **0.638 / 0.090** 提到 **0.823 ± 0.008 / 0.311 ± 0.033**。

但边界也要讲清楚：在只有 66 张的全新 family 上，AUROC 只从 0.888 到 0.908 ± 0.007，TPR@1% 从 0.364 到 0.367 ± 0.035；而且这个分支在旧 WildFake 域上掉到 0.655。

所以它是 **modern-family coverage** 的改进，不是通用检测器；必须路由，不能替换。

### 幻灯 10｜Bingkun｜5:35–6:35｜系统改动 5：域路由与拒判

那系统怎么知道用哪个分支？我们训练了一个 **legacy vs modern 的域路由**：输入是 CLIP L10，训练集是 WildFake train 和 OpenFakeTiny core_train，validation 校准，test 完全不碰。

在 held-out 上，域 AUROC 0.9985；路由准确率 97.46%；abstain 率 2.31%。WildFake test 有 98.5% 走 legacy，OpenFake core_test 有 93.6% 走 modern。

路由 logit 在 `[-1, +1]` 之外才做决定，带内直接 **abstain**。这个 ±1 的 band 是 test 之前固定的，不是在 test 上调的。

要说清楚：这是一个 **supervised domain fingerprint**，不是通用 OOD detector。真正新的域仍可能被误路由；所以系统保留拒判，而不是强行二选一。一个二次检查很说明问题：Synthbuster+ 上 modern branch 的 ranking 从 0.682 提到 0.809，但 router 仍然把 97.7% 判成 legacy——ranking 变好，不等于系统会用它。

### 幻灯 11｜Bingkun｜6:35–7:35｜系统结果

把四个域放在一起看：

- WildFake legacy：legacy 路由 98.5%，AUROC 0.976，TPR@1% 0.684，coverage 98.6%，固定阈值下 TPR 68.1%；
- OpenFake 2025–26：modern 路由 93.6%，AUROC 0.963（seed-0 artifact；5-seed mean 0.959 ± 0.004），TPR@1% 0.611，coverage 94.6%，固定阈值下 TPR 42.7%；
- OpenFake Reddit：modern 路由 96.6%，AUROC 0.831，TPR@1% 0.349，coverage 97.0%，固定阈值下 TPR 30.7%；
- CIFAKE 32×32：specialist，AUROC 0.995，TPR@1% 0.902，coverage 100%，固定阈值下 TPR 89.8%。

旧的单模型在 CIFAKE 是 0.579、Synthbuster 是 0.682；新系统不是“所有数字都变好”，而是**每个域有明确的证据、明确的 route、或者明确地拒判**。Synthbuster+ 的二次检查还提醒我们：modern branch 的 ranking 可以到 0.809，但 router 仍把 97.7% 判成 legacy，fixed threshold 下 TPR 只有 1.3%——routing/calibration 没有跨域迁移，这就是下一步。

### 幻灯 12｜Jiacheng｜7:35–8:50｜五条教训

我们学到五件事：

1. **Benchmark construction 可以主导结论**。四类混杂因素让 AUROC 变动 0.07–0.51，比很多模型改进都大。
2. **Domain shift 才是真问题**。分布内 0.976，CIFAKE 只有 0.579；一个 AUROC 不能代表可部署性。
3. **Data coverage beats architecture**。2.5k 张现代生成器图片（2,001 张 fit），5 seeds 把 modern AUROC 从 0.847 提到 0.959 ± 0.004；这比继续调 probe 有效得多。
4. **一个域里强的分支，在另一个域会崩**。现代分支在 WildFake 只有 0.655；所以 routing/abstention 是一等公民，不是补丁。
5. **Calibration 是域内性质**。Reddit 上 ECE 0.259，core_test 是 0.076；不能把一个 score 当跨域概率卖。

我们保留了很多负结果：LOGO 的 1 个 fold seed、StyleGAN 0.53、LAION LORSO 0.58、Reddit 0.60、历史 GenImage provenance UNVERIFIED。这些不是“没做好”，而是系统的设计输入。

### 幻灯 13｜Jiacheng｜8:50–9:40｜收束与下一步

我们的系统现在是一个 **functional kernel v1**：三个分支加一个 router；88 个测试通过；所有 artifact 有版本和 hash；决策契约里有 `ai / real / abstain`。

证据是：分布内 0.976；现代 0.959 ± 0.004（5 seeds）；32px 0.995；混合测试 abstain 2.31%。

下一步：Synthbuster+ 的二次检查已完成（ranking 0.682→0.809，但 router 97.7% legacy）；接下来是 target-domain routing/calibration、人工复核和监控；最后才是 HTTP service 和部署。

一句话：**一个可信的检测器，不是分数最高的分类器，而是一个知道自己的域、并且敢说“我不知道”的系统。**

谢谢，欢迎提问。

---

## 3. 超时删减顺序

1. 幻灯 5 只保留“CLIP L10 + DINO mean，50:50，0.9761/0.6837”，不展开两个 probe。
2. 幻灯 7 只保留 BigGAN 的 0.937→0.554，不再逐条念 ADM/GLIDE。
3. 幻灯 10 只保留域 AUROC 0.9985、abstain 2.31%，不念路由分布。
4. 幻灯 12 把五条合并成三条：benchmark、domain coverage、routing/calibration。
5. 不删幻灯 9 和 11，因为现代分支和系统结果是主线。

---

## 4. 一分钟压缩版

我们把 AI 图像检测当系统做，而不是当分类器做。先建立可审计评测，发现 0.99 很大一部分来自 benchmark；冻结的 CLIP+DINO 基线分布内有 0.976，但在 CIFAKE 只有 0.579、Synthbuster 只有 0.682、现代生成器 0.847。诊断后我们做了三个系统改动：32px 专用分支把 CIFAKE 从 0.584 提到 0.995；2.5k 现代生成器数据把 modern AUROC 从 0.847 提到 0.959（5 seeds）；legacy-vs-modern 域路由达到 0.9985，带内拒判 2.31%。我们学到的是：benchmark 会骗人、domain shift 才是真问题、data coverage 比架构更有效、强分支会跨域崩、calibration 是域内性质。

---

## 5. 高频 Q&A

### A. 定位与贡献

**Q1：一句话解释这个项目。**  
A：我们把 AI 图像检测从“一个分数”做成“一个知道域、能校准、会拒判的系统”，并用外部数据证明单模型在真实域里不成立。

**Q2：这和普通二分类器有什么区别？**  
A：二分类器只给 score；我们的输出有 route、branch、calibrated probability、decision（ai/real/abstain）、版本和证据。系统还要决定“这个输入属于哪个域”。

**Q3：最大的贡献是什么？**  
A：不是新 backbone，而是三件事连起来：可审计评测、失败驱动的多分支系统、以及明确的拒判/claim boundary。外部失败没有被藏起来，而是变成了系统设计。

**Q4：为什么现在才做系统？**  
A：因为先得知道失败在哪里。没有 CIFAKE/Synthbuster 的外部测试，我们不会知道 32px 和现代生成器是两个不同边界；先做系统会优化错对象。

### B. 方法与模型

**Q5：为什么冻结 CLIP/DINO，不端到端 fine-tune？**  
A：冻结让不同实验共享完全相同的输入特征，变量干净、算力可控、可复现；我们的目标是先隔离表征和系统问题，不是刷 SOTA。端到端 fine-tune 是下一步，不是当前证据能支持的结论。

**Q6：为什么 CLIP L10？**  
A：它是冻结基线里稳定的表征；我们不声称 L10 是唯一最优，不同 shard 上层间排名会变。它是一个可复现的固定实例。

**Q7：为什么 DINO 用 patch mean？**  
A：mean token 是全局局部纹理汇总，384 维成本低；五 seed 只说明 native-input mean 比 canonical-input mean 好，不证明它优于所有 pooling。

**Q8：为什么 50:50 late fusion，而不是 concat？**  
A：两条分支维度、预处理、尺度不同；独立标准化、独立 probe 后再平均，避免一支主导另一支，也方便单独诊断。50:50 是无额外超参数的固定规则，不是调出来的最优权重。

**Q9：训练了什么？loss 是什么？**  
A：最终系统真正训练的是 logistic probe；loss 是 class-balanced binary cross-entropy + L2。CLIP 和 DINO 两个分支分别训练；现代分支是 CLIP-only 的 balanced L2 logistic。融合层没有参数，没有再训练。

**Q10：一共多少参数？**  
A：legacy 两个 probe 共 768+1+384+1 = 1,154 个可训练参数；StandardScaler 的 mean/scale 是确定性统计量。现代分支是 768+1 个参数。backbone 全部冻结。

**Q11：阈值 0.86056 怎么来的？**  
A：validation real scores 的第 99 百分位，目标是在分布内把 FPR 控制在约 1%。它不是跨域保证；跨域必须重新校准。

**Q12：为什么输出 `model_score` 而不是概率？**  
A：原始 score 不是校准概率。我们单独拟合了 temperature calibration，`calibrated_probability` 只在有 calibration artifact 的分支返回；32px specialist 返回 null，并标注 `calibration: unavailable`。

**Q13：现代分支怎么训练的？**  
A：OpenFakeTiny generator-disjoint `core_train + core_validation`，共 2,500 张（2,001 fit + 499 calibration）；80/20 fit/calibration；5-fold 选 C；temperature 在 calibration 上拟合；`core_test` 完全不参与拟合、选 C、选阈值。5 seeds 已完成：每 seed 重新 split/C/threshold/temperature；production artifact 用 seed 0（0.963 / 0.611）；5-seed mean 0.959 ± 0.004 / 0.584 ± 0.034。

**Q14：路由是怎么训练的？**  
A：legacy = WildFake train，modern = OpenFakeTiny core_train；validation 校准；test 不碰。输入是 CLIP L10，输出是 legacy-vs-modern 的 logit；logit 在 [-1, +1] 带内 abstain。域 AUROC 0.9985，路由准确率 97.46%。

**Q15：路由是不是只是在记数据集？**  
A：是“域指纹”，不是通用 OOD。它在两个评测域上很强，但真正新的域可能被误路由；所以我们保留 ±1 的拒判带，并在 limitation 里写清楚。下一步是更强的 OOD/开放集检测。

### C. 数字与统计

**Q16：最重要的数字是哪个？**  
A：两条：分布内 0.9761/0.6837；外部 CIFAKE 0.579/0.0265。它们一起说明“高分不等于可部署”。系统改进后再加：现代 0.959 ± 0.004 / 0.584 ± 0.034（5 seeds；seed-0 artifact 0.963/0.611），32px 0.995/0.902，路由 abstain 2.31%。

**Q17：LOGO 0.9346 ± 0.0992 是五 seed 吗？**  
A：不是。这是 1 个 LOGO fold seed；±0.0992 是 26 个 held-out generator AUROC 的总体标准差，不是 seed 方差。我们已经在 deck、FINAL_RESULTS 和问答稿里统一改口径。LORSO 才是 5 seeds。

**Q18：S5/S6 五 seed 是什么？**  
A：WildFake 30k、group×condition 70/15/15、5 seeds、每 seed 独立 refit：S5 native DINO mean test AUROC 0.9768±0.0025、TPR@1% 0.6760±0.0364；S6 canonical 0.9707±0.0029、0.5607±0.0520；delta −0.0061±0.0007，五个 per-seed delta 全负。

**Q19：CIFAKE 到底是 0.579 还是 0.995？**  
A：两个口径。冻结融合在**完整 20k test** 是 0.579；去重后的 clean test（10,000 real + 9,622 fake）上，冻结融合是 0.584，专用分支是 0.995。0.995 需要 CIFAKE train labels，不是 zero-shot。

**Q20：现代分支 0.959 是不是说明现代生成器解决了？**  
A：不是。0.959 ± 0.004 是 OpenFakeTiny core_test 的 5-seed 结果（seed-0 artifact 0.963）；只有 66 张全新 family 时 AUROC 0.908 ± 0.007、TPR@1% 0.367 ± 0.035，而且它在旧 WildFake 域掉到 0.655。它是 coverage 改进，不是通用解。

**Q21：为什么现代分支在 WildFake 上这么差？**  
A：训练域是 OpenFakeTiny 的现代生成器和 laion/pexels 真实源；WildFake 的生成器 family、真实源和预处理都不同。分类器没有见过 legacy 域，AUROC 0.655 是 domain shift 的直接证据，也是必须路由的原因。

**Q22：LORSO 是什么？**  
A：leave-one-real-source-out：把一个真实源整体留出，排除在训练和 validation 之外。修正后 5 seeds：AFHQ 0.941、CelebA-HQ 0.940、Church 0.942、FFHQ 0.903、ImageNet 0.758、LAION-5B 0.579。旧 0.967–0.986 因为真实源泄漏已撤回。

**Q23：为什么 StyleGAN 只有 0.53？**  
A：高质感 GAN 人脸是边界；LOGO 单 seed 的 StyleGAN 0.5315，StarGAN 0.6853。我们不把它平均掉，而是明确列为 failure boundary。

**Q24：历史 GenImage 结果复现了吗？**  
A：没有完全复现。部分 cache row identity 和 producer revision 无法证明，所以标记 UNVERIFIED；当前 30k handoff 和 frozen artifact 是可复核的。我们不用“代码能跑”替代“历史结果已复现”。

### D. 部署、伦理与下一步

**Q25：现在能上线吗？**  
A：还不能直接上线。现在是 **functional kernel v1**：路由、校准、拒判、版本化 artifact、测试都有；但没有 HTTP service、鉴权、限流、持久化、漂移监控和人工复核队列。这些是 deployment work，不是 kernel work。

**Q26：abstain 2.31% 够吗？**  
A：这是混合 held-out 上的 router abstain，不是所有不确定性的上界。真正部署要按目标域设 coverage/risk 目标，并加 per-image confidence abstain、人工复核和申诉。2.31% 说明“拒判是可用机制”，不是“2.31% 就安全”。

**Q27：新域怎么办？**  
A：当前会落在 router 的 unknown 带或误路由。正确做法是目标域标注 + calibration + few-shot probe；没有目标域证据时，系统应该 abstain，而不是硬猜。

**Q28：为什么不直接训练一个更大的模型？**  
A：外部失败首先是数据覆盖和域问题，不是容量问题。2.5k 现代数据（2,001 张 fit）把 modern AUROC 提高 0.116；继续调 legacy probe 不会解决 FLUX/32px。更大模型是下一步，但不能替代路由和评测。

**Q29：隐私和版权？**  
A：不重新分发原始图片；只发布代码、配置、聚合结果和受控 artifact。部分数据集 license 未声明，训练数据权利链没有完全闭合，所以系统定位是审核辅助，不单独裁决。

**Q30：如果给更多时间/算力？**  
A：第一，Synthbuster+ 二次检查已完成（modern ranking 0.682→0.809，但 router 97.7% legacy、fixed-threshold TPR 1.31%）；第二，目标域 routing/calibration 和 selective prediction 的 coverage–risk 曲线；第三，开放集/OOD 路由；第四，fine-tune 现代 backbone；第五，服务化、监控和人工复核。

### E. 工程与团队

**Q31：测试做了什么？**  
A：当前 repo 88 passed、2 skipped、54 subtests；覆盖 frozen bundle、fixture 精确分数、外部测试、 specialist、router、calibration、system decision contract 和 artifact contract。模型集成测试默认 skip，显式开启后通过。

**Q32：跨平台分数一致吗？**  
A：Mac MPS 与 CPU 差 3.8e-8；Windows 上曾出现 real fixture 0.65483 vs 参考 0.65023（超 5e-4）。这是 processor/backbone 版本敏感性，不是分类错误；我们记录环境，下一步 pin revision 或分层容差。

**Q33：为什么 repo 里既有 CLI 又有 web lab？**  
A：CLI 是 frozen/served 契约；web lab 是团队本地评测工具（YR v0.1），不是本次 pre 的 live demo。pre 以 PPT 和离线结果为主，避免现场模型加载风险。

**Q34：团队怎么分工？**  
A：JT：frozen model、system kernel、集成；YR：评测 harness、web lab、展示；LJ：CLI、method、modern branch 复核；BK：ablation、五 seed、统计；JC：provenance、evaluation protocol、claim boundary。具体以 `docs/CONTRIBUTION_LOG.md` 为准。

**Q35：你们的方法和哪些论文/工作相关？**  
A：表征侧是 frozen linear probing（CLIP、DINOv2），和 UniversalFakeDetect 的“冻结 CLIP + 线性探针”思路同源；校准用 temperature scaling（Guo et al. 2017）；拒判/coverage–risk 用 selective prediction（Geifman & El-Yaniv 2017）；域路由/OOD 参考 Mahalanobis 和 kNN 距离（Lee et al. 2018; Sun et al. 2022）；benchmark 侧是 GenImage、CNNDetection、Synthbuster、CIFAKE、OpenFake。我们的贡献不是提出新 backbone，而是把这些方法组织成一个可审计、会拒判的系统。

**Q36：Synthbuster+ 的二次验证结果怎么样？**  
A：modern branch 把 AUROC 从 0.682 提到 0.809，FLUX.1-dev 0.491→0.868、Imagen 3 0.508→0.815、SD3 0.567→0.779、SDXL 0.832→0.903；但 TPR@1% 只从 0.1135 到 0.1412，fixed threshold 下 TPR 只有 1.31%。更关键的是 router 把 97.7% 判成 legacy，所以系统并没有吃到这个 ranking gain。这是“ranking 改善 ≠ 可部署”的直接证据，下一步是 target-domain routing/calibration。

---

## 6. 数字速查

| 指标 | 数值 | 口径 |
|---|---:|---|
| 冻结模型 in-domain AUROC | 0.9761 | WildFake W-SEEN，70/15/15 |
| 冻结模型 TPR@1% FPR | 0.6837 | 同上 |
| S5 五 seed AUROC | 0.9768 ± 0.0025 | native DINO mean |
| S6 五 seed AUROC | 0.9707 ± 0.0029 | canonical DINO mean |
| LOGO 26-generator macro | 0.9346 ± 0.0992 | **1 fold seed**；± 是跨 generator SD |
| GAN macro / diffusion macro | 0.842 / 0.963 | LOGO, seed 0 |
| LORSO LAION-5B | 0.5794 ± 0.0123 | 5 seeds |
| CIFAKE 20k full test | 0.5794 / 0.0265 | frozen fusion，未调参 |
| Synthbuster+ 2.8k | 0.6820 / 0.1135 | frozen fusion |
| Synthbuster+ secondary modern branch | 0.8085 / 0.1412 | modern CLIP；router 97.7% legacy |
| OpenFake 2025–26 legacy | 0.8467 / 0.3908 | frozen CLIP branch |
| CIFAKE 32px specialist | 0.9945 / 0.9022 | clean test，去重 378 |
| Modern branch core_test（5 seeds） | 0.9592 ± 0.0036 / 0.5836 ± 0.0339 | OpenFakeTiny，generator-disjoint |
| Modern branch Reddit（5 seeds） | 0.8234 ± 0.0077 / 0.3114 ± 0.0331 | external |
| Modern branch new families（5 seeds） | 0.9084 ± 0.0068 / 0.3667 ± 0.0346 | 66 fakes |
| Modern branch seed-0 artifact | 0.9632 / 0.6108 | production artifact used by system table |
| Modern branch on WildFake | 0.6550 / 0.1840 | legacy domain collapse |
| Router domain AUROC | 0.9985 | WildFake test vs OpenFake core_test |
| Router route accuracy | 97.46% | mixed held-out |
| Router abstain rate | 2.31% | ±1 logit band |
| System coverage | 98.6% / 94.6% / 97.0% / 100% | WildFake / OpenFake / Reddit / CIFAKE |
| System TPR@thr | 68.1% / 42.7% / 30.7% / 89.8% | same order |

---

## 7. 上台前必须统一的口径

- 不说“彻底解决 AI 图像检测”或“通用检测器”。
- 不说 `model_score` 是校准概率；只有 `calibrated_probability` 是，且仅域内。
- 不说 LOGO 是 5 seeds；是 **1 个 fold seed**，± 是跨 generator SD。
- 不把 modern branch 的 0.959（或 seed-0 0.963）和 legacy 的 0.976 当成同一协议直接比较。
- 不说 router 是通用 OOD detector；它是 supervised domain fingerprint。
- 不说系统已经生产部署；它是 functional kernel v1。
- 不把 CIFAKE 0.995 说成 zero-shot；它用了官方 train labels。
- 不说历史 GenImage 全流程已复现；部分 provenance 是 UNVERIFIED。
- 被问到弱点时，先讲协议、失败边界和下一步，不要用平均值掩盖。

---

## 8. 分工口径（按实际贡献）

| 成员 | 主要贡献 |
|---|---|
| Jintong Zhang（JT） | Frozen model、external tests、modern branch、system kernel、repo 集成 |
| Yiran Zong（YR） | 评测 harness、Detection Lab、展示脚本与视觉 |
| Jinzhang Li（LJ） | 单图 CLI、method 稿、modern branch 复核 |
| Bingkun Zhang（BK） | Ablation、五 seed 统计、图表 |
| Jiacheng Bao（JC） | Provenance、evaluation protocol、数据/claim audit |

若老师追问每位成员的贡献，按实际操作回答，并以 `docs/CONTRIBUTION_LOG.md` 为准。

---

## 9. 彩排清单

- [ ] 两次完整计时：目标 9:30–9:40。
- [ ] 确认 deck 是 v5（13 页），并导出 PDF 备份。
- [ ] 检查第 9/11 页数字与 `docs/FINAL_RESULTS.md` 一致。
- [ ] 确认没有“5 seeds LOGO”“universal”“production”这类口径。
- [ ] 准备 3 个可能被追问的数字：CIFAKE 0.579 vs 0.995、modern 0.959/0.963 vs legacy 0.976、router 0.9985 的含义。
- [ ] 离线备份：PPTX + PDF + 关键结果截图；不依赖现场网络/模型。
- [ ] 讲者顺序与翻页手势；每页只讲一个 decision。
