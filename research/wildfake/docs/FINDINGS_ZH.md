# 中文结论：从“机制筛选”走到真实边界

## 一句话

多生成器训练是真有效的数据机制，主要覆盖扩散模型；它没有解决高质量
GAN 人脸，也没有解决真实网络图片的分布漂移。低层物理、单类真实流形和
频谱残差这三条路线都没有通过源域/内容控制。局部 DINO patch 只在三 GAN
子集上是中等强度的人脸补充信号；全量 26 生成器上没有保持。匹配真实源
并把未见生成器与留出 condition 合在一起时，mean+CLIP 融合可到 0.946，
但 source-only 控制仍有 0.766，且外部数据上明显退化，所以这仍不是
可以宣称“解决”的机制；零样本语义路由的 0.881 也仍是六生成器 pilot。
独立 StyleGAN3 包内部训练能到 .993，但 WildFake 训练后迁过去只有 .708，
再次说明包内高分不等于跨包泛化；低范数 token 的全量结果也没有超过普通
mean/CLIP，局部 pilot 不能升格。

## 这轮新增的证据

- **干净的八生成器外部集**：留出 SD1.4 从 BigGAN-only 的 0.637 提到
  **0.966**；SD1.5 0.644→0.957，Wukong 0.612→0.929，MidJourney
  0.476→0.909，GLIDE 0.867→0.979。等样本量控制仍然通过，PNG/JPEG
  两个容器和跨容器测试也通过。五个种子配对检验全部正向；ADM 是例外
  （增益 −0.014，0/5 seed 正向）。
- **OpenFakeTiny 全量**：2,500 训练 / 1,250 测试，pooled AUROC
  **0.9585 ± 0.0048**。但 543 个“训练中见过的家族的新版本”是 0.965，
  只有 66 个真正的新家族样本是 **0.904**。
- **WildFake 26 个生成器留一**：宏平均 **0.9346 ± 0.0992**。扩散模型
  组 0.963，GAN 组只有 **0.842**；StyleGAN **0.532**、StarGAN
  **0.685**，基本等于随机。1,000 次分层 bootstrap 的 StyleGAN 95% CI 是
  **[0.478, 0.582]**，包含 0.5；StarGAN 是 **[0.638, 0.726]**。
- **真实网络压力测试**：OpenFake Reddit 子集 AUROC **0.824**；按
  core 真实图的 1% FPR 定阈值，Reddit 真实图误报率升到 **4.52%**，
  AI 图召回只有 **44.1%**。
- **局部 patch token 的中等正向 lead**：严格按 group×condition 划分
  真实图后，固定 FFHQ 的三 GAN 留一中，StyleGAN 从 CLIP 的 0.623 提到
  patch 的 **0.762（线性）/0.776（RF）**；StarGAN 从 0.647 提到
  **0.865（线性）**。后期融合并不比 patch 单独更好。
- **零样本内容路由**：CLIP 的 human/animal face、object、scene 语义做
  router，6 生成器混合留一从 patch 0.856 / CLIP 0.784 提到
  **0.881**（gated linear）；这是无泄漏版本，之前 0.910 已撤回。

## 2026-10-19：全量 30k 复验与更正

先修正一个实现错误：原 patch 提取把 `tn[:, :-1] * tn[:, 1:]` 误当成
空间横向相邻，实际是在比较每个 token 的特征维前后两段；这使
`adj_h_mean/adj_h_std` 两个列的含义错误。现在改为 reshape 成 16×16
网格后取横向邻居，并用单独的 GPU job 重算了 30k 全量邻接统计。
在 3,220 张本地 token 子集上，修正后 StyleGAN 线性结果从 .762 变为
**.797**；StarGAN 基本不变（.860）。这说明修正很重要，但不是万能增益。

全量 30,000 行的正确结果（5 个 group×condition 切分，真实图训练/测试
不重叠）：

- **29 维 patch 线性 LOGO**：macro **.841**，GAN **.777**，
  StyleGAN **.650**，StarGAN **.538**；CLIP+DINO 同一协议是 macro
  **.935**、GAN **.838**、StyleGAN **.535**、StarGAN **.669**。
  patch 的局部 lead 没有扩展到全量，也没有救回 StarGAN。
- **DINO mean-token 与融合**：DINO mean LOGO macro **.930**、GAN
  **.860**；CLIP 为 .935/.838；50:50 late fusion 为 **.951/.871**。
  如果只把测试负样本限制为最近匹配真实源（训练仍含全部真实源），
  patch/mean/CLIP/fusion 分别是 **.703/.880/.904/.926**；如果训练也
  只用匹配真实源，则是 **.776/.902/.935/.941**。但用“真实源分类器”
  替代真假分类器时，全部 26 个生成器上的 source-only 控制 macro 仍为
  **.734**；
  StyleGAN、StarGAN 的 source control 是 .66/.48，fusion 是 .80/.66。
  因此这是有内容的正向信号，不是完全干净的生成过程证据。
  （`nearest_real_source` 只是训练集上的内容匹配启发式；DF-GAN 的
  AFHQ 动物内容在 CLIP 质心空间会吸附到 ImageNet，所以 DF-GAN 的
  matched 数字仍只作诊断，不算干净证据。）
- **单体条件控制**：保留同一个生成器、留出一个 transform condition，
  StyleGAN/FFHQ patch/mean/CLIP/fusion 为 .852/.944/.944/.960；
  StarGAN/CelebA-HQ 为 .94/1.0/1.0/1.0。它说明信号能穿过模糊、
  JPEG、缩放等容器变换，但这是同生成器内插，不是跨生成器泛化。
- **全量同源跨 GAN**：StyleGAN/FFHQ→StarGAN/CelebA-HQ 的 patch、
  DINO mean、CLIP 为 **.868/.901/.758**；反向为 **.779/.694/.587**。
  只用 FFHQ/CelebA-HQ 真实图训练的来源分类器在同一测试上只有
  .43–.64（不同探针），所以这条人脸迁移不能简单归因于真实源分类器。
  它仍然是单向、非普遍的人脸线索，GigaGAN 等其他 GAN 不能靠它救回。
- **未见生成器 + 留出 condition**：每个 heldout 生成器只保留其匹配真实源，
  训练其他所有 fake 生成器，并把当前 condition 从训练中移除；测试
  heldout fake 对 matched real。3 seeds 下 mean/CLIP/fusion 的 macro 为
  **.907/.938/.946**（GAN .851/.875/.892）；StyleGAN .801/.717/.793，
  StarGAN .556/.731/.668。这个比普通 matched-source 更强，但 source-only
  CLIP 控制仍有 **.766**，不能宣布已经分离内容与生成物。
- **外部迁移**：把 WildFake 上训练好的探针直接用于 OpenFakeTiny 的
  16 个现代生成器，patch/DINO mean/CLIP/CLIP+mean 为
  **.691/.774/.823/.846**；Reddit 只有 **.599**。用于 GenImage 的
  两个 shard，ADM/GLIDE 的 CLIP 是 **.885/.872**，DINO mean 是
  **.633/.661**，patch 是 **.659/.432**，融合是 .794/.802。
  所以能跨数据迁移的主要是 CLIP；“mean 融合”的 WildFake 增益明显依赖
  数据源/内容，不是通用机制。
- **独立 StyleGAN3 人脸包（20,000 张：10k 真 + 10k 假）**：
  WildFake-trained CLIP / DINO mean / fusion 只有 **.669/.686/.708**；
  但同一 StyleGAN3 包内部随机切分训练则达到 **.993/.973/.993**。
  这是一个很清楚的外部泛化失败：在包内几乎完美不等于跨包有效，
  也不能把 WildFake 的 mean 融合当成 StyleGAN 通用指纹。
- **低范数 token mean pilot**：在本地 3,220 张 11 组数据上，取每张图
  DINO token 中范数最低的 32 个后取均值，11 组 LOGO macro 为 **.880**
  （mean .889、CLIP .794）；StyleGAN .704、StarGAN .811。用它迁移到独立
  StyleGAN3 包得到 **.849**，高于 mean .759 和 CLIP .761；FFHQ/CelebA-HQ
  real-only source control 只有 .59/.38。这个低范数 token 方向值得做全量
  30k 复验，但当前仍是 pilot，不能直接宣称新通用机制。
  另外，单独 `token_norm_mean` 迁移到 OpenFake 现代扩散测试只有
  **.497**；在 GenImage 200 真/200 假样本上 low32 只有
  **.376**（ADM .433、GLIDE .319），所以这条线索仍明确是 GAN/人脸侧，
  不是通用扩散检测器。独立 ProGAN 200 真/200 假样本上 low32 为
  **.884**，mean 为 .936：它能跨一部分 GAN，但不优于 mean。
- **全量 low-token 结果（5 seeds）**：low8/16/32 的 all-real macro 为
  **.902/.907/.911**，matched 为 **.829/.838/.846**；同协议 uniform mean
  是 **.930/.880**，CLIP 是 **.935/.904**。low32 的 StyleGAN/StarGAN 为
  .707/.581，mean 为 .730/.597，CLIP 为 .535/.669。低范数 token 选择在
  全量没有超过 mean/CLIP，局部 pilot 的 `.849` 外部优势不能作为主结论；
  该机制降级为“GAN 外部样本的辅助诊断”。
- **特征消融**：只用 `token_norm_mean` 的全量 LOGO 是 .799 macro，
  top-4 局部统计 .799，去掉整个相似度块后 .819，完整 29 维 .841。
  token norm 是解释性较强的单特征，但本身仍不是 GAN 通用检测器。
- **3,220 张 canonical 对照**：native mean 在 StyleGAN/StarGAN/DF-GAN
  上是 .686/.919/.989；统一到 128×128 + JPEG90 后是
  **.667/.880/.961**，CLIP 是 .623/.647/.802。mean 信号对容器变换有
  约 .02–.04 的损失，但没有消失；全量 canonical 缓存仍在运行。
- **全量 30k native vs canonical mean（5 seeds）**：native mean
  all-real/matched 为 **.930/.880**，canonical mean 为
  **.913/.838**；native fusion 为 .951/.926，canonical fusion 为
  **.943/.908**。容器化造成约 .013–.038 的下降，但没有把信号抹掉；
  这排除了“mean 结果完全是原生分辨率/JPEG 管道造成的”这一解释。
  在 canonical 空间中，matched fusion 仍为 .908，而 real-only source
  control 为 .745，说明源域混杂没有被 canonicalization 消除。

## 结果总表

| 机制 / 数据 | 关键数字 | 状态 |
|---|---:|---|
| 物理一致性（PCP） | ADM 0.499 / GLIDE 0.870 | 通用失败，GLIDE 诊断 |
| 投影几何 | ADM 0.511 / GLIDE 0.564 | 线密度和分片效应主导 |
| 主动变换响应 | canonical 后 ADM 0.652 / GLIDE 0.994 | 原生 0.859 是容器假象 |
| 深度、相位、颜色、语义 patch、响应算子 | ADM 约 0.51–0.71 | 都没有稳定超过 CLIP |
| 端到端 ResNet18 | ADM 0.648（800/片）/ GLIDE 0.846 | ADM 小样本高分未复现 |
| shard 审计 | 真实图分辨 shard AUROC 0.998–1.000 | 原始分片是强混杂变量 |
| 合并后随机 re-shard | ADM 0.877 / GLIDE 0.866 | 去掉原始批次切分后信号恢复 |
| Kaggle 八生成器（干净外部集） | SD1.4 +0.329 [0.297,0.360]；SD1.5 +0.313；MJ +0.434；GLIDE +0.113；ADM −0.014 | **六类正向、ADM 例外** |
| OpenFake 全量 | pooled 0.9585；seen-family 0.965；new-family 0.904 | 正向但受家族/来源限制 |
| OpenFake Reddit | AUROC 0.824；4.52% 真实 FPR；44.1% 召回 | 真实网络分布明显退化 |
| 真实流形单类检测 | Mahalanobis 0.403 / kNN 0.428 / IsolationForest 0.446 | **失败** |
| 频谱/噪声残差（28 维） | OpenFake 0.650/0.669；WildFake LOGO 0.749 | 弱，不能解决 GAN |
| 频谱 + CLIP+DINO | OpenFake 0.9252→0.9258；WildFake 0.9346→0.9363 | 增益极小；StyleGAN 0.532→0.536 |
| WildFake 26 生成器 LOGO | 宏平均 0.9346；扩散 0.963；GAN 0.842 | **清晰边界结果** |
| WildFake 严格留一真实源（更正） | 5-seed AUROC 0.579–0.942；ImageNet 0.758 | 旧 0.967–0.986 因留出真实源泄漏而撤回 |
| CLIP/DINO 分歧分流 | 50% 覆盖时 TPR@1% FPR 0.72–0.79；全量 0.44–0.55 | 可做人审分流，不能修复 GAN |
| 表示消融（LOGO） | CLIP 0.924 / DINO 0.861 / 拼接 0.935；GAN 0.812/0.777/0.842 | 换编码器也不解决 GAN |
| Few-shot 覆盖 | DF-GAN 2 张 0.962；StarGAN 20 张 0.941；StyleGAN 400 张 0.819（base 0.532） | 多数 GAN 少量标注可覆盖，StyleGAN 例外 |
| 局部 DINO patch | 3-GAN 子集 StyleGAN 0.762/0.776、StarGAN 0.865；**全量 30k** 修正后 macro .841、GAN .777、StyleGAN .650、StarGAN .538 | **局部 lead，全量不成立为通用机制** |
| 匹配源 + 未见生成器 + 留出 condition | mean/CLIP/fusion macro **.907/.938/.946**；GAN .851/.875/.892 | **强内容匹配线索**；source-only CLIP 仍 .766 |
| 混合 6 生成器 + 零样本路由 | patch 0.856；CLIP 0.784；**CLIP 语义 gate 0.881** | 人脸走 patch、物体走 CLIP，小幅整体提升 |
| OpenFake patch 跨检查 | patch 0.732 / mean 0.877 / CLIP 0.925；patch+CLIP 0.925 | 现代扩散上无增量，确认 GAN 人脸专用 |
| StyleGAN→StarGAN patch 迁移 | patch 0.867；patch+mean **0.940**；CLIP 0.638 | 同真实源、跨 GAN 的共享人脸线索 |
| StyleGAN→OpenFake | patch 0.511；mean 0.544；patch+mean 0.468 | 完全不能迁移到现代扩散 |
| Reddit 目标域校准 | isotonic ECE .254→**.051**；AUROC .812→.799；FPR 4.2%→7.5% | 修置信度，不修排序/尾部 |
| Patch canonical 128/JPEG90 | StyleGAN .730/.766；StarGAN .820；混合 gate .854 | 容器变换后仍成立，但损失约 .03–.05 |
| GenImage patch（ADM/GLIDE） | DINO patch pooled .623/.641；mean .695/.806；CLIP patch .515/.599 | 对扩散无效，CLIP 为 .829/.905 |
| DINOv2-base patch | StyleGAN .837；混合 patch .913；canonical .810/.896；OpenFake .813；GenImage .697/.670 | 容量增强 GAN 人脸，不是扩散机制 |
| 独立 StyleGAN3 20k | WildFake-trained CLIP/mean/fusion .669/.686/.708；StyleGAN3 内部 .993/.973/.993 | **包内近满分，跨包明显失败** |
| 低范数 DINO token mean | 本地 .880、StyleGAN3 .849；**全量 low32 .911 / matched .846**，低于 mean/CLIP | **降级为 GAN 辅助诊断** |

## 关键发现

### 1. 多生成器多样性是真的，但只覆盖了一部分生成范式

以前“多生成器无效”的结论来自 shard 1→2。那个分片本身可以用真实图
以 0.998–1.000 AUROC 识别，训练和测试根本不在一个数据分布里。换成
打包干净的 Kaggle 八生成器集合后，留一生成器的提升非常大，而且不是
训练量造成的：固定 1,680 个 fake，SD1.4 仍然从 BigGAN-only 的 0.742
升到 0.914（加一个生成器）和 0.964（加七个）。

但 WildFake 说明它不是万能律。26 个生成器里，扩散模型平均 0.963，
GAN 平均只有 0.842。多样性买来的是“见过更多扩散实现”，不是“理解
所有生成过程”。

### 2. 高质 GAN 人脸是当前最硬的缺口

StyleGAN 留出 AUROC 0.532（95% CI 0.478–0.582），StarGAN 0.685
（0.638–0.726）。按验证集真实图定 1% FPR 阈值，StyleGAN 召回只有
**1.8%**，StarGAN **2.7%**。这不是阈值没调好，是排序本身失效：
CLIP+DINO 看到的人脸语义和真实 FFHQ/CelebA-HQ 几乎一样。

邻域诊断更直接：StyleGAN 的最近真实源是 **FFHQ**，StarGAN 是
**CelebA-HQ**，DF-GAN 是 **AFHQ**；只用真实图训练的来源分类器准确率
有 **0.932**。GAN 人脸不是“离所有真实图都远”，而是贴在同源真实人脸
上，所以依赖来源/内容差异的检测器在这里没有信号。

内容匹配的单 GAN 迁移矩阵也没有给出共享伪影：同域对角线 0.969–1.000，
但 StyleGAN→GigaGAN 只有 0.362，StarGAN→GigaGAN 0.262，
BigGAN→StyleGAN 0.422。只有 BigGAN/GALIP/GigaGAN 这几个 ImageNet GAN
之间能到 0.80–0.96。跨 GAN 学到的是生成器特定的语义/风格方向，不是
通用 GAN 指纹。

Few-shot 覆盖曲线进一步区分了“缺数据”和“本身难”：DF-GAN 只要 2 张
标注就 0.962，StarGAN 10 张 0.854、20 张 0.941；但 StyleGAN 给到
100 张只有 0.723，400 张也只有 0.819（base 0.532）。大多数 GAN 可以
靠少量新样本覆盖，StyleGAN 需要几百张且仍未必到 0.9。

### 3. 局部 patch token 是中等强度的人脸 GAN 补充信号

我用 DINOv2 的 256 个 patch token 构造了 29 个局部统计量：token 范数、
协方差特征值/有效秩、token 间余弦相似度分布、相邻 token 平滑度、
CLS-token 相似度等。严格按 group×condition 划分 train/val/test，
真实图在训练和测试中不重叠，重复 5 个划分后：

- StyleGAN：CLIP 0.623，patch 线性 **0.762 [0.707, 0.817]**，patch RF **0.776**；
- StarGAN：CLIP 0.647，patch 线性 **0.865 [0.795, 0.936]**，patch RF 0.709；
- DF-GAN：CLIP 0.802，patch **0.924/0.897**，但 AFHQ 动物内容与真实源
  高度重合，这个数不能当作纯生成痕迹；
- 后期融合并不比 patch 单独更好（StyleGAN 融合 0.743/0.743）。

这里必须更正：早先的 0.777、0.885、0.910 把同一批真实图同时用于训练和
测试，数字被抬高，已经撤回。0.941 的 RF 单次结果同样是泄漏造成的。

控制仍然支持 StyleGAN 这条：RF 真实-真实源分类器在 StyleGAN 上只有
0.458–0.600；同一批 StyleGAN fake 换真实源（FFHQ↔CelebA-HQ）仍有
0.797–0.935——这只能说明它不依赖 FFHQ 真实图，不证明新 fake 泛化；
留一变换条件平均 0.813。最强差异是 StyleGAN 的 token 范数更低、
协方差更各向异性、有效秩更低——局部 token 结构更“塌缩”。

低层统计也没有解释它：亮度/对比度/饱和度/拉普拉斯/梯度能量单独只有
**0.441**，patch 0.743，拼起来反而 0.725；token norm 与亮度、对比度的
相关性分别只有 0.067、−0.143。所以这不是简单的亮度/锐度代理。

而且 token norm 本身就是可解释的单特征：不做任何训练，`−token_norm_mean`
在 StyleGAN/FFHQ 上就有 **0.707**；完整的 29 维探针是 0.762。StyleGAN
的 DINO patch 激活整体更低范数、更各向异性。

换成 DINOv2-base（86M）后，StyleGAN 升到 **0.837**，混合 6 生成器
patch 升到 **0.913**，canonical 仍有 0.810/0.896；但 OpenFake 仍只有
0.813（CLIP 0.925），GenImage pooled 只有 0.697/0.670。容量是真实
杠杆，但仍只增强 GAN 人脸。Canonical 跨 GAN 的 StyleGAN→StarGAN 是
0.688/0.738，反向 0.646；真实-真实源控制 0.417–0.462，说明不是源域，
但更偏 StyleGAN 专用。

容器控制也做了：把所有图统一到 128×128 + JPEG90 后，StyleGAN 仍有
**0.730 线性 / 0.766 RF**，StarGAN 0.820，混合 6 生成器 gate 0.854。
信号没有消失，但比原生输入低约 0.03–0.05；它不是只靠原生分辨率。
跨 GAN 迁移也保留了：canonical 下 StyleGAN→StarGAN 固定 FFHQ 为
0.823，换 CelebA-HQ 真实源为 0.762；反向 StarGAN→StyleGAN 为
0.718/0.707。

对象域的 patch 迁移看似也很强（BigGAN→VQGAN 0.978），但
BigGAN/ImageNet 训练的探针在 ImageNet vs church/CelebA-HQ/AFHQ
真实图上能到 0.81–0.995，说明它强烈编码内容/源域。所以对象域迁移
只算诊断，不计入干净的 GAN 证据。

GenImage 的独立验证则是明确负面：patch 在同 shard 测 ADM/GLIDE 只有
0.46–0.66 / 0.58–0.80，合并随机 re-shard 也只有 **0.623 / 0.641**；
同协议 CLIP 是 0.829 / 0.905。换成 DINO mean token 也只有 **0.695 /
0.806；CLIP 7×7 patch 更低，pooled 只有 **0.515 / 0.599**。不是统计量
选错，而是这些冻结表示本身不够。

扩到 6 个生成器（再加 BigGAN/VQGAN/VQVAE）的无泄漏结果是：patch
0.856、CLIP 0.784、零样本 CLIP 语义 gate **0.881**。gate 能让 StyleGAN
从 0.605 到 0.785、DF-GAN 从 0.524 到 0.964，同时基本保住 BigGAN/VQ；
但 StarGAN 仍略低于 CLIP。它是实用的 mixture-of-experts pilot，不是
已经解决的通用机制。

OpenFake 的现代扩散数据进一步确认了专用性：patch 0.732、DINO mean
0.877、CLIP 0.925，patch+CLIP 仍然是 0.925。patch 对现代扩散没有增量，
单特征 `−token_norm_mean` 也只有 0.503（接近随机）。所以它不是通用
检测器，只是一条人脸 GAN 的补充线索。

无泄漏的跨 GAN 矩阵还给了一个更强的正向结果：用 StyleGAN/FFHQ 训练，
直接测 StarGAN/FFHQ，patch 0.867、patch+mean **0.940**，而 CLIP 只有
0.638；反向 StarGAN→StyleGAN 是 0.757/0.696，CLIP 0.585。两者都是
人脸、同一真实源，所以这条迁移不是源域重叠。DF-GAN→0.993 仍然被
AFHQ 动物内容混杂：真实-真实 FFHQ vs AFHQ 分类器在同一个 DF/AFHQ
测试上只有 0.041（方向相反），说明 DF 假脸被放到“人类/FFHQ”一侧，
不能算干净证据，已剔除。

更实用的版本是换到 StarGAN 的原生真实源：StyleGAN/FFHQ → StarGAN/
CelebA-HQ 仍有 patch 0.788、patch+mean **0.897**；虽然比固定 FFHQ 的
0.940 低，但说明这条迁移不只依赖 FFHQ 配对。

真实-真实源控制也过了：StyleGAN/FFHQ 训练出的分类器在 FFHQ vs
CelebA-HQ 两个真实人脸源上只有 patch **0.475**、patch+mean 0.514、
CLIP 0.520，所以 StyleGAN→StarGAN 不是源域分类器。

反过来，把 StyleGAN/FFHQ 训练的 patch 检测器直接测 OpenFake 现代扩散，
只有 0.511（mean 0.544，patch+mean 0.468），等于/低于随机。所以这条
线索是 GAN 人脸专用，不是通用生成图检测。

这条缺口会被 pooled 数字掩盖。WildFake 的总体 0.935 主要由扩散模型
和容易的 GAN 拉高；如果实际场景是 AI 人脸，系统可能近乎完全失效。

### 4. “无假样本”和“低层频谱”都没有成立

只用真实图拟合 Mahalanobis、kNN、IsolationForest，在 OpenFake 上分别
是 0.403、0.428、0.446，低于随机；监督探针是 0.963。现代生成图可以
比 ImageNet/DOCCI 真实图更靠近 LAION/Pexels 的真实流形，所以“假图在
真实流形之外”这个前提不成立。

28 维频谱/噪声残差特征单独只有 0.65，新家族 0.60；拼到 CLIP+DINO
上只加 0.0006。更关键的是，它对“真实来源分类”（LAION/Pexels vs
ImageNet/DOCCI）有 0.804，说明它主要是在认数据源。残差自相关是最强的
一组，但也只有 0.659。

WildFake 全量 30k 的光谱结果同样没有救 GAN：单独 LOGO 0.749，拼到
CLIP+DINO 上 0.9346→0.9363；StyleGAN 只从 0.532 到 0.536，仍然等于
随机。StarGAN 有一点提升（0.685→0.718），但整体增量太小，不能算机制
突破。

在 OpenFake Reddit 上做目标域校准时，isotonic 把 ECE 从 0.254 压到
**0.051**，但 AUROC 从 0.812 掉到 0.799，1% 校准阈值下的真实 FPR
反而从 4.2% 升到 **7.5%**；温度缩放几乎不改善 ECE。目标域校准能修
置信度，修不了排序和尾部误报。

### 5. 两个探针的分歧可以做人审分流

CLIP 和 DINO 分开训练后，用两者预测概率的差作为“我可能不认识”的信号。
它与生成器难度高度相关（Spearman −0.86 到 −0.91），错误检测 AUROC
0.78–0.81。只保留分歧最低的 50% 样本，在匹配 1% FPR 下召回从
0.44–0.55 提到 **0.72–0.79**，AUROC 到 0.983–0.989。

但被保留下来的 StyleGAN 样本错误率仍有 77–83%，StarGAN 53–68%。
所以它是“把难例送人审”的分流器，不是 GAN 检测器，也不能拿来宣称
解决了盲区。

## 控制实验

- shard 可辨识性：真实图特征分辨 shard，AUROC 0.998–1.000；
- 合并后随机 re-shard：ADM 0.877 / GLIDE 0.866，确认旧失败是批次协议；
- PNG vs JPEG96、跨容器：多生成器增益都保留；
- 等样本量：固定 1,680 个 fake，排除“只是数据更多”；
- 真实图对真实图：约 0.49–0.50；标签打乱约 0.49–0.50；
- 内容/线密度/纹理/颜色/随机邻域等旧控制均已跑过；
- 单类检测：只用真实图训练，和同轮监督探针对比；
- 频谱：PNG 与 JPEG90 两版、真实来源分类、特征组消融、随机森林；
- WildFake 阈值：只用验证集真实图定 99% 分位，再在留出真实源上测 FPR，
  避免“用测试集自己定阈值”的自洽陷阱。

## 当前边界

- WildFake 每个留出生成器只有 112 张测试 fake，单个生成器的 AUROC 有
  采样噪声；但 StyleGAN 0.532 和 StarGAN 0.685 离 0.9 很远，方向明确。
- OpenFake 真正的新家族只有 66 张，0.904 的置信区间较宽。
- 频谱实验在 OpenFake 上只有 1,250 张训练图；WildFake 全量频谱正在
  Kaggle 上提取，用来做 FFHQ vs StyleGAN 的内容匹配检验。
- 还没有做 diffusion inversion / score residual；这是下一步真正不同的
  测量装置。

## 下一步

1. **把局部 patch 融合扩到 26 生成器**：目前 3 个 GAN 的结果是正向 lead；
   下一步补 VQGAN/VQVAE/ImageNet GAN 和更多 SD 模型，确认它是否只是
   人脸 GAN 特例。
2. **Diffusion inversion / score residual**：用真实图训练的扩散先验，
   看生成图的反演轨迹和重建残差是否不自洽。这是和“再换一个分类头”
   本质不同的路线。
3. **真实网络 OOD 校准**：Reddit 上 1% 名义阈值变成 4.5% 真实误报，
   部署前必须有目标域校准集。
4. **平衡 benchmark**：GAN、扩散、自回归、视频生成器按样本量平衡，
   真实图做来源匹配。否则 pooled 数字会被最容易的家族主导。

## 正在跑的验证

- `uncharted-wildfake-spectral`：已完成，结论是“频谱不解决 GAN”；
- `uncharted-wildfake-diffusion-residual`：SD2.1 UNet 在多个噪声级上的
  先验残差，约 1,300 张分层子集，目前在队列中。

下一步要看扩散先验残差是否能成为一个独立信号；如果不能，GAN 盲区
需要转向局部 patch 表示或内容配对数据。

## 新颖性判断

PatchHead（arXiv:2608.09223）已经用 DINO patch token + 学习式空间头，
在 9 个跨数据集 benchmark 上报告 94.6% 平均 balanced accuracy；DINO-Detect
（arXiv:2511.12511）用 DINOv3 做运动模糊鲁棒检测。所以“patch token 检测”
本身不是我们的新意，我们的 29 维统计也不能宣称 SOTA。

我也试了一个小 attention pooling head：在 840 张训练样本上，它把
验证集做到 1.0，但 3 GAN 留一 StyleGAN 只有 .646、StarGAN .803，
低于手工统计的 .762/.865；StyleGAN→StarGAN .854，也低于 patch+mean
的 .940。这进一步说明 PatchHead 的优势来自大规模训练/LoRA，不是随便
换个可学习头就能复现。

目前能站住的差异点是：在**内容/源域严格匹配**下定位 GAN 盲区；
证明 token norm/各向异性对 StyleGAN 有独立信号（0.762–0.776 vs
CLIP 0.623）；以及零样本语义路由把 patch 与 CLIP 组合到 6 生成器
0.881 macro。要冲主会，必须和 PatchHead 在同一套 26 生成器、
GAN-balanced 协议上正面比较。

详细证据见 [SYNTHESIS.md](/Users/zhangjintong/HKUST/HKUST-CV/Uncharted/SYNTHESIS.md)、
[MECHANISM_REGISTRY.md](/Users/zhangjintong/HKUST/HKUST-CV/Uncharted/MECHANISM_REGISTRY.md)、
[LOGBOOK.md](/Users/zhangjintong/HKUST/HKUST-CV/Uncharted/LOGBOOK.md) 和 `results/`。
