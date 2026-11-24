# Team 17 — Pre Run of Show（v5）

**Deck**：`presentation/out/CV_AI_Image_Detection_Talk_v5.pptx`（13 页）  
**Backup**：`presentation/out/CV_AI_Image_Detection_Talk_v5.pdf`  
**Date**：2026-11-27（周五）；课程时段/组序以课程通知为准（旧信息：15 组中第 6 组，约 19:50–20:00）  
**Constraint**：10 分钟硬时限；不现场跑模型，以 PPT + 离线结果为主。

---

## 1. 时间轴（总 9:40，留 20 秒缓冲）

| 时间 | 讲者 | 页面 | 结束时要落在哪一句 |
|---|---|---|---|
| 0:00–1:50 | Jintong | 1–3 | “所以先改评测，再改模型。” |
| 1:50–3:40 | Yiran | 4–6 | “两个边界：32px 和现代生成器覆盖。” |
| 3:40–5:35 | Jinzhang | 7–9 | “现代分支在旧域会崩，所以只能路由。” |
| 5:35–7:35 | Bingkun | 10–11 | “每个域有证据、有 route、或者明确拒判。” |
| 7:35–9:40 | Jiacheng | 12–13 | “知道自己的域，并且敢说‘我不知道’。” |

**Checkpoint**：3:40 / 5:35 / 7:35 / 9:40。每个 checkpoint 只看计时器，不回头补内容。

---

## 2. 逐页提示（只写“说什么”和“不要说什么”）

### 1–3｜Jintong
- 1：标题；一句“不是再训练分类器，是决策系统”。
- 2：AI / REAL / ABSTAIN；三个问题：哪个域、多确定、什么证据。
- 3：四类 confound；关键数字：GLIDE 0.999→0.920、ADM 0.657→0.855、CLIP 0.913→0.407、shard ±0.07 vs seed ±0.01。
- **不要**在第 3 页展开实验细节；一句“benchmark 是模型的一部分”就够。

### 4–6｜Yiran
- 4：评测契约；强调“这是后面所有数字可信的前提”。
- 5：冻结基线 0.9761 / 0.6837；两个 backbone 冻结，只训练 probe。
- 6：CIFAKE 0.579/2.65%、Synthbuster 0.682/11.35%、OpenFake 0.847/39.08%、FLUX paired win 50%、分数饱和。
- **口径**：OpenFake 行是 frozen CLIP branch；CIFAKE/Synthbuster 是完整 fusion。
- **不要**说“模型坏了”；说“domain coverage 失败”。

### 7–9｜Jinzhang
- 7：32px 控制 BigGAN 0.937→0.554、ADM 0.719→0.492、GLIDE 0.896→0.413。
- 8：specialist 0.584→0.995、TPR 2.7%→90.2%、378 重复；路由规则 ≤32。
- 9：2.5k modern，5-seed 0.847→0.959；Reddit 0.638→0.823；新 family 0.908；旧 WildFake 0.655。
- **口径**：0.959 是 5-seed 均值；seed-0 artifact 0.963。0.995 是 clean test、用了 train labels。
- **不要**说 modern branch 解决所有现代生成器。

### 10–11｜Bingkun
- 10：router 0.9985、route accuracy 97.46%、abstain 2.31%；±1 logit band。
- 10 末：Synthbuster 二次检查 97.7% 仍走 legacy，虽 modern ranking 0.682→0.809——router 不是通用 OOD。
- 11：系统表 0.976 / 0.963 / 0.831 / 0.995；coverage 98.6/94.6/97.0/100。
- **口径**：0.963 是 seed-0 artifact；5-seed mean 0.959 ± 0.004；coverage 不是 100%。
- **不要**说“universal router”。

### 12–13｜Jiacheng
- 12：五条教训；每条 10–12 秒；最后一句“负结果是设计输入”。
- 13：Built / Evidence / Next；结束句“知道自己的域，并且敢说‘我不知道’”。
- **Next**：target-domain routing/calibration、human review、service layer。
- **不要**在结尾承诺“上线级服务已经完成”；说 functional kernel v1。

---

## 3. 超时/落后时的删减（只由 Jintong 决定）

1. 第 5 页只留 0.9761/0.6837，不解释两个 probe。
2. 第 7 页只留 BigGAN 0.937→0.554。
3. 第 10 页只留 0.9985/2.31%，不念 route 分布。
4. 第 12 页合并成三条：benchmark、domain coverage、routing/calibration。
5. 不删第 9 页（modern 主线）和第 11 页（系统结果）。

---

## 4. Q&A 路由

| 问题类型 | 先答 | 补充 |
|---|---|---|
| benchmark / 协议 / 统计 | Yiran | Jiacheng |
| CLIP/DINO/融合/阈值/校准 | Jintong | Jinzhang |
| modern branch / 路由 / Synthbuster | Jinzhang | Bingkun |
| ablation / 五 seed / S5/S6 | Bingkun | Jintong |
| provenance / 数据 / claim | Jiacheng | Yiran |
| 部署 / 伦理 / 下一步 | Jintong | Jiacheng |

**统一口径**：LOGO 1 个 fold seed；modern 5-seed；system artifact seed 0；router 是两域指纹；不是生产部署。

---

## 5. 技术检查（上台前 30 分钟）

- [ ] PPTX 是 v5，13 页；PDF 备份在桌面/手机。
- [ ] 投影 16:9；如果比例不对，直接放 PDF。
- [ ] 翻页器/激光笔电池；计时器 9:40。
- [ ] 第 9/11 页数字最后核对一次：0.959/0.584 vs 0.963/0.611；0.831/0.349；0.995/0.902。
- [ ] 不依赖网络/模型；不现场跑 demo。
- [ ] 每人只带自己的 cue card；完整讲稿 PDF 放讲台备用。

---

## 6. 一句话收束

> 我们不是“做了一个 0.99 的检测器”，而是发现 0.99 在真实世界不成立，于是把系统改成知道自己的域、能校准、会拒判；pre 之后继续补 target-domain routing/calibration 和报告。
