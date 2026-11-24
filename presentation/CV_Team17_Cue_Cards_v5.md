# Team 17 展示提示卡（v5）

**用法**：每人只带自己那一页；完整讲稿在 `CV_Team17_Presentation_Script_and_QA_v5.md`。  
**总时长**：9:40；目标每页 40–60 秒；不要逐字念 deck。

---

## Jintong｜slides 1–3｜0:00–1:50

**开场（10 秒）**  
“我们是 Team 17。我们做的不是再训练一个分类器，而是一个知道自己在哪个域、什么时候该拒判的检测系统。”

**关键数字**
- 已知生成器 0.99；但 GLIDE 0.999→0.920；ADM 0.657→0.855。
- CLIP 同生成器 0.913 → 严格 LOGO 0.407。
- shard ±0.07 vs seed ±0.01。

**收尾/过渡**  
“所以先改评测，再改模型。Yiran 讲我们怎么测。”

**可能被问**：为什么先做 benchmark audit？→ 不先知道 0.99 里有多少是 benchmark，系统会优化错对象。

---

## Yiran｜slides 4–6｜1:50–3:40

**开场**  
“我们建了一个可审计的评测契约：固定 revision/hash、不交叉 split、TPR@1%、bootstrap CI、负控制、按域报告。”

**关键数字**
- 冻结基线：0.9761 / 0.6837（WildFake in-domain）。
- CIFAKE 0.579 / 2.65%；Synthbuster 0.682 / 11.35%；OpenFake 0.847 / 39.08%。
- FLUX.1-dev paired win 50.0%；分数中位数 real 0.991 / fake 0.996。

**收尾/过渡**  
“两个边界：32px 和现代生成器覆盖。Jinzhang 讲我们怎么补。”

**口径提醒**
- OpenFake 行是 frozen CLIP branch；CIFAKE/Synthbuster 是完整 fusion。
- 不说“模型坏了”；说“domain coverage 失败”。

---

## Jinzhang｜slides 7–9｜3:40–5:35

**开场**  
“同一批图缩到 32×32，BigGAN 0.937→0.554，ADM 0.719→0.492，GLIDE 0.896→0.413。这不是一个更大的 probe 能解决的。”

**关键数字**
- 32px specialist：0.584→0.995；TPR@1% 2.7%→90.2%；378 张重复已移除。
- 现代分支：2.5k 图（2,001 fit + 499 cal）；5-seed 0.847→0.959（seed-0 artifact 0.963）；Reddit 0.638→0.823（seed-0 0.831）。
- 新 family 0.888→0.908 ± 0.007；旧 WildFake 0.965→0.655。

**收尾/过渡**  
“现代分支在旧域会崩，所以不能替换，只能路由。Bingkun 讲路由和拒判。”

**口径提醒**
- 0.959 是 OpenFake core_test 的 5-seed 均值（seed-0 artifact 0.963），不是 WildFake。
- 0.995 是 clean test、用了 CIFAKE train labels，不是 zero-shot。

---

## Bingkun｜slides 10–11｜5:35–7:35

**开场**  
“系统先判断域：legacy / modern / unknown；unknown 就 abstain。”

**关键数字**
- Router domain AUROC 0.9985；route accuracy 97.46%；abstain 2.31%。
- WildFake→legacy 98.5%；OpenFake→modern 93.6%。
- 系统：0.976 / 0.963 / 0.831 / 0.995（system artifact = seed 0；modern 5-seed mean 0.959）；coverage 98.6% / 94.6% / 97.0% / 100%。

**收尾/过渡**  
“每个域有证据、有 route、或者明确拒判。Jiacheng 讲我们学到了什么。”

**口径提醒**
- Router 是 supervised domain fingerprint，不是通用 OOD。
- 2.31% 是 router abstain，不是全部不确定性上界。
- OpenFake/Reddit coverage 不是 100%；不要四舍五入成“全中”。
- Synthbuster 二次检查：modern ranking 0.682→0.809，但 97.7% 仍路由 legacy，fixed-threshold TPR 1.3%。

---

## Jiacheng｜slides 12–13｜7:35–9:40

**五条教训（每条 10–12 秒）**
1. Benchmark construction 可以主导结论（0.07–0.51）。
2. Domain shift 才是真问题（0.976→0.579）。
3. Data coverage beats architecture（2.5k：0.847→0.959，5 seeds）。
4. 强分支会跨域崩（modern 0.655 on WildFake）→ routing/abstain 是一等公民。
5. Calibration/routing 是域内性质（Reddit ECE 0.259 vs in-domain 0.076；Synthbuster 97.7% legacy）。

**收尾**  
“一个可信的检测器，不是分数最高的分类器，而是知道自己的域、并且敢说‘我不知道’的系统。谢谢。”

**下一步**  
Target-domain routing/calibration；人工复核/监控；然后才是 HTTP service。

---

## 超时删减（只由 JT 决定）

1. slide 5 只留 0.9761/0.6837。
2. slide 7 只留 BigGAN 0.937→0.554。
3. slide 10 只留 0.9985 / 2.31%。
4. slide 12 合并成三条。
5. 不删 slide 9、11。

## Q&A 分工

- **方法/CLIP/DINO/融合**：JT
- **评测协议/统计/CI**：YR、JC
- **modern branch/路由**：LJ、JT
- **ablation/五 seed**：BK
- **provenance/数据/claim**：JC
- **部署/伦理**：JT、JC

## 上台前 5 分钟检查

- [ ] PPTX 是 v5，13 页；PDF 备份在桌面。
- [ ] 第 9/11 页数字与 FINAL_RESULTS 一致。
- [ ] 不说“5 seeds LOGO”“universal”“production deployed”。
- [ ] 翻页器/激光笔；计时器 9:40。
- [ ] 如果投影比例不是 16:9，先用 PDF 备份。
