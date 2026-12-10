# CLIP + DINOv2 展示口径

## 30 秒中文版本

我们没有把 DINOv2 从项目里删掉。相反，我们把它和 CLIP 放在完全相同的
数据与测试条件下重新做了对照。结果说明 DINOv2 在 WildFake 同域内确实能补
CLIP 的漏检：五个随机划分下，两者联合 probe 的宏平均 TPR 从 0.557 提升到
0.741。但 DINOv2 的局部 patch 统计单独使用时只有 0.134，而且在 Reddit、
Synthbuster+ 和 StyleGAN3 上，固定 50:50 融合明显低于 CLIP。因此结论不是
“DINO 没用”，而是“DINO 有同域价值，但没有形成通用的局部伪造痕迹”。
未知域应该保留 CLIP fallback 或拒判，这是系统可靠性设计的一部分。

## 30-second English version

We did not remove DINOv2 from the project. We compared CLIP and DINOv2 under
identical data and evaluation conditions. DINOv2 provides a clear same-domain
gain on WildFake: across five splits, the joint CLIP + DINO mean probe raises
macro TPR at 1% FPR from 0.557 to 0.741. However, the 29-dimensional local
patch statistics are much weaker when used alone, and fixed 50:50 fusion drops
well below CLIP on Reddit, Synthbuster+, and StyleGAN3. So our conclusion is not
that DINOv2 is useless. It has conditional same-domain value, but its local
patch statistics are not a universal artefact detector. For unknown domains,
the system should retain a CLIP fallback or abstain.

## 三张 slide 要点

1. **Same-domain complementarity:** WildFake, five seeds, macro TPR@1%:
   `CLIP 0.557 -> fixed 0.677 -> CLIP+DINO mean concat 0.741`.
2. **Local statistics are not a universal trace:** DINO 29-d patch stats alone
   reach `0.134` macro TPR and underperform CLIP.
3. **Cross-domain instability:** fixed fusion is lower than CLIP on OpenFake
   Reddit `0.305 vs 0.428`, Synthbuster+ `0.066 vs 0.249`, and StyleGAN3
   `0.004 vs 0.023`.

## Q&A

**Q: If DINO helps in-domain, why not always fuse it 50:50?**

A: Because an expert's reliability is domain-dependent. The learned gate can
only reweight existing scores; it cannot repair a changed evidence direction.
On Synthbuster+, fixed fusion fixes 30 CLIP misses but breaks 507 previously
correct AI decisions at the same 1% FPR target. A CLIP-dominant fallback is
therefore safer for an unknown domain.

**Q: Does this mean DINOv2's local patch detection is useless?**

A: The 29-dimensional patch-statistic route is not validated as a universal
detector. DINOv2 as a whole still contains useful complementary information,
especially in the WildFake domain. The accurate statement is conditional value,
not universal local forgery detection.

**Q: Is the dual-encoder project therefore a failure?**

A: No. The project's contribution is to show where the dual encoder helps and
where the apparent complementarity disappears. That boundary is more useful
than reporting one pooled score and claiming universal generalisation.
