# Draft v2 — Section 2, Section 6, Section 7

---

## 2. Related Work

### 2.1 Frozen representations and linear probes

Contrastive image-text models such as CLIP [Radford et al., 2021] provide a
strong frozen visual representation; self-supervised models such as DINOv2
[Oquab et al., 2024] provide complementary local-token statistics. UniversalFakeDetect
[Ojha et al., 2023] showed that a linear probe on frozen CLIP features is a
surprisingly strong AI-image detector. Our baseline follows that line: we freeze
CLIP and DINOv2, fit two independent linear probes, and use late fusion. The
difference is the object of study. We do not propose a new backbone; we ask what
a detector must do when the frozen representation is applied outside its
training domain, and we build the routing, calibration, and abstention layers
that the benchmark literature usually omits.

### 2.2 Benchmarks and benchmark audits

GenImage [Zhu et al., 2023] and CNNDetection [Wang et al., 2020] are the two
benchmarks used in the first half of this paper. Synthbuster [Bammey, 2024],
CIFAKE [Bird & Lotfi, 2024], and OpenFakeTiny (Hugging Face dataset, 2025) are
used as external tests. Prior work has warned that detector results can be
driven by preprocessing or dataset construction; our audit quantifies four
specific confounds on the public mirrors and keeps the negative controls. The
audit is not a new benchmark proposal. It is an argument that a detector paper
must report the protocol, the shard, and the failure boundary together with the
score.

### 2.3 Calibration and selective prediction

A classifier score is not a probability. Temperature scaling [Guo et al., 2017]
and Platt scaling [Platt, 1999] are standard post-hoc calibrators. Ovadia et al.
[2019] show that calibration degrades under distribution shift, which is exactly
why our system returns `calibrated_probability` only for branches with a
calibration artifact and marks the 32×32 specialist as `calibration:
unavailable`. Selective prediction [Geifman & El-Yaniv, 2017] formalizes the
coverage–risk trade-off; our `abstain` output and coverage reporting follow that
framing. The router's ±1 logit band is a simple selective rule; target
adaptation exposes the target FPR as a cost knob.

### 2.4 OOD detection, domain shift, and routing

Mahalanobis [Lee et al., 2018] and k-nearest-neighbor [Sun et al., 2022] scores
are standard OOD detectors. Our domain router is not an open-set OOD method: it
is a supervised legacy-vs-modern fingerprint trained on the two domains we
measured, and we report that it misroutes a third domain. The target selector
probe extends the fingerprint to a registered target class, but still requires
labelled target rows. We treat “I don't know” as a first-class output rather than
forcing an OOD score into a binary decision.

### 2.5 Position

The paper sits between a benchmark audit and a systems paper. It does not claim
state-of-the-art detection; it claims that the system-level decisions—branch
selection, calibration, abstention, and target adaptation—are necessary to turn
a benchmark score into a deployable detector, and that the negative results are
part of the contribution.

---

## 6. What We Learned and What Remains

### 6.1 Five lessons

1. **Benchmark construction can dominate the result.** Container/resolution,
   resampling, real-domain pairing, and shard variance move AUROC by 0.07–0.51
   across the four confounds, more than a typical model gain. A score without a protocol is not
   a deployment estimate.
2. **Domain shift is the real problem.** The same frozen detector reaches 0.976
   in-distribution and 0.579 on CIFAKE. Cross-generator claims must be
   per-domain and low-FPR, not one pooled AUROC.
3. **Data coverage beats architecture.** A 2,500-image generator-disjoint modern
   branch moves 2025–2026 AUROC from 0.847 to 0.959 ± 0.004 over five seeds;
   further tuning of the legacy probe would not close that gap.
4. **A strong branch can collapse elsewhere.** The modern branch reaches 0.655
   on legacy WildFake. Routing and abstention are first-class system
   components, not a post-processing patch.
5. **Calibration and routing are domain-specific.** Reddit ECE is 0.259;
   in-domain it is 0.076. A better ranking on Synthbuster+ does not help if the
   router sends 97.7% to the legacy branch and the fixed threshold gives 1.31%
   TPR.

### 6.2 Limitations

- The router is a two-domain fingerprint. A genuinely new domain can be
  misrouted; the ±1 band abstains but is not a universal OOD guarantee.
- The Synthbuster+ check is secondary: the dataset was inspected during the
  diagnosis, so it is not an untouched benchmark.
- Target adaptation is a prototype. It uses 100 target reals in the tested
  split; a 1% FPR target is unreliable at that sample size, and the selector is
  a supervised registered-domain probe, not open-set detection.
- The system is a functional kernel, not a deployed service. It has no
  authentication, rate limiting, persistence, drift monitoring, or human-review
  queue.
- Historical GenImage row identity and producer revisions remain UNVERIFIED;
  they are not relabelled as reproduced. The retracted 0.967–0.986 LORSO range
  is not cited.
- Dataset licenses are heterogeneous; the repository does not redistribute raw
  images. CIFAKE and Synthbuster+ metadata do not declare a dataset license.

### 6.3 Ethics and dual use

The intended use is moderation assistance and forensic triage, not autonomous
accusation. False positives can harm creators and public figures; the system
therefore exposes a score, a calibrated probability when available, and an
abstain option. A production deployment would need human review, appeal, and
per-domain calibration before any enforcement action. Better detection can also
be used to evade detection; we do not release a detector designed for
adversarial evasion, and we report boundaries rather than a universal claim.

### 6.4 Future work

The next gates are target-domain routing/calibration for registered domains,
open-set OOD detection, modern-generator coverage beyond the current families,
fine-tuning the backbone, and the deployment layer: service, monitoring, and a
human-review queue. A five-seed replication and a genuinely untouched external
benchmark are required before stronger claims.

---

## 7. Conclusion

A detector is deployable only when it knows its domain, reports a calibrated
risk, and abstains outside its evidence. We audited the benchmark, built a
reproducible frozen baseline, measured its external failure boundaries, and
turned those boundaries into a routed system with a 32×32 specialist, a
modern-generator branch, a domain router, and an explicit abstain decision.
Target adaptation shows that a small labelled target sample can recover part of
the third-domain ranking gain, but also that 1% FPR thresholds are not reliable
with 100 reals. The system is a functional kernel, not a universal detector; the
same evidence that makes it credible defines what it still cannot do.

---

## Reference list to add (BibTeX)

- Platt, J. (1999). Probabilistic outputs for support vector machines and
  comparisons to regularized likelihood methods.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of
  modern neural networks. ICML.
- Ovadia, Y., et al. (2019). Can you trust your model's uncertainty? NeurIPS.
- Geifman, Y., & El-Yaniv, R. (2017). Selective classification for deep neural
  networks. NeurIPS.
- Lee, K., Lee, K., Lee, H., & Shin, J. (2018). A simple unified framework for
  detecting out-of-distribution samples and adversarial attacks. NeurIPS.
- Sun, Y., Ming, Y., Zhu, X., & Li, Y. (2022). Out-of-distribution detection
  with deep nearest neighbors. ICML.
- Bammey, Q. (2024). Synthbuster: Towards detection of diffusion model generated
  images. IEEE Open Journal of Signal Processing.
- Bird, J. J., & Lotfi, A. (2024). CIFAKE: Image classification and explainable
  identification of AI-generated synthetic images. IEEE Access.
- Ojha, U., Li, Y., & Lee, Y. J. (2023). Towards universal fake image detectors
  that generalize across generative models. CVPR.
- Radford, A., et al. (2021). Learning transferable visual models from natural
  language supervision. ICML.
- Oquab, M., et al. (2024). DINOv2: Learning robust visual features without
  supervision. TMLR.
- Zhu, M., et al. (2023). GenImage: A million-scale benchmark for detecting
  AI-generated images. NeurIPS Datasets & Benchmarks.
- Wang, S.-Y., et al. (2020). CNN-generated images are surprisingly easy to spot…
  for now. CVPR.
- Livernoche, V., et al. (2025). OpenFake: An Open Dataset and Platform Toward
  Real-World Deepfake Detection. arXiv:2509.09495; Complex Data Lab,
  OpenFakeTiny (Hugging Face dataset).
