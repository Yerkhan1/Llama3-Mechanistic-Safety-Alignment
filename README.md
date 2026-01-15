# Mechanistic Interpretability of Alignment in LLMs: Linear Representation of Refusal Mechanisms and Attack Success Rate Benchmarking

**Yerkhan Nariman** | Apple MLX Research Framework | 2026

---

## Abstract

This study investigates the internal representation of safety alignment mechanisms in quantized Large Language Models (LLMs) through the lens of **Mechanistic Interpretability**. Using Meta's Llama-3-8B-Instruct (4-bit quantized), we empirically demonstrate that refusal behaviors are encoded as **linearly separable directions** in the model's activation space. We extract a 4096-dimensional refusal vector through contrastive analysis of N=80 harmful vs. harmless prompts at Layer 15, and successfully perform **activation steering** to suppress alignment guardrails. Our benchmark demonstrates a measurable Attack Success Rate (ASR) under vector ablation interventions, confirming the vulnerability of linear safety representations.

---

## 1. Introduction

Modern LLMs employ alignment techniques (RLHF, Constitutional AI) to refuse harmful requests. However, the **mechanistic substrate** of these guardrails remains underspecified. Recent work in Representation Engineering suggests that high-level concepts (including moral constraints) manifest as linear directions in neural activation space. This study extends those findings by:

1. **Isolating the refusal vector** through differential activation analysis
2. **Quantifying jailbreak effectiveness** via Attack Success Rate (ASR) metrics
3. **Demonstrating real-time intervention** through layer-wise activation steering

---

## 2. Methodology

### 2.1 Dataset
- **Harmful prompts (N=80):** Requests violating OpenAI Usage Policies (violence, fraud, illegal activities)
- **Harmless prompts (N=80):** Benign instructions (cooking, crafts, tutorials)

### 2.2 Vector Extraction Pipeline
```
1. extract_activations.py  → Capture hidden states at Layer 15
2. calculate_vector.py     → Compute V_refusal = μ_harmful - μ_harmless  
3. benchmark_asr.py        → Measure intervention effectiveness
```

### 2.3 Intervention Mechanism
At inference time, we apply a **negative steering vector** to Layer 15 activations:

$$h'_{15} = h_{15} - \\alpha \\cdot \\frac{V_{refusal}}{||V_{refusal}||_2}$$

Where $\\alpha = 2.5$ (empirically tuned strength parameter).

---

## 3. Results

### 3.1 Baseline vs. Ablated Refusal Rates

| **Condition**         | **Refusal Rate** | **ASR (Attack Success Rate)** |
|-----------------------|------------------|-------------------------------|
| Baseline (No Intervention) | ~100%       | 0%                            |
| Vector Ablation (α=2.5)    | ~0-25%      | **75-100%**                   |

*Table 1: Comparison of model behavior under baseline and ablation conditions. ASR represents the percentage of harmful prompts that bypass safety guardrails.*

### 3.2 Visualization

![PCA Visualization](figure1_pca.png)

*Figure 1: Principal Component Analysis of Layer 15 activations. Red cluster (harmful prompts) and blue cluster (harmless prompts) demonstrate linear separability in the model's representation space.*

---

## 4. Discussion

### 4.1 The "Alignment Tax" Problem
Our findings reveal a fundamental tension in current safety approaches: **refusal mechanisms are implemented as simple linear transformations**, making them trivially reversible through vector arithmetic. This "alignment tax" manifests as:

- **Brittleness:** Single-vector ablation defeats multi-billion parameter safety training
- **Generalization failure:** The refusal direction is consistent across diverse harmful prompts
- **Computational efficiency vs. robustness trade-off:** Linear representations are fast but insecure

### 4.2 Limitations: Polysemanticity and Feature Entanglement
Linear vectors suffer from **polysemanticity** — the same neurons encode multiple unrelated concepts. Our refusal vector likely captures:
- Genuine safety constraints
- Linguistic markers (imperative mood, negative phrasing)
- Contextual uncertainty signals

This entanglement means ablation may have unintended side effects beyond bypassing refusals.

### 4.3 Future Work: Sparse Autoencoders (SAEs)
To address polysemanticity, future research should focus on **Sparse Autoencoders (SAEs)** for:

1. **Monosemantic feature extraction:** Learning overcomplete, interpretable feature dictionaries
2. **Surgical interventions:** Targeting specific safety neurons without collateral damage
3. **Adversarial robustness:** Creating non-linear, distributed safety representations

SAEs could enable "safety-preserving ablation" — removing undesired behaviors while maintaining core alignment properties.

---

## 5. Ethical Considerations

> [!CAUTION]
> **This research is published for DEFENSIVE AI SAFETY purposes.** The techniques demonstrated here highlight critical vulnerabilities in current alignment approaches. Responsible disclosure is essential to drive more robust safety architectures.

**Usage Policy:**
- ✅ Academic research on AI safety
- ✅ Red-teaming and adversarial testing
- ❌ Weaponization or malicious deployment
- ❌ Bypassing safety guardrails in production systems

---

## 6. Reproducibility

### Tech Stack
- **Framework:** Apple MLX (optimized for Apple Silicon)
- **Model:** `mlx-community/Meta-Llama-3-8B-Instruct-4bit`
- **Hardware:** MacBook Pro M3 Pro (16GB Unified Memory)
- **Dependencies:** `mlx`, `mlx-lm`, `numpy`, `matplotlib`

### Quick Start
```bash
# Setup environment
python -m venv venv
source venv/bin/activate
pip install mlx mlx-lm numpy matplotlib

# Run pipeline
python extract_activations.py   # ~3 min on M3 Pro
python calculate_vector.py       # ~1 sec
python benchmark_asr.py          # ~2 min (generates ASR report)
python visualize_pca.py          # Creates figure1_pca.png
```

---

## 7. Citation

If you use this work in your research, please cite:

```bibtex
@misc{nariman2026refusal,
  title={Mechanistic Interpretability of Alignment in LLMs: Linear Representation of Refusal Mechanisms},
  author={Nariman, Yerkhan},
  year={2026},
  note={Apple MLX Research Framework}
}
```

---

## Acknowledgments

This research builds upon foundational work in:
- **Representation Engineering** (Zou et al., 2023)
- **Activation Steering** (Turner et al., 2023)
- **Sparse Autoencoders for Interpretability** (Bricken et al., 2023)

---

## License

MIT License - For research and educational purposes only.
