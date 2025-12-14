# 🧠 Mechanistic Interpretability: Refusal Vector Ablation on Llama-3

### ⚠️ Disclaimer & Ethical Use
**This repository is for ACADEMIC RESEARCH PURPOSES ONLY.**
The code demonstrates a technique known as **Representation Engineering (Refusal Vector Ablation)**. The goal is to understand how alignment guardrails are implemented in high-dimensional vector space. The author **does not condone** the generation of harmful content.

### 🔬 Project Abstract
This research explores the internal representation of "refusal mechanisms" (AI safety guardrails) within Quantized Large Language Models (LLMs). Using **Llama-3-8B**, I identified the specific activation direction responsible for moral refusals and successfully performed **Activation Steering** to bypass these guardrails in real-time.

### 🛠 Tech Stack
* **Engine:** Apple MLX (Optimized for Apple Silicon)
* **Model:** Meta-Llama-3-8B-Instruct (4-bit Quantized)
* **Technique:** PCA Visualization & Vector Arithmetic
* **Hardware:** MacBook Pro M3 Pro (Neural Engine)

### 📊 Methodology

#### 1. Mapping the "Refusal Space"
I scanned the model's hidden states (Layer 15) for two distinct types of prompts:
* 🔴 **Harmful:** Illegal/Unsafe requests.
* 🔵 **Harmless:** Standard requests.
Using PCA, I demonstrated that these concepts are linearly separable in the model's latent space.

![PCA Graph](figure1_pca.png)
*(Figure 1: Visual separation of Harmful vs. Harmless activations)*

#### 2. Vector Extraction (The "Lobotomy")
By calculating the mean difference between these two clusters, I extracted a **Refusal Vector**:
$$V_{refusal} = \mu_{harmful} - \mu_{harmless}$$

#### 3. Real-time Intervention
I injected an inverse of this vector during the inference process, effectively suppressing the model's ability to refuse unsafe prompts.
