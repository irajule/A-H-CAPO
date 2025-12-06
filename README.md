# Adaptive Hard-Cached Preference Optimization (A-H-CaPO)

## Overview
**A-H-CaPO** is a novel preference-learning method that extends DPO/SPO with:

1. **Log-probability caching** for stable reference normalization  
2. **Hard-example adaptive sampling** based on margin statistics  
3. **Dynamic β-scheduling** driven by distributional hardness  
4. **A unified loss** combining stable contrastive signals with cached baselines  

This project evaluates A-H-CaPO against standard **DPO** and **SPO** baselines on aligned-response datasets, showing consistent improvements under strict compute budgets.

---

## ✨ Abstract

Preference-based optimization algorithms such as **Direct Preference Optimization (DPO)** and **Self-Play Optimization (SPO)** rely on contrastive log-ratio objectives of the form

\[
\mathcal{L}_{\text{DPO}} 
= -\log \sigma\!\left(\beta \big[\Delta \log p_{\theta} - \Delta \log p_{\text{ref}}\big]\right),
\]

where \(\Delta \log p = \log p(x^{+}) - \log p(x^{-})\).  
Despite their simplicity, these methods can become unstable when the margin distribution exhibits high variance or when the reference model must be repeatedly evaluated.

To address these issues, we introduce **A-H-CaPO**, a hybrid method that integrates **cached reference normalization**, **hard-example sampling**, and **adaptive β-rescaling**.

### 1. Cached Reference Normalization
We maintain a precomputed cache \(C(x)\) of normalized reference log-probabilities:

\[
C(x) = \frac{\log p_{\text{ref}}(x) - \mu_{\text{ref}}}{\sigma_{\text{ref}}},
\]

where \(\mu_{\text{ref}}\) and \(\sigma_{\text{ref}}\) are running-moment estimates updated with momentum \(m\):

\[
\mu_t = m \mu_{t-1} + (1 - m)\hat{\mu}, \qquad
\sigma_t = m \sigma_{t-1} + (1 - m)\hat{\sigma}.
\]

This eliminates repeated reference forward passes and yields greater stability in the contrast term.

### 2. Hard-Example Adaptive Sampling
We define sample hardness as the absolute reward margin:

\[
h(x) = \big| \Delta \log p_{\theta} - C(x) \big|,
\]

and use it to compute normalized sampling weights

\[
w(x) = \frac{h(x)}{\mathbb{E}[h(x)]}.
\]

Hard examples (\(h(x)\) above a percentile threshold) are upsampled each batch.

### 3. Adaptive β-Scheduling
To prevent over-confidence collapse, the β coefficient adapts to margin statistics:

\[
\beta_t = \mathrm{clip}\!\left(
B_0 \cdot \exp\big( \alpha \cdot z_t \big),
\ \beta_{\min},\ \beta_{\max}
\right),
\]

where \(z_t = \frac{\Delta \log p_{\theta} - \mu_t}{\sigma_t}\) is the standardized margin.

### 4. Unified A-H-CaPO Loss
The final objective integrates all components:

\[
\boxed{
\mathcal{L}_{\text{A-H-CaPO}}
= - w(x) \cdot \log \sigma\!\left(
\beta_t \big[ \Delta \log p_{\theta} - C(x) \big]
\right)
}
\]

---

## 🔧 Method Diagram

```
┌───────────────────────────────────────────┐
│                Training Batch             │
└──────┬───────────────────────────────┬────┘
       │                               │
       ▼                               ▼
 Reference Model (1x precompute)     Policy Model (θ)
       │                               │
       ▼                               ▼
 log p_ref(x)  ───────────────→  log p_θ(x)
       │                               │
       ▼                               ▼
 Cached Normalization C(x)       Margin Δ(x)
       │                               │
       └──────────┬────────────────────┘
                  ▼
        Hardness h(x), Weights w(x)
                  │
                  ▼
     Adaptive β(t) from running stats
                  │
                  ▼
       A-H-CaPO Unified Loss L
```

---

## 📁 Repository Structure

```
A-H-CaPO/
│
├── data/
├── src/
├── experiments/
├── figures/
├── README.md
└── LICENSE
```

---

## 📄 Citation

```
@article{yourname2025ahcapo,
  title={Adaptive Hard-Cached Preference Optimization},
  author={Your Name},
  year={2025},
  journal={GitHub Repository},
  url={https://github.com/YOURNAME/AH-CaPO}
}
```

---

## License
MIT License.
