---
marp: true
theme: theme-3x4
paginate: true
math: mathjax
---

# 有効状態密度によるDOS再現

---

## 方法

AFLOW DOS に対し Boltzmann 重み付き積分で有効状態密度を計算:

$$N_c = \int_{E_c}^{\infty} D(E) \exp\left(-\frac{E - E_c}{k_B T}\right) dE$$

- DFT バンドギャップ ($2.39$ eV) → 実験値 ($3.26$ eV) に rigid shift

## 計算結果

| パラメータ | DFT 計算値 | 文献値 (Liu _et al._) | 比率 |
|------------|------------|----------------------|------|
| $N_c$ | $4.90 \times 10^{19}$ cm$^{-3}$ | $1.66 \times 10^{19}$ cm$^{-3}$ | $2.95$ |
| $N_v$ | $9.31 \times 10^{19}$ cm$^{-3}$ | $3.30 \times 10^{19}$ cm$^{-3}$ | $2.82$ |

計算値が文献値の3倍であったことから, Liu らの文献値は実は谷縮退を考慮していなかったのかもしれない.

---

## AFLOW DOS と放物線近似の比較

![w:750 center](effective_dos_calculation.png)

---

## FEM 計算結果

この $N_c$, $N_v$ を用いた Feenstra モデル ("Feenstra (calc)") で FEM を実行.
界面における計算結果を以下に示す.

![w:750 center](line_profile_comparison.png)

**Feenstra (calc) は DOS モデルとほぼ一致.**
