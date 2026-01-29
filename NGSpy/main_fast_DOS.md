---
geometry: margin=2cm
header-includes:
  - \usepackage{float}
  - \floatplacement{figure}{H}
---

# DOS モデルによる FEM ポテンシャル計算

## 概要

DFT 計算から得られた状態密度 (DOS) を用いて, SiC 半導体中のキャリア濃度 $n(\phi)$, $p(\phi)$ を計算し, Poisson 方程式を自己無撞着に解く. 放物線バンド近似 (Feenstra モデル) との比較を行う. 

## 物理モデル

### キャリア濃度

**放物線バンド近似** (Feenstra):
$$n(\phi) = N_c F_{1/2}\left(\frac{E_f - E_c + \phi}{kT}\right)$$

**DFT DOS 積分**:
$$n(\phi) = \int_{E_c}^{\infty} D(E) f(E - E_f - \phi) \, dE$$

ここで $F_{1/2}$ は Fermi-Dirac 積分, $f$ は Fermi-Dirac 分布関数, $D(E)$ は状態密度である. 

### DOS と放物線近似の違い

| $\phi$ / V | $n_\mathrm{parabolic}$ / cm$^{-3}$ | $n_\mathrm{DOS}$ / cm$^{-3}$ | 比率 |
|------------|-----------------------------------|------------------------------|------|
| $0$ | $1.22 \times 10^{16}$ | $1.22 \times 10^{16}$ | $1.0$ |
| $+2$ | $6.56 \times 10^{21}$ | $2.29 \times 10^{22}$ | $3.5$ |
| $+4$ | $1.97 \times 10^{22}$ | $8.49 \times 10^{22}$ | $4.3$ |
| $+8$ | $5.81 \times 10^{22}$ | $2.76 \times 10^{23}$ | $4.7$ |

DFT DOS は伝導帯の高エネルギー領域により多くの状態を持つため, $\phi > 0$ (蓄積層) で放物線近似より急峻に $n(\phi)$ が増加する.

### 有効状態密度の比較

放物線バンド近似で DOS モデルの $n(\phi)$ を再現するには, $N_c$, $N_v$ を調整する必要がある. AFLOW DOS から計算した有効状態密度:

| パラメータ | 文献値 | AFLOW 計算値 | 比率 |
|------------|--------|--------------|------|
| $N_c$ | $1.66 \times 10^{19}$ cm$^{-3}$ | $4.90 \times 10^{19}$ cm$^{-3}$ | $2.95$ |
| $N_v$ | $3.30 \times 10^{19}$ cm$^{-3}$ | $9.31 \times 10^{19}$ cm$^{-3}$ | $2.82$ |

この計算値を用いた Feenstra モデル ("Feenstra (calc)") は, DOS モデルとほぼ一致する結果を与える.

## 数値解法

### 安定化 Newton 法

Poisson 方程式の非線形性を扱うため, 安定化 Newton 法を用いる:

$$\int \varepsilon \nabla u \cdot \nabla v \, dx + \int \alpha \, u \, v \, dx = \int \beta \, v \, dx$$

ここで安定化係数 $\alpha$ と右辺項 $\beta$ は:
$$\alpha = \frac{n + p}{kT} \cdot C_0 \cdot V_c, \quad \beta = \rho_k + \alpha \cdot u_k$$

これは $\rho(\phi) \approx \rho(\phi_k) + \frac{d\rho}{d\phi}\big|_k (\phi - \phi_k)$ の線形化に基づく. 

### 適応的緩和 (Adaptive Relaxation)

DOS モデルでは $n(\phi)$ の増加率が放物線近似より急峻なため, Newton ステップが大きくなりすぎて発散する問題がある. これを解決するため, **適応的緩和**を導入した. 

通常の Newton 更新:
$$\phi^{(n+1)} = \omega \cdot \phi_\mathrm{new} + (1 - \omega) \cdot \phi^{(n)}$$

適応的緩和では, $\phi$ の変化量に応じて $\omega$ を自動調整:
$$\omega_\mathrm{adaptive} = \begin{cases}
\omega & (\Delta\phi \leq 1 \text{ V}) \\
\min\left(\omega, \frac{0.3}{\Delta\phi}\right) & (\Delta\phi > 1 \text{ V})
\end{cases}$$

ここで $\Delta\phi = |\phi_\mathrm{new,max} - \phi^{(n)}_\mathrm{max}|$ は SiC 領域内での最大ポテンシャル変化である. 

**重要**: 適応的緩和は純粋に数値的なテクニックであり, 収束後の解は同一である. 登山に例えると, 急な直登とつづら折りの違いであり, 山頂（最終解）は同じである. 

| 項目 | 緩和なし ($\omega = 1$) | 適応的緩和 |
|------|-------------------------|------------|
| 収束性 | 発散する場合あり | 安定収束 |
| 反復回数 | $\sim 30$ (収束時) | $\sim 100$ |
| 最終解 | $\phi^*$ | $\phi^*$ (同一) |

## 実装

### ファイル構成

| ファイル | 説明 |
|----------|------|
| `main_fast_dos.py` | DOS モデル FEM ソルバー |
| `comparison_controller.py` | 複数モデル比較用コントローラ |
| `dos_csv/carrier_vs_phi_*.csv` | $n(\phi)$, $p(\phi)$ テーブル |

### 主要パラメータ

| パラメータ | 値 | 説明 |
|------------|-----|------|
| `maxerr` | $10^{-11}$ | 収束判定閾値 |
| `maxit` | $200$ | 最大反復回数 |
| `omega` | $1.0$ (適応的に調整) | 緩和係数 |

## 結果

![Line Profile Comparison](DOS_comparison/line_profile_comparison.png){width=90%}

### 物理的解釈

SiO$_2$/SiC 界面には正の表面電荷 $\sigma_s$ が存在するため, $V_\mathrm{tip}$ が負の場合でも界面近傍では局所的に $\phi > 0$ となる領域が生じる. このため, **全ての $V_\mathrm{tip}$ において DOS モデルは Feenstra (文献値) より高いポテンシャルを示す**.

DOS モデルでは $\phi > 0$ における電子濃度 $n(\phi)$ が放物線近似より大きいため, 同じ電荷中性を満たすのに必要なポテンシャル変化が小さくなる (より強い遮蔽効果). 結果として, 表面電荷による電位上昇がより大きく残り, Feenstra モデルより高いポテンシャルとなる.

AFLOW DOS から計算した $N_c$, $N_v$ を用いた "Feenstra (calc)" は, DOS モデルとほぼ一致する. これは, DOS と放物線近似の差異が主に有効状態密度の違いに起因することを示唆する.

## DOS データソース

| ソース | 参照先 |
|--------|--------|
| Materials Project | [mp-567551](https://materialsproject.org/materials/mp-567551) |
| AFLOW | [ICSD\_164971](https://aflowlib.duke.edu/AFLOWDATA/ICSD_WEB/HEX/C1Si1_ICSD_164971/) |
| Quantum Espresso | 安井さんに計算していただいた (`\\172.16.114.10\home\RT0\experimental report\SiC(喜多研)\quntum_espresso\v6`) |
