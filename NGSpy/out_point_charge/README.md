# Force計算の概要

### 1. ポテンシャル解（main_fast.py）

2D軸対称座標 $(r, z)$ で非線形Poisson方程式を解く：

$$\nabla \cdot [\varepsilon_r \nabla u] = -\frac{\rho(u)}{\varepsilon_0 V_c / (eL_c^2)}$$

- $u$: 無次元ポテンシャル ($= \varphi / V_c$, $V_c = kT/e$)
- $\rho(u)$: SiC中の空間電荷密度 ($p + N_D^+ - n$), Fermi-Dirac統計
- 境界条件: tip面に $u = V_\mathrm{tip}/V_c$、ground に $u = 0$、遠方にRobin BC
- Newton法 + homotopy で非線形求解

### 2. Maxwell応力テンソルによる力（maxwell_force.py）

tip表面 $S$ 上での Maxwell応力テンソル (MST) の面積分で探針に働く $z$ 方向の力を計算：

$$F_z = 2\pi\varepsilon_0 V_c^2 \oint_{\text{tip}} \left[ -\frac{\partial u}{\partial z}(\nabla u \cdot
\hat{n}) + \frac{1}{2}|\nabla u|^2 n_z \right] r , ds$$

ここで：
- $\hat{n}$: tip表面の外向き法線（真空→導体方向）
- $2\pi r,ds$: 軸対称の面積要素
- $V_c^2$: 無次元→SI 変換

MST の成分で書くと $T_{zj} = \varepsilon_0\left(E_z E_j - \frac{1}{2}\delta_{zj}|\mathbf{E}|^2\right)$
の $\hat{n}_j$ 方向射影。

実装上の注意点

ng.grad(u) は domain 0（メッシュ外）との境界上では 0 を返すため、勾配成分を一旦 H1 GridFunction
に投影（gf.Set(ng.grad(u)[i])）してから BND 積分している。
