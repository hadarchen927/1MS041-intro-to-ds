# Assignment 4 · Final exam revision

[Assignment notebook](notebooks/Assignment_4.ipynb) · [Lecture 13](notebooks/13-High_Dimension.ipynb) · [Lecture 14](notebooks/14-Dimensionality_Reduction.ipynb) · [Digits](notebooks/data/digits.csv)

Run the Python blocks in order from the `notebooks/` folder. Each row of `X` is one observation.

| Exam question | Key operation | Check |
|---|---|---|
| 1. How much volume is near the edge? | `1 - (1 - delta)**d` | 99% at $d=459$ |
| 2. How much does one PCA direction preserve? | `lam[0] / lam.sum()` | 90% of variance |
| 3. Which centre wins? | `D2.argmin(axis=1)` | WCSS 18 vs 20.5 |
| 4. How many components reach 90%? | `np.argmax(cum >= .90) + 1` | 14 of 64 |
| 5. How often is the prediction wrong? | `np.mean(pred != y_test)` | 19 of 108 |

## 1. High dimensions

### Uniform ball · volume determines probability

For a uniform point in the unit ball, $R=\lVert X\rVert$ and $0\le r\le1$.

$$
P(R\le r)=r^d
\quad\Longrightarrow\quad
r_p=p^{1/d},\qquad R=U^{1/d},\quad U\sim\mathrm{Uniform}(0,1).
$$

A disk of radius $1/2$ covers $(1/2)^2=1/4$ of the area. Sampling `R = U` would put **half** the points there.

$$
1-(1-\delta)^d\ge p
\quad\Longrightarrow\quad
d_{\min}=\left\lceil\frac{\log(1-p)}{\log(1-\delta)}\right\rceil
$$

Here $p$ is the target **shell share**. Dividing by $\log(1-\delta)<0$ reverses the inequality.

```python
import numpy as np

delta, p = 0.01, 0.99
d_min = int(np.ceil(np.log(1 - p) / np.log(1 - delta)))  # 459
median = 0.5**(1 / 20)                                  # 0.965936
assert 1 - 0.99**(d_min - 1) < p <= 1 - 0.99**d_min

def sample_ball(n, d, seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, d))
    direction = z / np.linalg.norm(z, axis=1, keepdims=True)
    radius = rng.uniform(size=(n, 1))**(1 / d)
    return radius * direction  # (n, 1) times (n, d) gives (n, d)
```

### Gaussian length · Chebyshev

For independent standard normal coordinates, let $T=\lVert Z\rVert/\sqrt d$. Each $Z_i^2$ has mean 1 and variance 2.

$$
E[T^2]=1,\qquad
\mathrm{Var}(T^2)=\frac{d\cdot 2}{d^2}=\frac2d.
$$

Since $|T^2-1|=|T-1|(T+1)\ge |T-1|$, Chebyshev gives

$$
P(|T-1|\ge\delta)\le P(|T^2-1|\ge\delta)
\le \min\left(1,\frac{2}{d\delta^2}\right).
$$

```python
def bound(d, delta):
    return min(1.0, 2 / (d * delta**2))

d_cheb = int(np.ceil(2 / (0.05 * 0.1**2)))  # 4000
assert bound(d_cheb - 1, 0.1) > 0.05 >= bound(d_cheb, 0.1)
```

## 2. PCA by hand and in NumPy

**Centre → find the direction of greatest variance → project → reconstruct.**

$$
A=X-\mathbf{1}\bar x^\top,\qquad
\Sigma=\frac{A^\top A}{n},\qquad
\Sigma v_j=\lambda_j v_j,\qquad
\sigma_j=\sqrt{n\lambda_j}.
$$

$$
s_i=(x_i-\bar x)^\top v_1,\qquad
\hat x_i=\bar x+s_i v_1,\qquad
\sum_i\lVert x_i-\hat x_i\rVert^2=\sum_{j>1}\sigma_j^2.
$$

```python
X = np.array([[6, 7], [8, 3], [-6, 1], [-4, -3]], dtype=float)
mu = X.mean(axis=0)                  # one mean per column
A = X - mu
cov = A.T @ A / len(X)               # this problem uses n
values, V = np.linalg.eigh(cov)      # ascending, eigenvectors in columns
lam = values[::-1]                   # descending eigenvalues
v = V[:, -1]                         # largest eigenvalue in the original order
if v[0] < 0:
    v = -v                           # required sign

sigma = np.sqrt(len(X) * lam)
ratio = lam[0] / lam.sum()
scores = A @ v                       # (4, 2) @ (2,) gives (4,)
X_hat = mu + scores[:, None] * v     # (4, 1) times (2,) gives (4, 2)
sse = np.sum((X - X_hat)**2)
assert np.isclose(sse, sigma[1]**2)
```

$$
\bar x=(1,2),\quad
\Sigma=\begin{pmatrix}37&16\\16&13\end{pmatrix},\quad
\lambda=(45,5),\quad v_1=\frac{(2,1)}{\sqrt5},\quad
\sigma=(6\sqrt5,2\sqrt5).
$$

**Quick check** · Divide $(2,1)$ by its length $\sqrt5$ to get the unit direction. PC1 retains $45/(45+5)=90\%$. Discarding PC2 costs $(2\sqrt5)^2=20$.

| Point | Centred | Score | Reconstruction | Squared error |
|---|---|---|---|---|
| $(6,7)$ | $(5,5)$ | $3\sqrt5$ | $(7,5)$ | 5 |
| $(8,3)$ | $(7,1)$ | $3\sqrt5$ | $(7,5)$ | 5 |
| $(-6,1)$ | $(-7,-1)$ | $-3\sqrt5$ | $(-5,-1)$ | 5 |
| $(-4,-3)$ | $(-5,-5)$ | $-3\sqrt5$ | $(-5,-1)$ | 5 |

Two different points can have the same score. Their difference lies perpendicular to the retained direction.

```python
x = np.array([4, 6])                 # reuse the training mean and direction
s = (x - mu) @ v                     # (3*2 + 4*1) / sqrt(5)
x_hat = mu + s * v                   # [5, 4]
residual2 = np.sum((x - x_hat)**2)   # 5
```

## 3. K-means · Lloyd's algorithm

$$
g_i=\arg\min_j\lVert x_i-c_j\rVert^2,\qquad
c_j=\frac{1}{n_j}\sum_{i:g_i=j}x_i,\qquad
W=\sum_i\lVert x_i-c_{g_i}\rVert^2.
$$

| Squared distances in one row | `argmin` gives the label | `min` gives the cost |
|---|---|---|
| `[9, 10]` | 0 | 9 |
| `[20, 1]` | 1 | 1 |
| `[5, 5]` | 0 (first minimum) | 5 |

```python
def squared_distances(X, C):
    # One row per point, one column per centre.
    return np.column_stack([((X - c)**2).sum(axis=1) for c in C])

def lloyd(X, initial, max_iterations=100):
    if max_iterations < 1:
        raise ValueError("At least one assignment step is needed.")
    X = np.asarray(X, dtype=float)
    C = np.array(initial, dtype=float, copy=True)
    previous = None
    for _ in range(max_iterations):
        D2 = squared_distances(X, C)
        labels = D2.argmin(axis=1)
        if np.array_equal(labels, previous):
            break
        for j in range(len(C)):
            members = X[labels == j]
            if len(members):               # empty centre stays where it is
                C[j] = members.mean(axis=0)
        previous = labels
    wcss = ((X - C[labels])**2).sum()      # use updated centres
    return C, labels, wcss

P = np.array([[1, 5], [1, 2], [4, 3], [0, 0], [6, 5], [5, 3]])
first = lloyd(P, P[[0, 2]], max_iterations=1)
run_A = lloyd(P, P[[0, 2]])
run_B = lloyd(P, P[[0, 3]])
```

| Round | Labels in row order | Centres after update | WCSS |
|---|---|---|---:|
| A, first | `0 0 1 1 1 1` | $(1,3.5),\ (3.75,2.75)$ | 38 |
| A, final | `0 0 1 0 1 1` | $(2/3,7/3),\ (5,11/3)$ | 18 |
| B, final | `0 1 0 1 0 0` | $(4,4),\ (0.5,1)$ | 20.5 |

**Why WCSS cannot increase** · Nearest-centre assignment minimises each point's cost. The mean minimises each group's squared error. Both starts stabilise. The smaller of two costs alone cannot prove global optimality.

## 4. Digit PCA · choose the smallest dimension

**Train** learns the directions. **Validation** measures reconstruction and selects a model. **Test** estimates the fixed model's error.

```python
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/digits.csv")
df = df[df["target"].isin([0, 1, 2])]
X = df.drop(columns="target").to_numpy(dtype=float) / 16
y = df["target"].to_numpy(dtype=int)

X_train, X_rest, y_train, y_rest = train_test_split(
    X, y, test_size=0.4, random_state=2026)
X_val, X_test, y_val, y_test = train_test_split(
    X_rest, y_rest, test_size=0.5, random_state=2026)

full = PCA(svd_solver="full").fit(X_train)
cum = np.cumsum(full.explained_variance_ratio_)
q = int(np.argmax(cum >= 0.90)) + 1    # index 13 means 14 components
pca = PCA(n_components=q, svd_solver="full").fit(X_train)
Z_train = pca.transform(X_train)
Z_val = pca.transform(X_val)
Z_test = pca.transform(X_test)
rebuilt = pca.inverse_transform(Z_val)
R = ((X_val - rebuilt)**2).sum(axis=1).mean()
```

$$
C_k=\frac{\sum_{j=1}^{k}\lambda_j}{\sum_j\lambda_j},
\qquad C_{q-1}<0.90\le C_q.
$$

Choose the first $q$ that reaches 90% cumulative variance. For validation error, sum over pixels first and average over the $m$ images.

$$
R=\frac{1}{m}\sum_{i=1}^{m}\lVert x_i-\hat x_i\rVert^2.
$$

| Check | Result |
|---|---|
| 537 images, 64 pixels each | 322 train · 107 validation · 108 test |
| Variance retained | 13 PCs = 89.47% · **14 PCs = 90.45%** |
| Average squared error per image | **0.494117** · A global `.mean()` divides this by 64 |

## 5. K-means on digits · compare and test

### Select a seed by validation distortion

$$
D=\frac1m\sum_{i=1}^m\min_j\lVert z_i-c_j\rVert^2
$$

**Remember the order** · Sum over features → minimum over centres → mean over images.

```python
from sklearn.cluster import KMeans

def best_run(train, valid):
    models, costs = [], []
    for seed in range(5):
        model = KMeans(n_clusters=3, n_init=1, algorithm="lloyd",
                       random_state=seed).fit(train)
        D2 = squared_distances(valid, model.cluster_centers_)
        models.append(model)
        costs.append(D2.min(axis=1).mean())
    seed = int(np.argmin(costs))
    return models[seed], seed, costs[seed]

model, seed, D_scores = best_run(Z_train, Z_val)
centres = pca.inverse_transform(model.cluster_centers_)
D_pixels = squared_distances(X_val, centres).min(axis=1).mean()
_, _, D_full = best_run(X_train, X_val)
assert np.isclose(D_pixels, D_scores + R)
```

The reconstruction residual is perpendicular to the PCA space. Pythagoras lets us add the **squared** distances.

$$
D_{\mathrm{pixels}}=D_{\mathrm{scores}}+R
\approx 2.300367+0.494117=2.794484.
$$

**Seed 2 wins.** Compare both methods in 64 dimensions. PCA gives **2.794484** versus **2.793246** for direct clustering. The difference is about **0.00124** per image.

### Name clusters on validation, evaluate once on test

```python
groups = model.predict(Z_val)
mapping = {}
for j in range(3):
    votes = np.bincount(y_val[groups == j], minlength=3)
    mapping[j] = int(votes.argmax())      # smaller digit wins ties

pred = np.array([mapping[j] for j in model.predict(Z_test)])
error = np.mean(pred != y_test)
alpha = 0.05
margin = np.sqrt(np.log(2 / alpha) / (2 * len(y_test)))
interval = np.clip([error - margin, error + margin], 0, 1)
```

For a fixed rule and $n$ independent test images, the two-sided Hoeffding interval is

$$
\hat e=\frac{\text{mistakes}}{n},\qquad
h=\sqrt{\frac{\log(2/\alpha)}{2n}},\qquad
[\hat e-h,\ \hat e+h]\cap[0,1].
$$

| Cluster → digit | Test error | 95% interval |
|---|---|---|
| `0 → 0, 1 → 2, 2 → 1` | $19/108=17.59\%$ | **4.52% to 30.66%** |

## Five quick exam checks

1. A disk has radius 1. Which radius encloses 81% of its area?
2. If $v_1$ changes sign, what happens to the score and reconstruction?
3. Why can a point switch groups after a centre update?
4. Each of 64 pixels has squared error 0.01. What is the image's total error?
5. How does quadrupling the test size affect the Hoeffding margin at fixed confidence?

<details>
<summary>Check your answers</summary>

1. $0.81^{1/2}=0.9$.
2. The score changes sign. The two sign changes cancel in $s_i v_1$.
3. The nearest centre can change. In Start A, $(0,0)$ switches from group 1 to 0.
4. $64\times0.01=0.64$.
5. The margin halves because it scales as $1/\sqrt n$.

</details>
