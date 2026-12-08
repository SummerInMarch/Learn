"""实验 5：SVM —— 线性软间隔、手写数字识别、RBF 核，以及自实现 SMO（选做拓展）。

运行：
    python svm_lab5.py --data-dir data5 --output-dir results

脚本产出 results/metrics.json（全部数值结果）与 results/*.png（报告插图）。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.svm import SVC, LinearSVC

POS_COLOR = "#dc2626"
NEG_COLOR = "#2563eb"
GRID_SIZE = 240
CJK_FONT = "SimHei"

plt.rcParams["font.sans-serif"] = [CJK_FONT, "Microsoft YaHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False


# --------------------------------------------------------------------------- #
# 数据读取
# --------------------------------------------------------------------------- #
def load_dense(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """读取三列格式的二维数据：前两列特征，最后一列标签（取值 -1 / +1）。"""
    values = np.loadtxt(path, dtype=float)
    return values[:, :2], values[:, 2].astype(float)


def load_sparse_svm(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """读取 libsvm 稀疏文本，把像素索引还原为 28x28=784 维灰度向量。"""
    labels: list[int] = []
    rows: list[np.ndarray] = []
    with path.open("r", encoding="ascii") as stream:
        for line in stream:
            tokens = line.split()
            labels.append(int(float(tokens[0])))
            row = np.zeros(784, dtype=np.float64)
            for item in tokens[1:]:
                index, value = item.split(":", 1)
                index = int(index) - 1
                if 0 <= index < 784:
                    row[index] = float(value) / 255.0
            rows.append(row)
    return np.asarray(rows, dtype=np.float64), np.asarray(labels, dtype=float)


def misclassification_fraction(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true != y_pred))


# --------------------------------------------------------------------------- #
# 绘图工具
# --------------------------------------------------------------------------- #
def plot_boundary(
    ax: plt.Axes,
    decision_fn,
    x: np.ndarray,
    y: np.ndarray,
    title: str,
    fill: bool = False,
) -> None:
    """在二维平面上画出样本与决策边界（decision_fn(x) 的零等值线）。"""
    pad = 0.06 * float(max(np.ptp(x[:, 0]), np.ptp(x[:, 1])))
    x0 = np.linspace(x[:, 0].min() - pad, x[:, 0].max() + pad, GRID_SIZE)
    x1 = np.linspace(x[:, 1].min() - pad, x[:, 1].max() + pad, GRID_SIZE)
    xx, yy = np.meshgrid(x0, x1)
    grid = np.c_[xx.ravel(), yy.ravel()]
    zz = decision_fn(grid).reshape(xx.shape)
    if fill:
        ax.contourf(xx, yy, zz, levels=[-np.inf, 0, np.inf], alpha=0.12,
                    colors=(NEG_COLOR, POS_COLOR))
    ax.contour(xx, yy, zz, levels=[0], colors="black", linewidths=1.6)
    ax.contour(xx, yy, zz, levels=[-1, 1], colors="black", linewidths=0.7, linestyles="--")
    for label, color, marker in ((1.0, POS_COLOR, "^"), (-1.0, NEG_COLOR, "o")):
        mask = y == label
        ax.scatter(x[mask, 0], x[mask, 1], s=13, c=color, marker=marker,
                   label=f"y={int(label)}", edgecolors="none")
    ax.set_title(title)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.grid(alpha=0.2)


# --------------------------------------------------------------------------- #
# 第一部分：二维数据集的线性 SVM
# --------------------------------------------------------------------------- #
def run_2d_experiments(data_dir: Path, out_dir: Path) -> dict:
    metrics: dict = {"datasets": {}}
    c_values = [0.01, 0.1, 1.0, 10.0, 100.0]
    for dataset_id in (1, 2):
        x_train, y_train = load_dense(data_dir / f"training_{dataset_id}.txt")
        x_test, y_test = load_dense(data_dir / f"test_{dataset_id}.txt")
        c_metrics = []
        fig, axes = plt.subplots(1, len(c_values), figsize=(18, 3.6), constrained_layout=True)
        for ax, c_value in zip(axes, c_values):
            model = SVC(C=c_value, kernel="linear")
            model.fit(x_train, y_train)
            train_error = misclassification_fraction(y_train, model.predict(x_train))
            test_error = misclassification_fraction(y_test, model.predict(x_test))
            margin = 2.0 / float(np.linalg.norm(model.coef_[0]))
            c_metrics.append({
                "C": c_value,
                "train_error": train_error,
                "test_error": test_error,
                "margin_width": margin,
                "support_vectors": int(np.sum(model.n_support_)),
            })
            plot_boundary(
                ax, model.decision_function, x_train, y_train,
                f"C={c_value:g}\n测试错误率 {test_error:.3f}，SV={int(np.sum(model.n_support_))}",
                fill=True,
            )
        fig.suptitle(f"线性 SVM 在数据集 {dataset_id} 上的决策边界（随 C 变化）")
        fig.savefig(out_dir / f"linear_dataset_{dataset_id}_C_grid.png", dpi=170)
        plt.close(fig)
        best = min(c_metrics, key=lambda item: item["test_error"])
        metrics["datasets"][str(dataset_id)] = {
            "c_metrics": c_metrics,
            "best_test_C": best["C"],
        }
    return metrics


# --------------------------------------------------------------------------- #
# 第二部分：手写数字识别
# --------------------------------------------------------------------------- #
def run_digit_experiments(data_dir: Path, out_dir: Path) -> dict:
    x_train, y_train = load_sparse_svm(data_dir / "train-01-images.svm")
    x_test, y_test = load_sparse_svm(data_dir / "test-01-images.svm")

    # ---- (0) 数据样例：label=+1 表示数字 1，label=-1 表示数字 0 ----
    fig, axes = plt.subplots(2, 4, figsize=(8.6, 4.8), constrained_layout=True)
    for row, lbl in enumerate((1.0, -1.0)):
        idx = np.flatnonzero(y_train == lbl)[:4]
        for col in range(4):
            k = int(idx[col])
            ax = axes[row, col]
            ax.imshow(x_train[k].reshape(28, 28), cmap="gray_r", vmin=0, vmax=1)
            ax.set_title(f"标签 {int(lbl)}（数字 {1 if lbl > 0 else 0}）", fontsize=9)
            ax.axis("off")
    fig.savefig(out_dir / "digit_samples.png", dpi=170)
    plt.close(fig)

    # ---- (1) C 扫描 + 硬间隔近似 ----
    c_values = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
    c_metrics = []
    models: dict[float, SVC] = {}
    for c_value in c_values:
        model = SVC(C=c_value, kernel="linear", cache_size=2048)
        model.fit(x_train, y_train)
        models[c_value] = model
        c_metrics.append({
            "C": c_value,
            "train_error": misclassification_fraction(y_train, model.predict(x_train)),
            "test_error": misclassification_fraction(y_test, model.predict(x_test)),
            "support_vectors": int(np.sum(model.n_support_)),
        })

    hard_model = SVC(C=1e6, kernel="linear", cache_size=2048)
    hard_model.fit(x_train, y_train)
    hard_train_pred = hard_model.predict(x_train)
    hard_test_pred = hard_model.predict(x_test)

    # ---- (2) 低 C 下的训练误分类样本 ----
    low_c = 0.01
    low_model = models[low_c]
    low_train_pred = low_model.predict(x_train)
    low_train_dec = low_model.decision_function(x_train)
    mis_idx = np.flatnonzero(low_train_pred != y_train)
    show = mis_idx[:6]
    fig, axes = plt.subplots(2, 3, figsize=(9.0, 6.4), constrained_layout=True)
    for ax, k in zip(axes.ravel(), show):
        ax.imshow(x_train[k].reshape(28, 28), cmap="gray_r", vmin=0, vmax=1)
        true_digit = 1 if y_train[k] > 0 else 0
        pred_digit = 1 if low_train_pred[k] > 0 else 0
        ax.set_title(f"样本 #{k}：真实 {true_digit} → 预测 {pred_digit}\n"
                     f"决策值 {low_train_dec[k]:+.3f}", fontsize=9)
        ax.axis("off")
    for ax in axes.ravel()[len(show):]:
        ax.axis("off")
    fig.suptitle(f"C={low_c} 时训练集上的误分类样本（共 {len(mis_idx)} 个）")
    fig.savefig(out_dir / "digit_misclassified.png", dpi=170)
    plt.close(fig)

    # ---- (3) C 与错误率的关系 ----
    fig, ax = plt.subplots(figsize=(7.0, 4.4), constrained_layout=True)
    cs = [item["C"] for item in c_metrics]
    ax.semilogx(cs, [item["train_error"] * 100 for item in c_metrics], "o-", label="训练错误率 (%)")
    ax.semilogx(cs, [item["test_error"] * 100 for item in c_metrics], "s-", label="测试错误率 (%)")
    ax.set_xlabel("C（对数坐标）")
    ax.set_ylabel("错误率 (%)")
    ax.set_title("手写数字识别：正则化参数 C 与错误率")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(out_dir / "digit_C_curve.png", dpi=170)
    plt.close(fig)

    return {
        "samples": {"train": int(len(y_train)), "test": int(len(y_test))},
        "label_meaning": {"1": "数字 1", "-1": "数字 0"},
        "hard_margin_C": 1e6,
        "hard_margin_train_error": misclassification_fraction(y_train, hard_train_pred),
        "hard_margin_test_error": misclassification_fraction(y_test, hard_test_pred),
        "hard_margin_test_misclassified": int(np.sum(hard_test_pred != y_test)),
        "hard_margin_support_vectors": int(np.sum(hard_model.n_support_)),
        "c_metrics": c_metrics,
        "low_c_misclassified": {
            "C": low_c,
            "count": int(len(mis_idx)),
            "indices": [int(i) for i in mis_idx],
        },
        "best_train_C": min(c_metrics, key=lambda item: item["train_error"])["C"],
        "best_test_C": min(c_metrics, key=lambda item: item["test_error"])["C"],
    }


# --------------------------------------------------------------------------- #
# 第三部分：非线性 SVM（RBF 核）
# --------------------------------------------------------------------------- #
def run_rbf_experiments(data_dir: Path, out_dir: Path) -> dict:
    x, y = load_dense(data_dir / "training_3.text")

    # ---- (1) 先判断数据集是否线性可分 ----
    lin = LinearSVC(C=1e4, max_iter=200000, dual=False)
    lin.fit(x, y)
    lin_error = misclassification_fraction(y, lin.predict(x))
    fig, ax = plt.subplots(figsize=(6.4, 5.2), constrained_layout=True)
    plot_boundary(ax, lambda g: lin.decision_function(g), x, y,
                  f"线性 SVM 拟合 training_3：训练错误率 {lin_error:.2%}", fill=True)
    ax.legend(fontsize=8, loc="best")
    fig.savefig(out_dir / "rbf_linear_check.png", dpi=170)
    plt.close(fig)

    # ---- (2) 不同 gamma 的 RBF 决策边界（不使用轮廓填充）----
    gammas = [1.0, 10.0, 100.0, 1000.0]
    gamma_metrics = []
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 8.2), constrained_layout=True)
    for ax, gamma in zip(axes.ravel(), gammas):
        model = SVC(C=1.0, kernel="rbf", gamma=gamma)
        model.fit(x, y)
        error = misclassification_fraction(y, model.predict(x))
        gamma_metrics.append({
            "gamma": gamma,
            "train_error": error,
            "support_vectors": int(np.sum(model.n_support_)),
        })
        plot_boundary(ax, model.decision_function, x, y,
                      f"γ={gamma:g}，训练错误率 {error:.2%}，SV={int(np.sum(model.n_support_))}",
                      fill=False)
    fig.suptitle("RBF 核在不同 γ 下的决策边界（无轮廓填充）")
    fig.savefig(out_dir / "rbf_gamma_boundaries.png", dpi=170)
    plt.close(fig)

    return {
        "linear_separable": bool(lin_error == 0.0),
        "linear_train_error": lin_error,
        "gamma_metrics": gamma_metrics,
    }


# --------------------------------------------------------------------------- #
# 第四部分（拓展）：自实现 SMO
# --------------------------------------------------------------------------- #
class SMOClassifier:
    """Platt 序列最小优化（Sequential Minimal Optimization）。

    完全用 NumPy 实现，不调用任何 QP 求解器，仅做 KKT 条件驱动的成对 α 更新。
    求解的对偶问题：
        max_a  sum(a_i) - 1/2 sum_ij y_i y_j a_i a_j K(x_i, x_j)
        s.t.   0 <= a_i <= C,  sum_i a_i y_i = 0
    """

    def __init__(self, C: float = 1.0, kernel: str = "linear", gamma: float = 1.0,
                 tol: float = 1e-3, max_updates: int = 200000):
        self.C = float(C)
        self.kernel = kernel
        self.gamma = float(gamma)
        self.tol = float(tol)
        self.max_updates = int(max_updates)
        self.alpha: np.ndarray | None = None
        self.b = 0.0
        self.X: np.ndarray | None = None
        self.y: np.ndarray | None = None
        self.trace: list[float] = []
        self.passes_run = 0
        self.updates = 0
        self.optimality_gap = float("inf")
        self.fit_time = 0.0

    # -- 核函数 ---------------------------------------------------------- #
    def _gram(self, X: np.ndarray) -> np.ndarray:
        if self.kernel == "linear":
            return X @ X.T
        sq = np.einsum("ij,ij->i", X, X)
        d2 = sq[:, None] + sq[None, :] - 2.0 * (X @ X.T)
        np.maximum(d2, 0.0, out=d2)
        return np.exp(-self.gamma * d2)

    def _cross(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        if self.kernel == "linear":
            return A @ B.T
        sa = np.einsum("ij,ij->i", A, A)
        sb = np.einsum("ij,ij->i", B, B)
        d2 = sa[:, None] + sb[None, :] - 2.0 * (A @ B.T)
        np.maximum(d2, 0.0, out=d2)
        return np.exp(-self.gamma * d2)

    # -- 训练 ------------------------------------------------------------ #
    def fit(self, X: np.ndarray, y: np.ndarray) -> "SMOClassifier":
        start = time.perf_counter()
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        m = X.shape[0]
        dtype = np.float32 if m > 4000 else np.float64   # 大样本用单精度省内存
        K = self._gram(X).astype(dtype, copy=False)
        Kdiag = np.diag(K).astype(np.float64)

        alpha = np.zeros(m, dtype=np.float64)
        b = 0.0
        kernel_sum = np.zeros(m, dtype=np.float64)       # K @ (alpha * y)，不含 b
        E = kernel_sum + b - y                           # 误差缓存 E_i = f(x_i) - y_i
        updates = 0
        trace: list[float] = []
        gap = float("inf")
        C = self.C
        tol = self.tol

        while updates < self.max_updates:
            # I_up：还可以增大 alpha 的样本；I_low：还可以减小 alpha 的样本
            up = ((y > 0) & (alpha < C - 1e-12)) | ((y < 0) & (alpha > 1e-12))
            lower = ((y > 0) & (alpha > 1e-12)) | ((y < 0) & (alpha < C - 1e-12))
            if not up.any() or not lower.any():
                gap = 0.0
                break
            # 一阶：取 I_up 中 E 最小的 i
            i = int(np.argmin(np.where(up, E, np.inf)))
            Ei = E[i]
            yi = y[i]
            ai = alpha[i]
            diffs = np.where(lower, E, -np.inf) - Ei
            gap = float(diffs.max())
            if gap <= tol:                                # KKT 条件在容差内满足
                break
            # 二阶：在 I_low 中取使目标下降量 (E_j-E_i)^2 / (2*quad) 最大的 j
            quad = Kdiag[i] + Kdiag - 2.0 * K[i]          # = ||phi_i - phi_j||^2 >= 0
            ok = lower & (diffs > 0) & (quad > 1e-12)
            if not ok.any():
                break
            gain = np.where(ok, diffs * diffs / np.maximum(quad, 1e-12), -1.0)
            moved = False
            best = int(np.argmax(gain))
            tries = [best]
            if gain[best] > 0.0:
                # 若首选 j 因约束盒退化而没有实际位移，再退到目标下降量次大的几个 j
                tries += [int(t) for t in np.argpartition(-gain, 7)[:7] if int(t) != best]
            for j in tries:
                if gain[j] <= 0.0:
                    break
                yj = y[j]
                aj = alpha[j]
                if yi != yj:
                    lo = max(0.0, aj - ai)
                    hi = min(C, C + aj - ai)
                else:
                    lo = max(0.0, ai + aj - C)
                    hi = min(C, ai + aj)
                if lo >= hi:
                    continue
                aj_new = aj + yj * (Ei - E[j]) / quad[j]  # 一维子问题的解析最优解
                aj_new = min(max(aj_new, lo), hi)         # 投影回 [L, H]
                if abs(aj_new - aj) < 1e-10:
                    continue
                ai_new = ai + yi * yj * (aj - aj_new)     # 由 sum a_i y_i = 0 推出
                dai = ai_new - ai
                daj = aj_new - aj
                # 更新阈值 b
                b1 = b - Ei - yi * dai * K[i, i] - yj * daj * K[i, j]
                b2 = b - E[j] - yi * dai * K[i, j] - yj * daj * K[j, j]
                if 0.0 < ai_new < C:
                    b = b1
                elif 0.0 < aj_new < C:
                    b = b2
                else:
                    b = 0.5 * (b1 + b2)
                alpha[i] = ai_new
                alpha[j] = aj_new
                # 增量维护核和，并刷新误差缓存（E 必须包含偏置 b）
                kernel_sum += (dai * yi) * K[:, i] + (daj * yj) * K[:, j]
                E = kernel_sum + (b - y)
                updates += 1
                ay = alpha * y
                trace.append(float(np.sum(alpha) - 0.5 * float(ay @ kernel_sum)))
                moved = True
                break
            if not moved:
                break

        self.alpha = alpha
        self.b = float(b)
        self.X = X
        self.y = y
        self.trace = trace
        self.passes_run = len(trace)
        self.updates = updates
        self.optimality_gap = gap
        self.fit_time = time.perf_counter() - start
        return self

    # -- 预测 ------------------------------------------------------------ #
    @property
    def support_mask(self) -> np.ndarray:
        return self.alpha > 1e-8

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        mask = self.support_mask
        coef = (self.alpha * self.y)[mask]
        return self._cross(X, self.X[mask]) @ coef + self.b

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(self.decision_function(X) >= 0, 1.0, -1.0)


def run_smo_experiments(data_dir: Path, out_dir: Path, digit_limit: int = 0) -> dict:
    """用自实现 SMO 复现线性 SVM 与 RBF 核，并与 sklearn(libsvm) 的标准 QP 结果对拍。"""
    report: dict = {"two_dimensional": {}, "digits": {}}

    # ---- (1) 二维数据集：线性核 + RBF 核 ----
    cases = [
        ("dataset_1", "training_1.txt", "test_1.txt", "linear", 1.0, 1.0),
        ("dataset_2", "training_2.txt", "test_2.txt", "linear", 1.0, 1.0),
        ("dataset_3_rbf", "training_3.text", None, "rbf", 1.0, 100.0),
    ]
    for name, train_file, test_file, kernel, C, gamma in cases:
        x_train, y_train = load_dense(data_dir / train_file)
        smo = SMOClassifier(C=C, kernel=kernel, gamma=gamma).fit(x_train, y_train)
        skl = SVC(C=C, kernel=kernel, gamma=gamma).fit(x_train, y_train)
        entry = {
            "C": C,
            "kernel": kernel,
            "gamma": gamma if kernel == "rbf" else None,
            "smo_train_error": misclassification_fraction(y_train, smo.predict(x_train)),
            "sklearn_train_error": misclassification_fraction(y_train, skl.predict(x_train)),
            "smo_support_vectors": int(smo.support_mask.sum()),
            "sklearn_support_vectors": int(np.sum(skl.n_support_)),
            "smo_updates": smo.updates,
            "smo_seconds": smo.fit_time,
            "smo_optimality_gap": smo.optimality_gap,
            "smo_bias": smo.b,
            "sklearn_bias": float(skl.intercept_[0]),
        }
        if test_file is not None:
            x_test, y_test = load_dense(data_dir / test_file)
            entry["smo_test_error"] = misclassification_fraction(y_test, smo.predict(x_test))
            entry["sklearn_test_error"] = misclassification_fraction(y_test, skl.predict(x_test))
            entry["prediction_agreement"] = float(np.mean(smo.predict(x_test) == skl.predict(x_test)))
        else:
            entry["prediction_agreement"] = float(np.mean(smo.predict(x_train) == skl.predict(x_train)))
            fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.9), constrained_layout=True)
            plot_boundary(axes[0], smo.decision_function, x_train, y_train,
                          f"自实现 SMO（γ={gamma:g}）", fill=False)
            plot_boundary(axes[1], skl.decision_function, x_train, y_train,
                          f"sklearn / libsvm（γ={gamma:g}）", fill=False)
            fig.suptitle("RBF 核决策边界：自实现 SMO 与标准 QP 求解器对比")
            fig.savefig(out_dir / "smo_boundary_compare.png", dpi=170)
            plt.close(fig)
        report["two_dimensional"][name] = entry

    # ---- (2) 手写数字：线性核 ----
    x_train, y_train = load_sparse_svm(data_dir / "train-01-images.svm")
    x_test, y_test = load_sparse_svm(data_dir / "test-01-images.svm")
    if digit_limit and digit_limit < len(y_train):
        rng = np.random.default_rng(0)
        pos = np.flatnonzero(y_train > 0)
        neg = np.flatnonzero(y_train < 0)
        keep_pos = rng.choice(pos, size=digit_limit // 2, replace=False)
        keep_neg = rng.choice(neg, size=digit_limit - digit_limit // 2, replace=False)
        keep = np.sort(np.concatenate([keep_pos, keep_neg]))
        x_smo, y_smo = x_train[keep], y_train[keep]
        full = False
    else:
        x_smo, y_smo = x_train, y_train
        full = True

    smo_digit = SMOClassifier(C=1.0, kernel="linear").fit(x_smo, y_smo)
    skl_digit = SVC(C=1.0, kernel="linear", cache_size=2048).fit(x_smo, y_smo)
    smo_test_pred = smo_digit.predict(x_test)
    skl_test_pred = skl_digit.predict(x_test)
    report["digits"] = {
        "samples_used": int(len(y_smo)),
        "full_dataset": bool(full),
        "C": 1.0,
        "smo_train_error": misclassification_fraction(y_smo, smo_digit.predict(x_smo)),
        "smo_test_error": misclassification_fraction(y_test, smo_test_pred),
        "sklearn_train_error": misclassification_fraction(y_smo, skl_digit.predict(x_smo)),
        "sklearn_test_error": misclassification_fraction(y_test, skl_test_pred),
        "smo_test_misclassified": int(np.sum(smo_test_pred != y_test)),
        "sklearn_test_misclassified": int(np.sum(skl_test_pred != y_test)),
        "smo_support_vectors": int(smo_digit.support_mask.sum()),
        "sklearn_support_vectors": int(np.sum(skl_digit.n_support_)),
        "smo_updates": smo_digit.updates,
        "smo_seconds": smo_digit.fit_time,
        "smo_optimality_gap": smo_digit.optimality_gap,
        "smo_bias": smo_digit.b,
        "sklearn_bias": float(skl_digit.intercept_[0]),
        "prediction_agreement_test": float(np.mean(smo_test_pred == skl_test_pred)),
    }

    # ---- (3) SMO 收敛曲线 ----
    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    ax.plot(range(1, len(smo_digit.trace) + 1), smo_digit.trace, "-", color="#0f766e")
    ax.set_xlabel("工作集更新次数（每次更新一对 α）")
    ax.set_ylabel("对偶目标函数值")
    ax.set_title("自实现 SMO 的收敛过程（手写数字训练集）")
    ax.grid(alpha=0.25)
    fig.savefig(out_dir / "smo_convergence.png", dpi=170)
    plt.close(fig)

    return report


# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data5"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--smo-digits-limit", type=int, default=0,
                        help="SMO 在数字集上使用的训练样本数，0 表示全部 12665 个")
    parser.add_argument("--skip-smo", action="store_true", help="跳过拓展实验（SMO）")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_metrics: dict = {
        "linear": run_2d_experiments(args.data_dir, args.output_dir),
        "digits": run_digit_experiments(args.data_dir, args.output_dir),
        "rbf": run_rbf_experiments(args.data_dir, args.output_dir),
    }
    if not args.skip_smo:
        all_metrics["smo"] = run_smo_experiments(args.data_dir, args.output_dir, args.smo_digits_limit)

    (args.output_dir / "metrics.json").write_text(
        json.dumps(all_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(all_metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
