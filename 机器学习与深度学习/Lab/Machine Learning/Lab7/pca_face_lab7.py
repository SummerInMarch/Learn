"""实验 7：PCA 在人脸识别中的应用（Eigenfaces + SVM）。

数据：ORL / AT&T Database of Faces（att_faces.tar.Z），40 个受试者 × 每人 10 张 92×112 灰度图。
任务：每类随机取 5~7 张作训练、其余作测试；先用 PCA 降维，再用 SVM 做人脸识别（判定“这张脸是谁”），
      报告分类准确率随 PCA 投影维数 K 的变化。

运行：
    python pca_face_lab7.py                      # 完整实验（约 1~2 分钟）
    python pca_face_lab7.py --repeats 5 --quick  # 快速跑通
脚本产出 results/metrics.json（全部数值）与 results/*.png（报告插图）。
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = Path(__file__).resolve().parent
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

C_MAIN = "#1d4ed8"
C_ALT = "#dc2626"
C_TRAIN = "#9333ea"


# --------------------------------------------------------------------------- #
# 一、数据：解压 .tar.Z、读取 PGM、组织标签
# --------------------------------------------------------------------------- #
def extract_archive(archive: Path, dest: Path) -> Path:
    """把 Unix compress(.Z) + tar 的 att_faces.tar.Z 解到 dest，返回人脸根目录。"""
    raw = archive.read_bytes()
    if raw[:2] == b"\x1f\x9d":                       # 1f 9d = .Z (LZW) 文件头
        try:
            import unlzw3
        except ImportError as exc:                   # pragma: no cover
            raise SystemExit(
                "缺少 unlzw3，无法解压 .Z。请先执行：pip install unlzw3\n"
                "或手动解压 att_faces.tar.Z，把 orl_faces/att_faces 放成本目录下的 data7/。"
            ) from exc
        payload = unlzw3.unlzw(raw)
    else:                                            # 已是 tar
        payload = raw
    with tarfile.open(fileobj=io.BytesIO(payload)) as tf:
        tf.extractall(dest, filter="data")           # 只写出普通文件，避免路径穿越
    for name in ("orl_faces", "att_faces"):          # 两种常见目录名都试一下
        candidate = dest / name
        if candidate.is_dir():
            return candidate
    # 退化情形：tar 里直接就是 s1/ s2/ ...
    if (dest / "s1").is_dir():
        return dest
    raise SystemExit(f"解压后未找到人脸目录，请检查 {dest}")


def load_faces(root: Path) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """读取全部人脸，返回 X(n×d 的 0~1 灰度向量)、y(0..39 的标签)、单张图像尺寸。"""
    subject_dirs = sorted(
        (p for p in root.iterdir() if p.is_dir() and p.name.startswith("s")
         and p.name[1:].isdigit()),
        key=lambda p: int(p.name[1:]),
    )
    if not subject_dirs:
        raise SystemExit(f"{root} 下没有 s1/s2/... 目录")
    rows: list[np.ndarray] = []
    labels: list[int] = []
    shape: tuple[int, int] | None = None
    for label, folder in enumerate(subject_dirs):
        files = sorted(folder.glob("*.pgm"), key=lambda p: int(p.stem) if p.stem.isdigit() else 0)
        for file in files:
            image = np.asarray(Image.open(file).convert("L"), dtype=np.float64) / 255.0
            shape = image.shape
            rows.append(image.ravel())
            labels.append(label)
    return np.asarray(rows), np.asarray(labels), shape  # type: ignore[return-value]


def split_dataset(
    y: np.ndarray, per_class: int, rng: np.random.Generator, mixed: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """每类随机抽 per_class 张做训练（mixed=True 时每类在 5~7 张之间随机），其余作测试。"""
    train: list[int] = []
    test: list[int] = []
    for label in np.unique(y):
        idx = np.flatnonzero(y == label)
        rng.shuffle(idx)
        take = int(rng.integers(5, 8)) if mixed else per_class
        take = min(take, len(idx) - 1)               # 至少留 1 张做测试
        train.extend(idx[:take].tolist())
        test.extend(idx[take:].tolist())
    return np.asarray(train), np.asarray(test)


# --------------------------------------------------------------------------- #
# 二、PCA：中心化 + SVD（等价于协方差矩阵特征分解，但数值更稳、无需 d×d 矩阵）
# --------------------------------------------------------------------------- #
class PCA:
    """用 SVD 求主成分：X_c = U S Vᵀ，右奇异向量 V 的各列即主成分方向。"""

    def fit(self, x: np.ndarray) -> "PCA":
        self.mean_ = x.mean(axis=0)
        centered = x - self.mean_
        _, singular, vt = np.linalg.svd(centered, full_matrices=False)
        self.components_ = vt                                  # (r, d)，r = min(n, d)
        n = x.shape[0]
        self.explained_variance_ = singular ** 2 / max(n - 1, 1)
        total = self.explained_variance_.sum()
        self.explained_variance_ratio_ = (
            self.explained_variance_ / total if total > 0 else np.zeros_like(singular)
        )
        return self

    @property
    def rank(self) -> int:
        return self.components_.shape[0]

    def transform(self, x: np.ndarray, k: int) -> np.ndarray:
        return (x - self.mean_) @ self.components_[:k].T

    def inverse_transform(self, z: np.ndarray) -> np.ndarray:
        return z @ self.components_[: z.shape[1]] + self.mean_


def k_grid(max_k: int) -> list[int]:
    """低维段密集、高维段稀疏的 K 网格，既看清快速上升段又不丢饱和段。"""
    values = set(range(1, min(31, max_k + 1)))
    values |= set(range(35, min(101, max_k + 1), 5))
    values |= set(range(110, max_k + 1, 10))
    values.add(max_k)
    return sorted(values)


# --------------------------------------------------------------------------- #
# 三、绘图工具
#     图幅按报告中的插入宽度（cm）设计，使图内字号与正文一致（1 cm 图 = 1 cm 版心）
# --------------------------------------------------------------------------- #
def CM(width_cm: float, height_cm: float) -> tuple[float, float]:
    return (width_cm / 2.54, height_cm / 2.54)


def save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    fig.savefig(out_dir / name, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_samples(x: np.ndarray, y: np.ndarray, shape: tuple[int, int], out_dir: Path) -> None:
    """图 1：同一个受试者的 10 张照片 + 10 个不同受试者各一张。"""
    fig, axes = plt.subplots(2, 10, figsize=CM(15.4, 6.2))
    for ax, idx in zip(axes[0], np.flatnonzero(y == 0)[:10]):
        ax.imshow(x[idx].reshape(shape), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"s{y[idx] + 1}", fontsize=7.5)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax, idx in zip(axes[1], [np.flatnonzero(y == c)[0] for c in range(0, 40, 4)]):
        ax.imshow(x[idx].reshape(shape), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"s{y[idx] + 1}", fontsize=7.5)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(w_pad=0.35, h_pad=0.6)
    save(fig, out_dir, "face_samples.png")


def plot_eigenfaces(pca: PCA, shape: tuple[int, int], n_show: int, out_dir: Path) -> None:
    """图 2：平均脸与前 n_show 个主成分（特征脸）。"""
    fig, axes = plt.subplots(3, 6, figsize=CM(13.6, 8.0))
    flat = axes.ravel()
    flat[0].imshow(pca.mean_.reshape(shape), cmap="gray")
    flat[0].set_title("平均脸", fontsize=7.5)
    for i in range(n_show):
        ax = flat[i + 1]
        comp = pca.components_[i].reshape(shape)
        lo, hi = np.percentile(comp, [1, 99])        # 1%/99% 分位拉伸，保留主要结构
        ax.imshow(comp, cmap="gray", vmin=lo, vmax=hi)
        ax.set_title(f"PC{i + 1} ({pca.explained_variance_ratio_[i] * 100:.1f}%)", fontsize=6.8)
    for ax in flat[: n_show + 1]:
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in flat[n_show + 1:]:
        ax.axis("off")
    fig.tight_layout(w_pad=0.35, h_pad=0.5)
    save(fig, out_dir, "eigenfaces.png")


def plot_variance(cum_ratio: np.ndarray, k_star: int, out_dir: Path) -> None:
    """图 3：累计解释方差随 K 的变化。"""
    ks = np.arange(1, len(cum_ratio) + 1)
    fig, ax = plt.subplots(figsize=CM(12.4, 7.0))
    ax.plot(ks, cum_ratio * 100, color=C_MAIN, lw=1.6)
    ax.set_xlabel("主成分个数 K", fontsize=8)
    ax.set_ylabel("累计解释方差 (%)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25)
    for k, dy in ((10, -16), (50, 10), (100, 10), (199, -4)):
        if 1 <= k <= len(cum_ratio):
            y = cum_ratio[k - 1] * 100
            ax.plot([k], [y], "o", color=C_ALT, ms=3.5)
            ax.annotate(f"K={k}: {y:.1f}%", (k, y), textcoords="offset points",
                        xytext=(4, dy), fontsize=6.8, color=C_ALT)
    ax.set_title("训练集上的累计解释方差", fontsize=8.5)
    save(fig, out_dir, "variance_curve.png")


def plot_accuracy_vs_k(curves: dict, out_dir: Path) -> None:
    """图 4：四联图 —— 测试准确率（全区间 / 低维放大）、训练准确率、泛化间隙。"""
    fig, axes = plt.subplots(2, 2, figsize=CM(15.4, 10.4))
    ax_full, ax_zoom, ax_train, ax_gap = axes[0][0], axes[0][1], axes[1][0], axes[1][1]
    colors = {"5": C_MAIN, "6": "#0f766e", "7": C_ALT, "mixed": "#a16207"}
    names = {"5": "5 张/类", "6": "6 张/类", "7": "7 张/类", "mixed": "5~7 张随机"}
    for key, item in curves.items():
        ks = np.asarray(item["k"])
        test = np.asarray(item["test_mean"]) * 100
        train = np.asarray(item["train_mean"]) * 100
        std = np.asarray(item["test_std"]) * 100
        ax_full.plot(ks, test, color=colors[key], lw=1.2, label=names[key])
        ax_full.fill_between(ks, test - std, test + std, color=colors[key], alpha=0.15, lw=0)
        ax_zoom.plot(ks, test, color=colors[key], lw=1.2, label=names[key])
        ax_zoom.fill_between(ks, test - std, test + std, color=colors[key], alpha=0.15, lw=0)
        ax_train.plot(ks, train, color=colors[key], lw=1.2, label=names[key])
        ax_gap.plot(ks, np.where(ks <= 100, train - test, np.nan), color=colors[key], lw=1.2,
                    label=names[key])
    ax_full.set_title("(a) 测试集准确率（全区间）", fontsize=8)
    ax_zoom.set_title("(b) 测试集准确率（K ≤ 60 放大）", fontsize=8)
    ax_train.set_title("(c) 训练集准确率（全区间）", fontsize=8)
    ax_gap.set_title("(d) 泛化间隙 = 训练减测试（K ≤ 100）", fontsize=8)
    for ax in (ax_full, ax_zoom, ax_train, ax_gap):
        ax.set_xlabel("主成分个数 K", fontsize=7.5)
        ax.set_ylabel("准确率 (%)" if ax is not ax_gap else "差值（百分点）", fontsize=7.5)
        ax.tick_params(labelsize=6.5)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6, loc="best")
    ax_full.set_ylim(0, 102)
    ax_zoom.set_xlim(0, 60)
    ax_zoom.set_ylim(40, 102)
    ax_train.set_ylim(0, 102)
    ax_gap.set_xlim(0, 100)
    ax_gap.axhline(0, color="gray", lw=0.8)
    fig.tight_layout(w_pad=1.0, h_pad=1.0)
    save(fig, out_dir, "accuracy_vs_k.png")


def plot_accuracy_vs_m(item: dict, out_dir: Path) -> None:
    """图 5：固定较优 K 时，准确率随每类训练张数的变化。"""
    ms = item["m"]
    fig, ax = plt.subplots(figsize=CM(11.2, 6.6))
    ax.errorbar(ms, np.asarray(item["test_mean"]) * 100, yerr=np.asarray(item["test_std"]) * 100,
                marker="o", color=C_MAIN, capsize=3, lw=1.4, ms=4, label="测试集")
    ax.plot(ms, np.asarray(item["train_mean"]) * 100, marker="s", color=C_TRAIN, lw=1.2, ms=3.5,
            label="训练集")
    ax.set_xlabel("每类训练样本数 m", fontsize=8)
    ax.set_ylabel("准确率 (%)", fontsize=8)
    ax.set_xticks(ms)
    ax.set_ylim(94.0, 101.0)                     # 留出顶部空间，避免训练集 100% 的线被坐标轴切掉
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title(f"每类训练张数与准确率（K = {item['k']}，误差棒为 ±1 标准差）", fontsize=8)
    save(fig, out_dir, "accuracy_vs_m.png")


def plot_method_compare(items: list[dict], out_dir: Path) -> None:
    """图 6：同一划分下不同方法的准确率与表示维数对比。"""
    names = [item["method"] for item in items]
    acc = [item["accuracy_mean"] * 100 for item in items]
    std = [item["accuracy_std"] * 100 for item in items]
    dims = [item["dim"] for item in items]
    fig, ax = plt.subplots(figsize=CM(14.4, 7.2))
    colors = ["#1d4ed8", "#0f766e", "#a16207", "#dc2626", "#6b7280"]
    bars = ax.barh(range(len(names)), acc, xerr=std, color=colors[:len(names)], height=0.62,
                   error_kw={"ecolor": "#374151", "capsize": 2.5, "lw": 0.9})
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([f"{n}\n({d} 维)" for n, d in zip(names, dims)], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_xlabel("测试集准确率 (%)", fontsize=8)
    ax.grid(axis="x", alpha=0.25)
    for bar, value in zip(bars, acc):
        ax.text(value - 1.0, bar.get_y() + bar.get_height() / 2, f"{value:.2f}%",
                va="center", ha="right", fontsize=7.5, color="white", fontweight="bold")
    ax.set_title("各方案的识别准确率（每类 5 张训练，误差棒为 ±1 标准差）", fontsize=8)
    save(fig, out_dir, "method_compare.png")


def run_denoise_compare(x, y, shape, repeats: int, out_dir: Path) -> dict:
    """拓展：高斯平滑抑制扫描噪声后，准确率随 K 的变化。"""
    from scipy.ndimage import gaussian_filter

    curves: dict[str, dict] = {}
    for sigma in (0.0, 1.0):
        data = x if sigma == 0 else gaussian_filter(
            x.reshape(-1, *shape), sigma=(0, sigma, sigma), mode="nearest"
        ).reshape(x.shape[0], -1)
        ks = [k for k in k_grid(200) if k <= 100]
        store: dict[int, list[float]] = {}
        for rep in range(repeats):
            rng = np.random.default_rng(8800 + rep)
            tr, te = split_dataset(y, 5, rng)
            pca = PCA().fit(data[tr])
            z_tr, z_te = pca.transform(data[tr], pca.rank), pca.transform(data[te], pca.rank)
            for k in ks:
                clf = SVC(kernel="linear", C=1.0).fit(z_tr[:, :k], y[tr])
                store.setdefault(k, []).append(float(np.mean(clf.predict(z_te[:, :k]) == y[te])))
        mean = [float(np.mean(store[k])) for k in ks]
        curves["0" if sigma == 0 else "1"] = {
            "sigma": sigma, "k": ks, "test_mean": mean,
            "best_k": ks[int(np.argmax(mean))], "best": max(mean),
        }

    fig, axes = plt.subplots(1, 2, figsize=CM(15.4, 6.2))
    labels = {"0": "原始图像", "1": "高斯平滑 σ=1"}
    styles = {"0": C_ALT, "1": C_MAIN}
    for key, item in curves.items():
        axes[0].plot(item["k"], np.asarray(item["test_mean"]) * 100, color=styles[key], lw=1.3,
                     label=f"{labels[key]}（最优 {item['best'] * 100:.2f}% @K={item['best_k']}）")
        axes[0].plot([item["best_k"]], [item["best"] * 100], "o", color=styles[key], ms=4)
    axes[0].set_xlabel("主成分个数 K", fontsize=7.5)
    axes[0].set_ylabel("测试集准确率 (%)", fontsize=7.5)
    axes[0].set_xlim(0, max(curves["0"]["k"]) + 2)
    axes[0].set_ylim(88, 99)
    axes[0].tick_params(labelsize=6.5)
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=6.2, loc="lower right")
    axes[0].set_title("(a) 两条曲线几乎重合（纵轴已放大到 88~99%）", fontsize=8)

    ks = curves["0"]["k"]
    delta = (np.asarray(curves["1"]["test_mean"]) - np.asarray(curves["0"]["test_mean"])) * 100
    axes[1].axhline(0, color="#374151", lw=0.9)
    axes[1].plot(ks, delta, color=C_MAIN, lw=1.2)
    axes[1].fill_between(ks, delta, 0, color=C_MAIN, alpha=0.15, lw=0)
    axes[1].set_xlabel("主成分个数 K", fontsize=7.5)
    axes[1].set_ylabel("准确率差值（百分点）", fontsize=7.5)
    axes[1].tick_params(labelsize=6.5)
    axes[1].grid(alpha=0.25)
    axes[1].set_xlim(0, max(ks) + 2)
    axes[1].set_title(f"(b) 平滑减原始：均值 {delta.mean():+.2f} 个百分点", fontsize=8)
    fig.tight_layout(w_pad=1.2)
    save(fig, out_dir, "denoise_compare.png")
    return curves


def plot_reconstruction(x, pca: PCA, ks: list[int], shape: tuple[int, int], out_dir: Path,
                        train_index: int, test_candidates: np.ndarray) -> dict:
    """图 8：训练样本（落在主子空间内）与测试样本（在子空间外）在相同 K 下的重构对比。"""
    full = pca.rank
    ratios = []
    for idx in test_candidates:
        rec = pca.inverse_transform(pca.transform(x[idx: idx + 1], full))
        ratios.append(float(np.sum((x[idx] - rec[0]) ** 2) / np.sum((x[idx] - pca.mean_) ** 2)))
    ratios_arr = np.asarray(ratios)
    order = np.argsort(ratios_arr)
    test_index = int(test_candidates[order[len(order) // 2]])
    median_ratio = float(ratios_arr[order[len(order) // 2]])

    rows = [("训练样本", train_index), ("测试样本", test_index)]
    fig, axes = plt.subplots(2, len(ks) + 1, figsize=CM(16.0, 7.0))
    train_mse: list[float] = []
    test_mse: list[float] = []
    for r, (label, index) in enumerate(rows):
        axes[r][0].imshow(x[index].reshape(shape), cmap="gray", vmin=0, vmax=1)
        axes[r][0].set_title("原图", fontsize=6.8)
        axes[r][0].set_ylabel(label, fontsize=6.8)
        axes[r][0].set_xticks([])
        axes[r][0].set_yticks([])
        for ax, k in zip(axes[r][1:], ks):
            kk = min(k, full)
            rec = pca.inverse_transform(pca.transform(x[index: index + 1], kk))
            mse = float(np.mean((rec - x[index]) ** 2))
            (train_mse if r == 0 else test_mse).append(mse)
            ax.imshow(rec.reshape(shape), cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"K={kk}\nMSE={mse * 1e3:.1f}‰", fontsize=6.3)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout(w_pad=0.25, h_pad=0.8)
    save(fig, out_dir, "reconstruction.png")
    return {
        "k": ks,
        "train_mse": train_mse,
        "test_mse": test_mse,
        "test_index": test_index,
        "test_residual_ratio": median_ratio,
        "residual_ratio_pct": [float(np.percentile(ratios_arr, p)) for p in (5, 50, 95)],
    }


def plot_misclassified(x, y, shape, cases: list[dict], out_dir: Path) -> None:
    """图 9：被认错的测试样本。"""
    n = min(len(cases), 8)
    fig, axes = plt.subplots(1, n, figsize=CM(15.4, 5.4))
    for ax, case in zip(np.atleast_1d(axes), cases[:n]):
        ax.imshow(x[case["index"]].reshape(shape), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"真值 s{case['true'] + 1}\n判为 s{case['pred'] + 1}", fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(w_pad=0.3)
    save(fig, out_dir, "misclassified.png")


# --------------------------------------------------------------------------- #
# 四、实验 1：准确率随 K 的变化（核心任务）
# --------------------------------------------------------------------------- #
def run_accuracy_vs_k(x, y, shape, repeats: int, quick: bool) -> tuple[dict, dict]:
    settings = {"5": (5, False), "6": (6, False), "7": (7, False), "mixed": (0, True)}
    if quick:
        settings = {"5": (5, False), "7": (7, False)}
    curves: dict[str, dict] = {}
    extras: dict = {"eigen_space": {}}

    for key, (per_class, mixed) in settings.items():
        test_scores: dict[int, list[float]] = {}
        train_scores: dict[int, list[float]] = {}
        ranks: list[int] = []
        # 先把所有随机划分生成好：混合模式下每类张数不同，n_train 随之变化，
        # K 的上限要取所有划分都成立的公共范围，否则高 K 段只有部分划分有值，均值不可比。
        splits = []
        for rep in range(repeats):
            rng = np.random.default_rng(2026 + rep)
            splits.append(split_dataset(y, per_class, rng, mixed=mixed))
        k_max = min(len(tr) for tr, _ in splits) - 1
        ks = k_grid(min(k_max, 300))
        for rep, (tr, te) in enumerate(splits):
            pca = PCA().fit(x[tr])
            ranks.append(pca.rank)
            z_tr_all = pca.transform(x[tr], pca.rank)
            z_te_all = pca.transform(x[te], pca.rank)
            for k in ks:
                clf = SVC(kernel="linear", C=1.0)
                clf.fit(z_tr_all[:, :k], y[tr])
                test_scores.setdefault(k, []).append(float(np.mean(clf.predict(z_te_all[:, :k]) == y[te])))
                train_scores.setdefault(k, []).append(float(np.mean(clf.predict(z_tr_all[:, :k]) == y[tr])))
            if rep == 0:                              # 首次划分留作画图/分析的基准
                extras["eigen_space"][key] = {
                    "pca": pca, "train": tr, "test": te,
                    "n_train": int(len(tr)), "n_test": int(len(te)),
                }
        ks = sorted(test_scores)
        curves[key] = {
            "k": ks,
            "test_mean": [float(np.mean(test_scores[k])) for k in ks],
            "test_std": [float(np.std(test_scores[k])) for k in ks],
            "train_mean": [float(np.mean(train_scores[k])) for k in ks],
            "n_train": int(len(extras["eigen_space"][key]["train"])),
            "n_test": int(len(extras["eigen_space"][key]["test"])),
            "pca_rank_mean": float(np.mean(ranks)),
        }
        best_i = int(np.argmax(curves[key]["test_mean"]))
        curves[key]["best_k"] = curves[key]["k"][best_i]
        curves[key]["best_test"] = curves[key]["test_mean"][best_i]
        curves[key]["best_train"] = curves[key]["train_mean"][best_i]
        print(f"  m={'5~7(随机)' if mixed else per_class}: 最优 K={curves[key]['best_k']} "
              f"测试准确率={curves[key]['best_test'] * 100:.2f}%")
    return curves, extras


# --------------------------------------------------------------------------- #
# 五、实验 2：每类训练张数的影响；实验 3：方法对比；实验 4：C 的影响
# --------------------------------------------------------------------------- #
def run_accuracy_vs_m(x, y, repeats: int, k: int) -> dict:
    ms = [5, 6, 7, 8, 9]
    out = {"m": ms, "k": k, "test_mean": [], "test_std": [], "train_mean": []}
    for m in ms:
        te_s, tr_s = [], []
        for rep in range(repeats):
            rng = np.random.default_rng(7000 + rep)
            tr, te = split_dataset(y, m, rng)
            pca = PCA().fit(x[tr])
            kk = min(k, pca.rank)
            z_tr, z_te = pca.transform(x[tr], kk), pca.transform(x[te], kk)
            clf = SVC(kernel="linear", C=1.0).fit(z_tr, y[tr])
            te_s.append(float(np.mean(clf.predict(z_te) == y[te])))
            tr_s.append(float(np.mean(clf.predict(z_tr) == y[tr])))
        out["test_mean"].append(float(np.mean(te_s)))
        out["test_std"].append(float(np.std(te_s)))
        out["train_mean"].append(float(np.mean(tr_s)))
        print(f"  m={m}: 测试准确率={np.mean(te_s) * 100:.2f}%")
    return out


def run_method_compare(x, y, repeats: int, k: int) -> list[dict]:
    """同一划分下比较：PCA+线性SVM / PCA+RBF / PCA+1NN / LDA+线性SVM / 原始像素+线性SVM。"""
    methods = ["PCA + 线性 SVM", "PCA + RBF SVM", "PCA + 1-NN", "LDA + 线性 SVM", "原始像素 + 线性 SVM"]
    scores: dict[str, list[float]] = {name: [] for name in methods}
    dims: dict[str, list[int]] = {name: [] for name in methods}
    seconds: dict[str, list[float]] = {name: [] for name in methods}

    for rep in range(repeats):
        rng = np.random.default_rng(9100 + rep)
        tr, te = split_dataset(y, 5, rng)
        pca = PCA().fit(x[tr])
        kk = min(k, pca.rank)
        z_tr, z_te = pca.transform(x[tr], kk), pca.transform(x[te], kk)

        jobs = [
            ("PCA + 线性 SVM", z_tr, z_te, lambda: SVC(kernel="linear", C=1.0)),
            ("PCA + RBF SVM", z_tr, z_te, lambda: SVC(kernel="rbf", C=10.0, gamma="scale")),
            ("PCA + 1-NN", z_tr, z_te, lambda: KNeighborsClassifier(n_neighbors=1)),
            ("原始像素 + 线性 SVM", x[tr], x[te], lambda: SVC(kernel="linear", C=1.0)),
        ]
        for name, a, b, factory in jobs:
            t0 = time.perf_counter()
            clf = factory().fit(a, y[tr])
            acc = float(np.mean(clf.predict(b) == y[te]))
            seconds[name].append(time.perf_counter() - t0)
            scores[name].append(acc)
            dims[name].append(int(a.shape[1]))

        t0 = time.perf_counter()
        lda = LinearDiscriminantAnalysis(solver="svd")
        a = lda.fit_transform(x[tr], y[tr])
        b = lda.transform(x[te])
        clf = SVC(kernel="linear", C=1.0).fit(a, y[tr])
        scores["LDA + 线性 SVM"].append(float(np.mean(clf.predict(b) == y[te])))
        seconds["LDA + 线性 SVM"].append(time.perf_counter() - t0)
        dims["LDA + 线性 SVM"].append(int(a.shape[1]))

    return [
        {
            "method": name,
            "dim": int(round(np.mean(dims[name]))),
            "accuracy_mean": float(np.mean(scores[name])),
            "accuracy_std": float(np.std(scores[name])),
            "seconds": float(np.mean(seconds[name])),
        }
        for name in methods
    ]


def run_c_sensitivity(x, y, repeats: int, k: int) -> list[dict]:
    out = []
    for c in (0.1, 1.0, 10.0, 100.0):
        acc = []
        for rep in range(repeats):
            rng = np.random.default_rng(5200 + rep)
            tr, te = split_dataset(y, 5, rng)
            pca = PCA().fit(x[tr])
            kk = min(k, pca.rank)
            clf = SVC(kernel="linear", C=c).fit(pca.transform(x[tr], kk), y[tr])
            acc.append(float(np.mean(clf.predict(pca.transform(x[te], kk)) == y[te])))
        out.append({"C": c, "accuracy_mean": float(np.mean(acc)), "accuracy_std": float(np.std(acc))})
    return out


def run_misclassified(x, y, shape, k: int, repeats: int) -> tuple[dict, dict]:
    """在若干划分上统计错分受试者对，并保存一次完整预测便于画图。"""
    pair_counts: dict[str, int] = {}
    total = 0
    wrong = 0
    sample: dict | None = None
    best_wrong: list[dict] | None = None

    for rep in range(repeats):
        rng = np.random.default_rng(3100 + rep)
        tr, te = split_dataset(y, 5, rng)
        pca = PCA().fit(x[tr])
        kk = min(k, pca.rank)
        clf = SVC(kernel="linear", C=1.0).fit(pca.transform(x[tr], kk), y[tr])
        pred = clf.predict(pca.transform(x[te], kk))
        total += len(te)
        wrong += int(np.sum(pred != y[te]))
        cases = [
            {"index": int(idx), "true": int(t), "pred": int(p)}
            for idx, t, p in zip(te, y[te], pred) if t != p
        ]
        if sample is None:
            sample = {"global_index": te.tolist(), "true": y[te].tolist(), "pred": pred.tolist()}
        if cases and (best_wrong is None or len(cases) > len(best_wrong)):
            best_wrong = cases
        for t, p in zip(y[te], pred):
            if t != p:
                key = f"s{min(t, p) + 1}-s{max(t, p) + 1}"
                pair_counts[key] = pair_counts.get(key, 0) + 1

    top_pairs = sorted(pair_counts.items(), key=lambda kv: -kv[1])[:8]
    info = {
        "k": k,
        "error_rate": wrong / total if total else 0.0,
        "total_test": total,
        "wrong": wrong,
        "top_pairs": [{"pair": p, "count": c} for p, c in top_pairs],
        "n_pairs": len(pair_counts),
    }
    return info, {"cases": best_wrong or [], "sample": sample or {}}


# --------------------------------------------------------------------------- #
# 三、主流程
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="实验 7：PCA 人脸识别")
    parser.add_argument("--data-dir", default="data7", help="解压后的数据目录")
    parser.add_argument("--archive", default="att_faces.tar.Z", help="原始压缩包")
    parser.add_argument("--output-dir", default="results", help="结果输出目录")
    parser.add_argument("--repeats", type=int, default=10, help="随机划分次数")
    parser.add_argument("--quick", action="store_true", help="只跑 m=5 与 m=7，用于快速验证")
    args = parser.parse_args()

    t_start = time.perf_counter()
    data_dir = (BASE / args.data_dir).resolve()
    out_dir = (BASE / args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] 读取数据 ...")
    root = None
    for name in ("orl_faces", "att_faces"):
        if (data_dir / name).is_dir():
            root = data_dir / name
            break
    if root is None and (data_dir / "s1").is_dir():
        root = data_dir
    if root is None:
        archive = (BASE / args.archive).resolve()
        if not archive.exists():
            raise SystemExit(f"找不到数据：{archive}")
        print(f"      解压 {archive.name} ...")
        root = extract_archive(archive, data_dir)
    x, y, shape = load_faces(root)
    n_subjects = len(np.unique(y))
    print(f"      {x.shape[0]} 张 {shape[0]}×{shape[1]} 图像，{n_subjects} 个受试者，维度 d={x.shape[1]}")

    metrics: dict = {
        "dataset": {
            "n_images": int(x.shape[0]), "n_subjects": int(n_subjects),
            "height": int(shape[0]), "width": int(shape[1]), "dim": int(x.shape[1]),
        },
        "repeats": args.repeats,
    }

    print("[2/5] 绘制样例与特征脸 ...")
    plot_samples(x, y, shape, out_dir)
    base_rng = np.random.default_rng(2026)
    tr0, te0 = split_dataset(y, 5, base_rng)
    pca0 = PCA().fit(x[tr0])
    plot_eigenfaces(pca0, shape, 17, out_dir)
    cum = np.cumsum(pca0.explained_variance_ratio_)
    metrics["variance"] = {
        "rank": int(pca0.rank),
        "cum_ratio": [float(v) for v in cum],
        "k_for": {str(k): float(cum[k - 1]) for k in (5, 10, 20, 30, 50, 80, 100, 150, 199)
                  if k <= len(cum)},
    }
    print(f"      K=30 累计解释方差 {cum[29] * 100:.2f}%，K=100 累计 {cum[99] * 100:.2f}%")

    print("[3/5] 遍历 K 与训练样本数 ...")
    curves, extras = run_accuracy_vs_k(x, y, shape, args.repeats, args.quick)
    metrics["accuracy_vs_k"] = curves
    k_star = int(curves["5"]["best_k"])
    plot_variance(cum, k_star, out_dir)
    plot_accuracy_vs_k(curves, out_dir)

    k_eval = 40
    metrics["accuracy_vs_m"] = run_accuracy_vs_m(x, y, args.repeats, k_eval)
    plot_accuracy_vs_m(metrics["accuracy_vs_m"], out_dir)

    print("[4/5] 方法对比、C 敏感性、去噪、错分分析 ...")
    metrics["method_compare"] = run_method_compare(x, y, max(3, args.repeats // 2), 40)
    plot_method_compare(metrics["method_compare"], out_dir)
    metrics["c_sensitivity"] = run_c_sensitivity(x, y, max(3, args.repeats // 2), k_star)
    metrics["denoise"] = run_denoise_compare(x, y, shape, max(3, args.repeats // 2), out_dir)
    info, wrong_data = run_misclassified(x, y, shape, k_star, args.repeats)
    metrics["misclassified"] = info
    metrics["misclassified_examples"] = [
        {"true": c["true"], "pred": c["pred"]} for c in wrong_data["cases"][:8]
    ]

    print("[5/5] 绘制重构与错分样例 ...")
    recon_ks = [5, 10, 20, 50, 100, 199]
    recon_ks = [k for k in recon_ks if k <= pca0.rank]
    metrics["reconstruction"] = plot_reconstruction(
        x, pca0, recon_ks, shape, out_dir,
        train_index=int(tr0[0]), test_candidates=te0,
    )
    cases = []
    for rep in range(args.repeats):
        rng = np.random.default_rng(3100 + rep)
        tr, te = split_dataset(y, 5, rng)
        pca = PCA().fit(x[tr])
        clf = SVC(kernel="linear", C=1.0).fit(pca.transform(x[tr], k_star), y[tr])
        pred = clf.predict(pca.transform(x[te], k_star))
        cases += [{"index": int(i), "true": int(t), "pred": int(p)}
                  for i, t, p in zip(te, y[te], pred) if t != p]
        if len(cases) >= 8:
            break
    plot_misclassified(x, y, shape, cases, out_dir)

    metrics["timing"] = {"total_seconds": time.perf_counter() - t_start}
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"完成，用时 {metrics['timing']['total_seconds']:.1f} s；结果写入 {out_dir}")


if __name__ == "__main__":
    main()
