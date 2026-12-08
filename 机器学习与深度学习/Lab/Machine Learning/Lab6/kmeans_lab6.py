"""实验 6：K-Means —— 用 16 种颜色压缩图像。

运行：
    python kmeans_lab6.py --data-dir data6/ex8Data --output-dir results

脚本产出：
    results/metrics.json        全部数值结果（报告中的数字均可回溯到这里）
    results/*.png               报告插图（图 1 ~ 图 10）
    results/bird_kmeans.tiff    用 16 种颜色重建的 538x538 大图（题目要求保存）
    results/bird_kmeans_palette.tiff  同一结果的 16 色调色板存储版，用于对比实际存档体积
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
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import Rectangle
from PIL import Image
from scipy.cluster.vq import kmeans2
from sklearn.cluster import KMeans as SkKMeans
from sklearn.metrics import adjusted_rand_score

CJK_FONT = "SimHei"
plt.rcParams["font.sans-serif"] = [CJK_FONT, "Microsoft YaHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200

ACCENT = "#dc2626"
BASE = "#2563eb"
CHUNK = 1 << 16
MAX_ITERS = 200     # 迭代上限；讲义给出的收敛区间是 30~100 次，这里留足余量以便观察真实收敛点


# --------------------------------------------------------------------------- #
# 图像读取与距离计算
# --------------------------------------------------------------------------- #
def load_image(path: Path) -> np.ndarray:
    """读入 RGB 图像，返回 (H, W, 3) 的 uint8 数组。"""
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def flatten(img: np.ndarray) -> np.ndarray:
    """把 (H, W, 3) 展平成 (H*W, 3) 的样本矩阵，每行是一个像素的 RGB 向量。"""
    return img.reshape(-1, 3).astype(np.float64)


def squared_distances(x: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """分块计算 ||x_i - mu_j||^2，避免 (m, k) 距离矩阵一次性占满内存。

    用 ||a-b||^2 = ||a||^2 - 2a·b + ||b||^2 展开后做矩阵乘法，比三重循环快两个数量级。
    """
    m = x.shape[0]
    out = np.empty((m, centroids.shape[0]), dtype=np.float64)
    c_norm = np.einsum("ij,ij->i", centroids, centroids)
    for start in range(0, m, CHUNK):
        block = x[start:start + CHUNK]
        x_norm = np.einsum("ij,ij->i", block, block)
        d2 = x_norm[:, None] + c_norm[None, :] - 2.0 * (block @ centroids.T)
        np.maximum(d2, 0.0, out=d2)  # 浮点误差可能给出极小的负值
        out[start:start + CHUNK] = d2
    return out


def assign_labels(x: np.ndarray, centroids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """把每个像素分配给最近的聚类中心，返回 (标签, 到该中心的平方距离)。"""
    d2 = squared_distances(x, centroids)
    labels = d2.argmin(axis=1)
    return labels, d2[np.arange(d2.shape[0]), labels]


def reconstruct(x: np.ndarray, centroids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """用聚类中心替换每个像素，返回 (重建后的样本矩阵, 标签)。"""
    labels, _ = assign_labels(x, centroids)
    return centroids[labels], labels


def psnr(mse: float) -> float:
    """8 bit 图像的峰值信噪比（峰值 255）。"""
    return float(10.0 * np.log10(255.0 ** 2 / max(mse, 1e-12)))


# --------------------------------------------------------------------------- #
# 手写 K-Means（Lloyd 算法）
# --------------------------------------------------------------------------- #
class KMeansScratch:
    """按实验讲义实现的 K-Means：随机取 k 个像素做初值，交替执行
    “分配最近中心”与“用簇内均值更新中心”，直到中心不再显著移动。

    与讲义第 3 步对应：只对非空簇更新均值，空簇保留上一轮的中心，
    避免 0/0 的除零错误。
    """

    def __init__(
        self,
        n_clusters: int = 16,
        init: str = "random",
        max_iters: int = 100,
        tol: float = 1e-2,
        n_init: int = 1,
        random_state: int = 0,
    ) -> None:
        self.n_clusters = int(n_clusters)
        self.init = init
        self.max_iters = int(max_iters)
        self.tol = float(tol)
        self.n_init = int(n_init)
        self.random_state = int(random_state)
        self.centroids_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.history_: list[float] = []
        self.shifts_: list[float] = []
        self.changes_: list[int] = []
        self.n_iter_ = 0
        self.empty_hits_ = 0

    # -- 初始化 ------------------------------------------------------------- #
    def _init_centroids(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self.init == "random":
            # 讲义第 1 步：从原图中随机抽取 k 个像素颜色作为初始均值
            idx = rng.choice(x.shape[0], self.n_clusters, replace=False)
            return x[idx].copy()
        if self.init != "kmeans++":
            raise ValueError(f"未知的初始化方式: {self.init}")
        # k-means++：第一个中心随机取，之后按 D(x)^2 的概率抽样，使初始中心尽量分散
        n = x.shape[0]
        centers = np.empty((self.n_clusters, x.shape[1]), dtype=np.float64)
        centers[0] = x[rng.integers(n)]
        closest = np.einsum("ij,ij->i", x - centers[0], x - centers[0])
        for c in range(1, self.n_clusters):
            total = closest.sum()
            if total <= 0:  # 所有像素都与已有中心重合
                centers[c] = x[rng.integers(n)]
            else:
                centers[c] = x[rng.choice(n, p=closest / total)]
            delta = np.einsum("ij,ij->i", x - centers[c], x - centers[c])
            closest = np.minimum(closest, delta)
        return centers

    # -- 单次运行 ----------------------------------------------------------- #
    def _fit_once(self, x: np.ndarray, rng: np.random.Generator) -> dict:
        k = self.n_clusters
        centroids = self._init_centroids(x, rng)
        history: list[float] = []
        shifts: list[float] = []
        changes: list[int] = []
        empty_hits = 0
        prev_labels: np.ndarray | None = None
        labels = np.zeros(x.shape[0], dtype=np.int64)

        it = 0
        for it in range(1, self.max_iters + 1):
            labels, d2 = assign_labels(x, centroids)
            history.append(float(d2.mean()))  # 目标函数：每像素平均平方误差
            changes.append(int(np.sum(labels != prev_labels)) if prev_labels is not None
                           else int(x.shape[0]))

            counts = np.bincount(labels, minlength=k)
            sums = np.zeros_like(centroids)
            np.add.at(sums, labels, x)  # 按簇累加像素，避免 Python 层循环
            new_centroids = centroids.copy()
            nonempty = counts > 0
            new_centroids[nonempty] = sums[nonempty] / counts[nonempty, None]
            empty_hits += int((~nonempty).sum())  # 本轮空簇个数（讲义提醒的除零来源）

            shift = float(np.linalg.norm(new_centroids - centroids, axis=1).max())
            centroids = new_centroids
            shifts.append(shift)
            prev_labels = labels
            if shift < self.tol and it >= 2:  # 中心不再显著移动 → 收敛
                break

        labels, d2 = assign_labels(x, centroids)
        objective = float(d2.mean())
        if objective < history[-1] - 1e-12:
            history.append(objective)
            changes.append(int(np.sum(labels != prev_labels)))
        return {
            "centroids": centroids,
            "labels": labels,
            "objective": objective,
            "sse": float(d2.sum()),
            "n_iter": int(it),
            "empty_hits": int(empty_hits),
            "history": history,
            "shifts": shifts,
            "changes": changes,
            "counts": np.bincount(labels, minlength=k),
        }

    def fit(self, x: np.ndarray) -> "KMeansScratch":
        rng = np.random.default_rng(self.random_state)
        best: dict | None = None
        self.restarts_: list[float] = []
        for _ in range(self.n_init):
            run = self._fit_once(x, rng)
            self.restarts_.append(float(run["objective"]))
            if best is None or run["objective"] < best["objective"]:
                best = run
        assert best is not None
        self.centroids_ = best["centroids"]
        self.labels_ = best["labels"]
        self.history_ = best["history"]
        self.shifts_ = best["shifts"]
        self.changes_ = best["changes"]
        self.n_iter_ = best["n_iter"]
        self.empty_hits_ = best["empty_hits"]
        self.objective_ = best["objective"]
        self.sse_ = best["sse"]
        self.counts_ = best["counts"]
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return assign_labels(x, self.centroids_)[0]


# --------------------------------------------------------------------------- #
# 绘图工具
# --------------------------------------------------------------------------- #
def show_rgb(ax: plt.Axes, img: np.ndarray, title: str) -> None:
    ax.imshow(img, interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    fig.savefig(out_dir / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plain_log(ax: plt.Axes, which: str = "y") -> None:
    """对数轴改用普通数字刻度标签。

    SimHei 没有 U+2212 字形，matplotlib 默认的对数刻度走 mathtext 会丢掉负指数里的负号
    （10^-2 显示成 10^2），因此这里统一换成 "0.01 / 1 / 100" 这样的纯文本标签。
    """
    axis = ax.yaxis if which == "y" else ax.xaxis
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(FuncFormatter(lambda v, _: ""))


def hex_of(color) -> str:
    return "#%02x%02x%02x" % tuple(int(round(c)) for c in color)


# --------------------------------------------------------------------------- #
# 第一部分：数据观察
# --------------------------------------------------------------------------- #
def run_image_overview(small: np.ndarray, large: np.ndarray, out_dir: Path) -> dict:
    xs, xl = flatten(small), flatten(large)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4), constrained_layout=True)
    show_rgb(axes[0], large, f"bird_large.tiff  {large.shape[1]}×{large.shape[0]}，{len(xl):,} 个像素")
    show_rgb(axes[1], small, f"bird_small.tiff  {small.shape[1]}×{small.shape[0]}，{len(xs):,} 个像素")
    save(fig, out_dir, "fig01_original.png")

    return {
        "small_shape": list(small.shape),
        "large_shape": list(large.shape),
        "small_pixels": int(len(xs)),
        "large_pixels": int(len(xl)),
        "small_unique_colors": int(np.unique(small.reshape(-1, 3), axis=0).shape[0]),
        "large_unique_colors": int(np.unique(large.reshape(-1, 3), axis=0).shape[0]),
        "small_rgb_mean": [round(float(v), 2) for v in xs.mean(axis=0)],
        "small_rgb_std": [round(float(v), 2) for v in xs.std(axis=0)],
    }


def run_pixel_space(small: np.ndarray, centroids: np.ndarray,
                    out_dir: Path, n_show: int = 4000, seed: int = 7) -> None:
    """把像素画在 RGB 立方体里，直观看“颜色聚类”到底在做什么。"""
    xs = flatten(small)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(xs), size=min(n_show, len(xs)), replace=False)

    fig = plt.figure(figsize=(10.6, 4.6), constrained_layout=True)
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    ax3.scatter(xs[idx, 0], xs[idx, 1], xs[idx, 2], c=xs[idx] / 255.0, s=5, alpha=0.35,
                edgecolors="none")
    ax3.scatter(centroids[:, 0], centroids[:, 1], centroids[:, 2], c=centroids / 255.0,
                s=150, edgecolors="black", linewidths=0.8, depthshade=False)
    ax3.set_xlabel("R", fontsize=8)
    ax3.set_ylabel("G", fontsize=8)
    ax3.set_zlabel("B", fontsize=8)
    ax3.set_title(f"像素在 RGB 空间中的分布（随机抽取 {len(idx):,} 个点）与 16 个聚类中心", fontsize=9)
    ax3.tick_params(labelsize=7)

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.scatter(xs[idx, 0], xs[idx, 2], c=xs[idx] / 255.0, s=4, alpha=0.5, edgecolors="none")
    ax2.scatter(centroids[:, 0], centroids[:, 2], c=centroids / 255.0, s=140,
                edgecolors="black", linewidths=0.9, marker="X", zorder=3)
    ax2.set_xlabel("R")
    ax2.set_ylabel("B")
    ax2.set_title("R–B 平面的投影（×为 16 个聚类中心）", fontsize=9)
    ax2.grid(alpha=0.2)
    save(fig, out_dir, "fig02_pixel_space.png")


# --------------------------------------------------------------------------- #
# 第二部分：小图上的 K-Means（k = 16）
# --------------------------------------------------------------------------- #
def run_kmeans16(small: np.ndarray, out_dir: Path, seed: int = 0) -> dict:
    xs = flatten(small)
    model = KMeansScratch(n_clusters=16, init="random", max_iters=MAX_ITERS, tol=1e-2,
                          n_init=5, random_state=seed)
    t0 = time.perf_counter()
    model.fit(xs)
    seconds = time.perf_counter() - t0

    # 收敛曲线
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.6), constrained_layout=True)
    hist = np.asarray(model.history_)
    axes[0].plot(np.arange(1, len(hist) + 1), hist, "-o", ms=3.5, color=ACCENT, lw=1.6)
    axes[0].set_xlabel("迭代次数")
    axes[0].set_ylabel("目标函数  平均平方误差")
    axes[0].set_title(f"目标函数随迭代单调下降（{model.n_iter_} 次迭代收敛）", fontsize=9)
    axes[0].grid(alpha=0.25)
    axes[0].annotate(f"初值 {hist[0]:.1f}", xy=(1, hist[0]), xytext=(4, hist[0] * 0.92),
                     fontsize=8, color="#4b5563")
    axes[0].annotate(f"终值 {hist[-1]:.2f}", xy=(len(hist), hist[-1]),
                     xytext=(max(2, len(hist) - 12), hist[-1] * 1.55), fontsize=8, color="#4b5563")

    axes[1].semilogy(np.arange(1, len(model.shifts_) + 1), model.shifts_, "-s", ms=3,
                     color=BASE, lw=1.5, label="中心最大位移")
    axes[1].axhline(1e-2, ls="--", color="#6b7280", lw=1, label="收敛阈值 0.01")
    plain_log(axes[1], "y")
    axes[1].set_xlabel("迭代次数")
    axes[1].set_ylabel("聚类中心的最大移动距离（RGB 单位）")
    axes[1].set_title("聚类中心位移量（对数坐标）", fontsize=9)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25, which="both")
    save(fig, out_dir, "fig03_convergence.png")

    # 调色板与簇大小
    centroids = model.centroids_
    order = np.argsort(-model.counts_)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 4)
    ax.invert_yaxis()
    ax.axis("off")
    for rank, j in enumerate(order):
        r, c = divmod(rank, 4)
        color = hex_of(centroids[j])
        ax.add_patch(Rectangle((c + 0.04, r + 0.04), 0.92, 0.92, facecolor=color,
                               edgecolor="#111827", lw=0.8))
        lum = 0.299 * centroids[j, 0] + 0.587 * centroids[j, 1] + 0.114 * centroids[j, 2]
        txt = "white" if lum < 140 else "#111827"
        ax.text(c + 0.5, r + 0.42, f"μ{rank}", ha="center", va="center", fontsize=9, color=txt)
        ax.text(c + 0.5, r + 0.72, f"({centroids[j,0]:.0f},{centroids[j,1]:.0f},{centroids[j,2]:.0f})",
                ha="center", va="center", fontsize=6.5, color=txt)
        ax.text(c + 0.5, r + 0.24, f"{model.counts_[j]:,} px", ha="center", va="center",
                fontsize=7, color=txt)
    ax.set_title("16 个聚类中心的颜色（按像素数从多到少排列）", fontsize=9)

    ax = axes[1]
    ax.barh(np.arange(16), model.counts_[order][::-1], color=[hex_of(centroids[j]) for j in order][::-1],
            edgecolor="#111827", lw=0.5)
    ax.set_yticks(np.arange(16))
    ax.set_yticklabels([f"μ{15 - i}" for i in range(16)], fontsize=7)
    ax.set_xlabel("分配到该中心的像素数")
    ax.set_title(f"各簇像素数（共 {int(model.counts_.sum()):,} 个像素）", fontsize=9)
    ax.grid(axis="x", alpha=0.25)
    save(fig, out_dir, "fig04_palette.png")

    # 小图重建对比
    rebuilt = centroids[model.labels_].reshape(small.shape)
    rebuilt_u8 = np.clip(np.rint(rebuilt), 0, 255).astype(np.uint8)
    mse_small = float(np.mean((small.astype(np.float64) - rebuilt_u8.astype(np.float64)) ** 2))
    diff = np.abs(small.astype(np.int16) - rebuilt_u8.astype(np.int16)).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.5), constrained_layout=True)
    show_rgb(axes[0], small, f"原图  13 930 种颜色")
    show_rgb(axes[1], rebuilt_u8, "重建图  16 种颜色")
    axes[2].imshow(diff, cmap="magma", vmin=0, vmax=60)
    axes[2].set_title("原图与重建图的差值绝对值（0~60 灰阶）", fontsize=9)
    axes[2].set_xticks([])
    axes[2].set_yticks([])
    save(fig, out_dir, "fig05_small_reconstruction.png")

    return {
        "n_clusters": 16,
        "n_init": 5,
        "restarts": [round(v, 3) for v in model.restarts_],
        "n_iter": model.n_iter_,
        "empty_hits": model.empty_hits_,
        "history": [round(float(v), 2) for v in model.history_],
        "objective_start": round(float(model.history_[0]), 2),
        "objective_final": round(float(model.objective_), 2),
        "sse_final": round(float(model.sse_), 2),
        "rmse_final": round(float(np.sqrt(model.objective_)), 3),
        "seconds": round(seconds, 3),
        "centroids": [[round(float(v), 2) for v in c] for c in centroids],
        "counts": [int(c) for c in model.counts_],
        "min_count": int(model.counts_.min()),
        "max_count": int(model.counts_.max()),
        "mse_small": round(mse_small, 3),
        "psnr_small": round(psnr(mse_small), 2),
        "unique_colors_rebuilt": int(np.unique(rebuilt_u8.reshape(-1, 3), axis=0).shape[0]),
    }


# --------------------------------------------------------------------------- #
# 第三部分：把 16 种颜色套到大图上
# --------------------------------------------------------------------------- #
def run_large_recoloring(small: np.ndarray, large: np.ndarray, centroids: np.ndarray,
                         out_dir: Path) -> dict:
    xl = flatten(large)
    rebuilt, labels = reconstruct(xl, centroids)
    rebuilt_u8 = np.clip(np.rint(rebuilt), 0, 255).astype(np.uint8).reshape(large.shape)

    mse = float(np.mean((large.astype(np.float64) - rebuilt_u8.astype(np.float64)) ** 2))
    unique_after = int(np.unique(rebuilt_u8.reshape(-1, 3), axis=0).shape[0])

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.7), constrained_layout=True)
    show_rgb(axes[0], large, "原图  24 bit  145 776 种颜色")
    show_rgb(axes[1], rebuilt_u8, "K-Means 压缩图  16 种颜色")
    save(fig, out_dir, "fig06_large_result.png")

    # 局部放大：直接对比 4 倍最近邻放大的细节块
    h, w = large.shape[:2]
    y0, x0, size = int(h * 0.30), int(w * 0.55), 90
    crop_a = large[y0:y0 + size, x0:x0 + size]
    crop_b = rebuilt_u8[y0:y0 + size, x0:x0 + size]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.3), constrained_layout=True)
    show_rgb(axes[0], np.repeat(np.repeat(crop_a, 4, 0), 4, 1), "原图局部（4×最近邻放大）")
    show_rgb(axes[1], np.repeat(np.repeat(crop_b, 4, 0), 4, 1), "压缩图同一位置：出现色块（伪轮廓）")
    save(fig, out_dir, "fig07_zoom_detail.png")

    # 落盘：题目要求的 RGB 版本 + 16 色调色板版本
    tiff = out_dir / "bird_kmeans.tiff"
    Image.fromarray(rebuilt_u8).save(tiff)
    pal_img = Image.fromarray(rebuilt_u8).quantize(colors=16, method=Image.Quantize.MEDIANCUT)
    pal_path = out_dir / "bird_kmeans_palette.tiff"
    pal_img.save(pal_path)

    n_px = large.shape[0] * large.shape[1]
    return {
        "mse": round(mse, 3),
        "psnr": round(psnr(mse), 2),
        "unique_colors_after": unique_after,
        "max_abs_error": int(np.abs(large.astype(np.int16) - rebuilt_u8.astype(np.int16)).max()),
        "label_counts": [int(c) for c in np.bincount(labels, minlength=len(centroids))],
        "needed_colors_in_large": int((np.bincount(labels, minlength=len(centroids)) > 0).sum()),
        "raw_bytes": int(n_px * 3),
        "indexed_bytes": int(np.ceil(n_px * 0.5) + len(centroids) * 3),
        "compression_ratio": round(n_px * 3 / (np.ceil(n_px * 0.5) + len(centroids) * 3), 2),
        "tiff_bytes": int(tiff.stat().st_size),
        "palette_tiff_bytes": int(pal_path.stat().st_size),
        "original_large_bytes": None,
        "crop": [x0, y0, size],
    }


# --------------------------------------------------------------------------- #
# 第四部分：聚类数 k 的影响
# --------------------------------------------------------------------------- #
def run_k_sweep(small: np.ndarray, large: np.ndarray, out_dir: Path,
                ks: tuple[int, ...] = (2, 4, 8, 16, 32, 64)) -> dict:
    xs, xl = flatten(small), flatten(large)
    rows = []
    gallery = {}
    for k in ks:
        model = KMeansScratch(n_clusters=k, init="kmeans++", max_iters=MAX_ITERS, tol=1e-2,
                              n_init=5, random_state=0)
        t0 = time.perf_counter()
        model.fit(xs)
        cost = time.perf_counter() - t0
        rebuilt, _ = reconstruct(xl, model.centroids_)
        rebuilt_u8 = np.clip(np.rint(rebuilt), 0, 255).astype(np.uint8).reshape(large.shape)
        mse = float(np.mean((large.astype(np.float64) - rebuilt_u8.astype(np.float64)) ** 2))
        n_px = large.shape[0] * large.shape[1]
        indexed = np.ceil(n_px * np.ceil(np.log2(k)) / 8) + 3 * k
        rows.append({
            "k": k,
            "objective": round(float(model.objective_), 3),
            "sse": round(float(model.sse_), 2),
            "n_iter": model.n_iter_,
            "mse_large": round(mse, 3),
            "psnr": round(psnr(mse), 2),
            "bits_per_pixel": int(np.ceil(np.log2(k))),
            "compression_ratio": round(n_px * 3 / indexed, 2),
            "seconds": round(cost, 3),
            "min_count": int(model.counts_.min()),
        })
        gallery[k] = rebuilt_u8

    pos = np.arange(len(rows))
    labels = [str(r["k"]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), constrained_layout=True)
    ax = axes[0]
    ax.plot(pos, [r["objective"] for r in rows], "-o", color=ACCENT, label="平均平方误差")
    ax.set_yscale("log")
    plain_log(ax, "y")
    ax.set_xticks(pos)
    ax.set_xticklabels(labels)
    ax.set_xlabel("聚类数 k")
    ax.set_ylabel("目标函数（每像素平均平方误差，对数轴）")
    ax.set_title("失真随 k 的下降：k 翻倍换来的收益越来越小", fontsize=9)
    ax.grid(alpha=0.25, which="both")
    ax2 = ax.twinx()
    ax2.plot(pos, [r["psnr"] for r in rows], "-s", color=BASE, ms=4, label="大图 PSNR")
    ax2.set_ylabel("大图 PSNR (dB)", color=BASE)
    ax2.tick_params(axis="y", colors=BASE)
    lines = ax.get_lines() + ax2.get_lines()
    ax.set_ylim(80, 9000)
    ax2.set_ylim(14.5, 32)
    ax.legend(lines, ["平均平方误差", "大图 PSNR"], fontsize=8, loc="lower left")

    ax = axes[1]
    ax.plot(pos, [r["compression_ratio"] for r in rows], "-^", color="#059669")
    ax.set_xticks(pos)
    ax.set_xticklabels(labels)
    ax.set_xlabel("聚类数 k")
    ax.set_ylabel("理论压缩比（相对 24 bit）")
    ax.set_title("调色板索引存储下的压缩比", fontsize=9)
    ax.set_ylim(2.5, 27)
    ax.grid(alpha=0.25)
    for i, r in enumerate(rows):
        ax.annotate(f"{r['compression_ratio']:.1f}×", (i, r["compression_ratio"]),
                    textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5)
    save(fig, out_dir, "fig08_k_sweep.png")

    fig, axes = plt.subplots(2, 3, figsize=(10.6, 7.2), constrained_layout=True)
    for ax, k in zip(axes.ravel(), ks):
        row = next(r for r in rows if r["k"] == k)
        show_rgb(ax, gallery[k], f"k = {k}   PSNR {row['psnr']:.2f} dB   压缩比 {row['compression_ratio']:.1f}×")
    save(fig, out_dir, "fig09_k_gallery.png")
    return {"ks": list(ks), "rows": rows}


# --------------------------------------------------------------------------- #
# 第五部分：初始化的影响（局部最优）
# --------------------------------------------------------------------------- #
def run_init_study(small: np.ndarray, out_dir: Path, n_seeds: int = 20) -> dict:
    xs = flatten(small)
    results = {"random": [], "kmeans++": []}
    iters = {"random": [], "kmeans++": []}
    for init in ("random", "kmeans++"):
        for seed in range(n_seeds):
            model = KMeansScratch(n_clusters=16, init=init, max_iters=MAX_ITERS, tol=1e-2,
                                  n_init=1, random_state=seed)
            model.fit(xs)
            results[init].append(float(model.objective_))
            iters[init].append(int(model.n_iter_))

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.5), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.1, 1, 1]})
    ax = axes[0]
    data = [results["random"], results["kmeans++"]]
    bp = ax.boxplot(data, widths=0.45, patch_artist=True, tick_labels=["随机取 16 个像素", "k-means++"],
                    medianprops={"color": "black", "lw": 1.2})
    for patch, color in zip(bp["boxes"], ("#fca5a5", "#93c5fd")):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
    rng = np.random.default_rng(0)
    for pos, values in enumerate(data, start=1):
        ax.scatter(pos + rng.uniform(-0.12, 0.12, len(values)), values, s=14, color="#1f2937",
                   zorder=3, alpha=0.8)
    ax.set_ylabel("收敛后的目标函数")
    ax.set_title(f"{n_seeds} 次独立运行的最终失真（k = 16）", fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    ax.hist(results["random"], bins=8, color="#fca5a5", edgecolor="#7f1d1d", alpha=0.9,
            label="随机初始化")
    ax.axvline(min(results["kmeans++"]), ls="--", color=BASE, lw=1.4,
               label=f"k-means++ 最好值 {min(results['kmeans++']):.2f}")
    ax.set_xlabel("目标函数")
    ax.set_ylabel("出现次数")
    ax.set_title("随机初始化的结果分布", fontsize=8.5)
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25)

    # 多次重启（n_init）能把结果拉回来多少：取前 n 次运行的最小值
    ax = axes[2]
    restarts = np.arange(1, n_seeds + 1)
    for init, color, label in (("random", ACCENT, "随机初始化"), ("kmeans++", BASE, "k-means++")):
        best = np.minimum.accumulate(np.asarray(results[init]))
        ax.step(restarts, best, where="post", color=color, lw=1.6, label=label)
    ax.set_xlabel("重启次数 n_init")
    ax.set_ylabel("前 n 次中的最好目标函数")
    ax.set_title("重启次数与最终失真的关系", fontsize=8.5)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    save(fig, out_dir, "fig10_init_study.png")

    return {
        "n_seeds": n_seeds,
        "random": {"min": round(min(results["random"]), 3), "median": round(float(np.median(results["random"])), 3),
                   "max": round(max(results["random"]), 3),
                   "std": round(float(np.std(results["random"])), 3),
                   "gap_pct": round(100 * (max(results["random"]) / min(results["random"]) - 1), 2),
                   "hit_cap": int(sum(1 for v in iters["random"] if v >= MAX_ITERS)),
                   "iters_median": int(np.median(iters["random"])),
                   "values": [round(v, 3) for v in results["random"]],
                   "iters": iters["random"]},
        "kmeans++": {"min": round(min(results["kmeans++"]), 3), "median": round(float(np.median(results["kmeans++"])), 3),
                     "max": round(max(results["kmeans++"]), 3),
                     "std": round(float(np.std(results["kmeans++"])), 3),
                     "gap_pct": round(100 * (max(results["kmeans++"]) / min(results["kmeans++"]) - 1), 2),
                     "hit_cap": int(sum(1 for v in iters["kmeans++"] if v >= MAX_ITERS)),
                     "iters_median": int(np.median(iters["kmeans++"])),
                     "values": [round(v, 3) for v in results["kmeans++"]],
                     "iters": iters["kmeans++"]},
        "best_of_n": {
            "random_best": round(float(min(results["random"])), 3),
            "random_worst": round(float(max(results["random"])), 3),
            "kmeanspp_best": round(float(min(results["kmeans++"])), 3),
            "kmeanspp_worst": round(float(max(results["kmeans++"])), 3),
        },
    }


# --------------------------------------------------------------------------- #
# 第六部分：与 sklearn 对比、直接在大图上聚类
# --------------------------------------------------------------------------- #
def run_cross_check(small: np.ndarray, large: np.ndarray, out_dir: Path) -> dict:
    xs = flatten(small)
    ref = SkKMeans(n_clusters=16, init="k-means++", n_init=10, max_iter=300,
                   random_state=0, tol=1e-6).fit(xs)
    mine = KMeansScratch(n_clusters=16, init="kmeans++", max_iters=MAX_ITERS, tol=1e-2,
                         n_init=10, random_state=0).fit(xs)
    ari = float(adjusted_rand_score(ref.labels_, mine.labels_))
    # 中心集合的一致性：每个手写中心到最近 sklearn 中心的距离
    d = np.linalg.norm(mine.centroids_[:, None, :] - ref.cluster_centers_[None, :, :], axis=2)
    match = d.min(axis=1)

    # 直接在大图像上跑 K-Means（1 次 k-means++ 初始化）
    xl = flatten(large)
    t0 = time.perf_counter()
    big = KMeansScratch(n_clusters=16, init="kmeans++", max_iters=60, tol=1e-2,
                        n_init=1, random_state=0).fit(xl)
    big_cost = time.perf_counter() - t0
    rb, _ = reconstruct(xl, big.centroids_)
    big_mse = float(np.mean((xl - rb) ** 2))
    dbig = np.linalg.norm(big.centroids_[:, None, :] - mine.centroids_[None, :, :], axis=2)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), constrained_layout=True)
    ax = axes[0]
    ax.hist(match, bins=12, color="#93c5fd", edgecolor="#1e3a8a")
    ax.set_xlabel("手写实现的中心到最近 sklearn 中心的 RGB 欧氏距离")
    ax.set_ylabel("中心个数")
    ax.set_title(f"16 个聚类中心逐一对应（最大偏差 {match.max():.2f}）", fontsize=9)
    ax.grid(alpha=0.25)
    ax = axes[1]
    idx = np.argsort(mine.centroids_[:, 0] + 2 * mine.centroids_[:, 1] + 3 * mine.centroids_[:, 2])
    ax.scatter(mine.centroids_[idx, 0], mine.centroids_[idx, 2], s=110, marker="o",
               facecolors=[hex_of(c) for c in mine.centroids_[idx]], edgecolors="black",
               label="手写实现")
    ax.scatter(ref.cluster_centers_[idx, 0], ref.cluster_centers_[idx, 2], s=44, marker="x",
               color=ACCENT, label="sklearn")
    ax.set_xlabel("R")
    ax.set_ylabel("B")
    ax.set_title("两种实现得到的调色板几乎重合", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    save(fig, out_dir, "fig11_cross_check.png")

    # 第三方实现复核：scipy 的 kmeans2（不同代码路径）
    rng_state = np.random.get_state()
    np.random.seed(0)
    c2, _ = kmeans2(xs, 16, minit="++", iter=100)
    np.random.set_state(rng_state)
    rb2, _ = reconstruct(xl, c2)
    scipy_psnr = round(psnr(float(np.mean((xl - rb2) ** 2))), 2)

    # 中位切分（median cut）量化：MSE 更差，但保色能力更强，用作对照
    med = Image.fromarray(large).quantize(colors=16, method=Image.Quantize.MEDIANCUT).convert("RGB")
    med_mse = float(np.mean((xl - np.asarray(med, dtype=np.float64).reshape(-1, 3)) ** 2))

    return {
        "scipy_psnr": scipy_psnr,
        "median_cut_psnr": round(psnr(med_mse), 2),
        "sklearn_objective": round(float(ref.inertia_ / xs.shape[0]), 3),
        "sklearn_iters": int(ref.n_iter_),
        "mine_objective": round(float(mine.objective_), 3),
        "objective_gap": round(float(mine.objective_ - ref.inertia_ / xs.shape[0]), 4),
        "ari": round(ari, 4),
        "max_center_distance": round(float(match.max()), 3),
        "mean_center_distance": round(float(match.mean()), 3),
        "large_direct_objective": round(float(big.objective_), 3),
        "large_direct_iters": int(big.n_iter_),
        "large_direct_seconds": round(big_cost, 2),
        "large_direct_psnr": round(psnr(big_mse), 2),
        "large_direct_max_center_distance": round(float(dbig.min(axis=1).max()), 2),
        "large_direct_mean_center_distance": round(float(dbig.min(axis=1).mean()), 2),
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="实验 6：K-Means 图像颜色压缩")
    parser.add_argument("--data-dir", default="data6/ex8Data")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-extra", action="store_true", help="跳过初始化研究与交叉验证，快速出图")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    small = load_image(data_dir / "bird_small.tiff")
    large = load_image(data_dir / "bird_large.tiff")
    metrics: dict = {}

    print("[1/6] 读取图像 ...")
    metrics["images"] = run_image_overview(small, large, out_dir)

    print("[2/6] 在小图像上运行 K-Means (k=16) ...")
    metrics["kmeans16"] = run_kmeans16(small, out_dir, seed=args.seed)
    centroids = np.array(metrics["kmeans16"]["centroids"], dtype=np.float64)
    run_pixel_space(small, centroids, out_dir)

    print("[3/6] 把 16 种颜色套到大图像 ...")
    metrics["large"] = run_large_recoloring(small, large, centroids, out_dir)
    metrics["large"]["original_large_bytes"] = int((data_dir / "bird_large.tiff").stat().st_size)

    print("[4/6] 扫描聚类数 k ...")
    metrics["k_sweep"] = run_k_sweep(small, large, out_dir)

    if not args.skip_extra:
        print("[5/6] 初始化方式对比 ...")
        metrics["init"] = run_init_study(small, out_dir)
        print("[6/6] 与 sklearn 对拍、大图直接聚类 ...")
        metrics["cross_check"] = run_cross_check(small, large, out_dir)

    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成：结果写入 {out_dir.resolve()}")


if __name__ == "__main__":
    main()
