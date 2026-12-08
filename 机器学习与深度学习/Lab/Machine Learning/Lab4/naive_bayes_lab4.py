"""实验 4：离散特征朴素贝叶斯分类。

运行：python naive_bayes_lab4.py --data-dir data4 --output-dir results
实现最大似然估计，不加入拉普拉斯平滑；子集实验使用固定随机种子保证可复现。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix


class CategoricalNaiveBayesMLE:
    """离散特征朴素贝叶斯的最大似然估计实现。"""

    def fit(self, x: np.ndarray, y: np.ndarray, feature_cardinalities: list[int]) -> "CategoricalNaiveBayesMLE":
        self.feature_cardinalities = feature_cardinalities
        self.classes_ = np.arange(int(y.max()) + 1)
        self.class_counts_ = np.bincount(y, minlength=len(self.classes_)).astype(float)
        self.class_log_prior_ = np.full(len(self.classes_), -np.inf)
        present = self.class_counts_ > 0
        self.class_log_prior_[present] = np.log(self.class_counts_[present] / len(y))
        self.log_prob_ = []
        for feature_index, cardinality in enumerate(feature_cardinalities):
            table = np.zeros((len(self.classes_), cardinality), dtype=float)
            for class_value in self.classes_:
                mask = y == class_value
                counts = np.bincount(x[mask, feature_index], minlength=cardinality).astype(float)
                if mask.any():
                    table[class_value] = counts / counts.sum()
            with np.errstate(divide="ignore"):
                self.log_prob_.append(np.log(table))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        scores = np.repeat(self.class_log_prior_[None, :], len(x), axis=0)
        for feature_index, table in enumerate(self.log_prob_):
            scores += table[:, x[:, feature_index]].T
        return np.argmax(scores, axis=1).astype(int)


def load_dataset(path: Path) -> tuple[np.ndarray, np.ndarray]:
    values = np.loadtxt(path, dtype=int)
    return values[:, :8], values[:, 8]


def plot_class_distribution(y_train: np.ndarray, y_test: np.ndarray, output: Path) -> None:
    classes = np.arange(5)
    width = 0.38
    fig, ax = plt.subplots(figsize=(6.5, 4.0), constrained_layout=True)
    ax.bar(classes - width / 2, np.bincount(y_train, minlength=5), width, label="train")
    ax.bar(classes + width / 2, np.bincount(y_test, minlength=5), width, label="test")
    ax.set_xlabel("class")
    ax.set_ylabel("number of samples")
    ax.set_title("Nursery class distribution")
    ax.set_xticks(classes)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, output: Path) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(5))
    fig, ax = plt.subplots(figsize=(5.4, 4.6), constrained_layout=True)
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_title("Full-training MLE Naive Bayes confusion matrix")
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    for row in range(5):
        for col in range(5):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center", color="black")
    fig.colorbar(image, ax=ax, shrink=0.8)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def subset_experiment(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, y_test: np.ndarray, cardinalities: list[int]) -> list[dict]:
    sizes = [50, 100, 200, 500, 1000, 2000, 5000, len(y_train)]
    repeats = 10
    rng = np.random.default_rng(20261020)
    results = []
    for size in sizes:
        accuracies = []
        for _ in range(repeats):
            indices = rng.choice(len(y_train), size=size, replace=False)
            model = CategoricalNaiveBayesMLE().fit(x_train[indices], y_train[indices], cardinalities)
            accuracies.append(float(accuracy_score(y_test, model.predict(x_test))))
        results.append({"size": int(size), "mean_accuracy": float(np.mean(accuracies)), "std_accuracy": float(np.std(accuracies, ddof=0)), "min_accuracy": float(np.min(accuracies)), "max_accuracy": float(np.max(accuracies))})
    return results


def plot_subset_accuracy(results: list[dict], output: Path) -> None:
    sizes = np.asarray([row["size"] for row in results])
    means = np.asarray([row["mean_accuracy"] for row in results])
    stds = np.asarray([row["std_accuracy"] for row in results])
    fig, ax = plt.subplots(figsize=(7.0, 4.3), constrained_layout=True)
    ax.errorbar(sizes, means, yerr=stds, fmt="o-", capsize=4, label="mean ± std (10 random subsets)")
    ax.set_xscale("log")
    ax.set_xlabel("training subset size (log scale)")
    ax.set_ylabel("test accuracy")
    ax.set_ylim(0.0, 1.02)
    ax.set_title("Naive Bayes accuracy versus training-set size")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data4"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    x_train, y_train = load_dataset(args.data_dir / "training_data.txt")
    x_test, y_test = load_dataset(args.data_dir / "test_data.txt")
    cardinalities = [int(max(x_train[:, i].max(), x_test[:, i].max()) + 1) for i in range(x_train.shape[1])]
    full_model = CategoricalNaiveBayesMLE().fit(x_train, y_train, cardinalities)
    train_pred = full_model.predict(x_train)
    test_pred = full_model.predict(x_test)
    subset_results = subset_experiment(x_train, y_train, x_test, y_test, cardinalities)
    plot_class_distribution(y_train, y_test, args.output_dir / "class_distribution.png")
    plot_confusion(y_test, test_pred, args.output_dir / "confusion_matrix.png")
    plot_subset_accuracy(subset_results, args.output_dir / "subset_accuracy.png")
    metrics = {
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "feature_cardinalities": cardinalities,
        "class_counts_train": np.bincount(y_train, minlength=5).tolist(),
        "class_counts_test": np.bincount(y_test, minlength=5).tolist(),
        "full_train_accuracy": float(accuracy_score(y_train, train_pred)),
        "full_test_accuracy": float(accuracy_score(y_test, test_pred)),
        "subset_repeats": 10,
        "random_seed": 20261020,
        "subset_results": subset_results,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
