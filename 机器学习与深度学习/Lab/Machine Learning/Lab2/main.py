import os
import numpy as np

from logistic import probability_not_admitted

from optimizers import (
    gradient_descent,
    newton_method
)

from visualization import (
    plot_original_data,
    plot_loss_curve,
    plot_decision_boundary
)


# ============================================================
# 实验参数
# ============================================================

EPSILON = 1e-6

GD_ALPHA = 0.001

GD_MAX_ITER = 200000

NEWTON_ITER = 10


# ============================================================
# 读取数据
# ============================================================

def load_data():

    x = np.loadtxt(
        "ex2x.dat"
    )

    y = np.loadtxt(
        "ex2y.dat"
    )

    # 添加 x0 = 1
    X = np.column_stack(
        (
            np.ones(len(y)),
            x
        )
    )

    return x, X, y


# ============================================================
# 主程序
# ============================================================

def main():

    # 创建图片输出目录
    os.makedirs(
        "results",
        exist_ok=True
    )

    # --------------------------------------------------------
    # 1. 读取数据
    # --------------------------------------------------------

    x, X, y = load_data()

    print("=" * 60)
    print("Data Information")
    print("=" * 60)

    print("x shape:", x.shape)
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    print()


    # --------------------------------------------------------
    # 2. 原始数据图
    # --------------------------------------------------------

    plot_original_data(
        x,
        y,
        "results/original_data.png"
    )

    print(
        "Saved: results/original_data.png"
    )


    # --------------------------------------------------------
    # 3. Gradient Descent
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("Gradient Descent")
    print("=" * 60)

    gd_result = gradient_descent(
        X,
        y,
        alpha=GD_ALPHA,
        epsilon=EPSILON,
        max_iter=GD_MAX_ITER
    )

    gd_theta = gd_result["theta"]

    print(
        "Learning rate:",
        GD_ALPHA
    )

    print(
        "Converged iteration:",
        gd_result["convergence_iter"]
    )

    print(
        "Final theta:"
    )

    print(
        gd_theta
    )

    print(
        "Final loss:",
        gd_result["final_loss"]
    )

    print(
        "Final delta loss:",
        gd_result["delta_loss"]
    )

    gd_probability = probability_not_admitted(
        gd_theta,
        20,
        80
    )

    print(
        "P(not admitted | Exam1=20, Exam2=80):",
        gd_probability
    )

    # Loss 曲线

    plot_loss_curve(
        gd_result["loss_history"],
        "Gradient Descent Loss",
        "results/gradient_descent_loss.png"
    )

    # 决策边界

    plot_decision_boundary(
        x,
        y,
        gd_theta,
        "Gradient Descent Decision Boundary",
        "results/gradient_descent_boundary.png"
    )


    # --------------------------------------------------------
    # 4. Newton Method
    # --------------------------------------------------------

    newton_result = newton_method(
        X,
        y,
        epsilon=EPSILON,
        max_iter=NEWTON_ITER
    )

    newton_theta = newton_result["theta"]

    print()
    print("=" * 60)
    print("Newton Method Result")
    print("=" * 60)

    print(
        "First convergence iteration:",
        newton_result["convergence_iter"]
    )

    theta_history = newton_result[
        "theta_history"
    ]

    loss_history = newton_result[
        "loss_history"
    ]

    # --------------------------------------------------------
    # 比较 Newton 第 5 次和第 10 次
    # --------------------------------------------------------

    print()
    print("Theta after iteration 5:")

    print(
        theta_history[5]
    )

    print(
        "Loss after iteration 5:",
        loss_history[5]
    )

    print()

    print("Theta after iteration 10:")

    print(
        theta_history[10]
    )

    print(
        "Loss after iteration 10:",
        loss_history[10]
    )

    theta_difference = np.linalg.norm(
        theta_history[10]
        -
        theta_history[5]
    )

    print()

    print(
        "||theta_10 - theta_5|| =",
        theta_difference
    )


    # --------------------------------------------------------
    # Newton 概率预测
    # --------------------------------------------------------

    newton_probability = probability_not_admitted(
        newton_theta,
        20,
        80
    )

    print()

    print(
        "P(not admitted | Exam1=20, Exam2=80):",
        newton_probability
    )


    # Newton Loss 曲线

    plot_loss_curve(
        loss_history,
        "Newton Method Loss",
        "results/newton_loss.png"
    )


    # Newton 决策边界

    plot_decision_boundary(
        x,
        y,
        newton_theta,
        "Newton Method Decision Boundary",
        "results/newton_boundary.png"
    )


    # --------------------------------------------------------
    # 5. 总结
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("Experiment Summary")
    print("=" * 60)

    print(
        "Gradient Descent iterations:",
        gd_result["convergence_iter"]
    )

    print(
        "Newton first convergence iteration:",
        newton_result["convergence_iter"]
    )

    print()

    print("All figures have been saved to results/")


if __name__ == "__main__":
    main()