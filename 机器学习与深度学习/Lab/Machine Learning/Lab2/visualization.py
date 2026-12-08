import matplotlib.pyplot as plt
import numpy as np


def plot_original_data(
    x,
    y,
    filename
):
    """
    绘制原始数据散点图
    """

    pos = (y == 1)
    neg = (y == 0)

    plt.figure(figsize=(8, 6))

    plt.scatter(
        x[pos, 0],
        x[pos, 1],
        marker="+",
        s=70,
        label="Admitted"
    )

    plt.scatter(
        x[neg, 0],
        x[neg, 1],
        marker="o",
        facecolors="none",
        s=50,
        label="Not admitted"
    )

    plt.xlabel("Exam 1 score")
    plt.ylabel("Exam 2 score")

    plt.title("Training Data")

    plt.legend()
    plt.grid()

    plt.savefig(
        filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def plot_loss_curve(
    loss_history,
    title,
    filename
):
    """
    绘制 Loss 随迭代次数变化的曲线
    """

    plt.figure(figsize=(8, 6))

    plt.plot(
        range(len(loss_history)),
        loss_history
    )

    plt.xlabel("Iteration")
    plt.ylabel("Loss")

    plt.title(title)

    plt.grid()

    plt.savefig(
        filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def plot_decision_boundary(
    x,
    y,
    theta,
    title,
    filename
):
    """
    绘制分类数据及 Logistic Regression 决策边界
    """

    pos = (y == 1)
    neg = (y == 0)

    plt.figure(figsize=(8, 6))

    plt.scatter(
        x[pos, 0],
        x[pos, 1],
        marker="+",
        s=70,
        label="Admitted"
    )

    plt.scatter(
        x[neg, 0],
        x[neg, 1],
        marker="o",
        facecolors="none",
        s=50,
        label="Not admitted"
    )

    # 决策边界：
    #
    # theta0 + theta1*x1 + theta2*x2 = 0
    #
    # 得：
    #
    # x2 = -(theta0 + theta1*x1) / theta2

    x1_values = np.linspace(
        x[:, 0].min(),
        x[:, 0].max(),
        200
    )

    x2_values = -(
        theta[0]
        +
        theta[1] * x1_values
    ) / theta[2]

    plt.plot(
        x1_values,
        x2_values,
        label="Decision Boundary"
    )

    plt.xlabel("Exam 1 score")
    plt.ylabel("Exam 2 score")

    plt.title(title)

    plt.legend()
    plt.grid()

    plt.savefig(
        filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()