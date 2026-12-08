import numpy as np

from logistic import (
    compute_loss,
    compute_gradient,
    compute_hessian
)


def gradient_descent(
    X,
    y,
    alpha=0.001,
    epsilon=1e-6,
    max_iter=200000
):
    """
    使用梯度下降法训练 Logistic Regression
    """

    theta = np.zeros(X.shape[1])

    old_loss = compute_loss(X, y, theta)

    loss_history = [old_loss]

    convergence_iter = None

    for iteration in range(1, max_iter + 1):

        # 计算梯度
        gradient = compute_gradient(
            X,
            y,
            theta
        )

        # 更新参数
        theta = theta - alpha * gradient

        # 计算新的 Loss
        new_loss = compute_loss(
            X,
            y,
            theta
        )

        loss_history.append(new_loss)

        # 相邻两次 Loss 的变化
        delta_loss = abs(
            new_loss - old_loss
        )

        # 按实验要求判断是否收敛
        if delta_loss <= epsilon:
            convergence_iter = iteration
            break

        old_loss = new_loss

    return {
        "theta": theta,
        "loss_history": np.array(loss_history),
        "convergence_iter": convergence_iter,
        "final_loss": new_loss,
        "delta_loss": delta_loss
    }


def newton_method(
    X,
    y,
    epsilon=1e-6,
    max_iter=10
):
    """
    使用 Newton 法训练 Logistic Regression。

    即使提前达到收敛条件，
    仍然继续运行到 max_iter，
    用于比较第 5 次和第 10 次结果。
    """

    theta = np.zeros(X.shape[1])

    old_loss = compute_loss(
        X,
        y,
        theta
    )

    loss_history = [old_loss]

    theta_history = [
        theta.copy()
    ]

    first_convergence_iter = None

    print("\nNewton Method")
    print("-" * 55)

    print(
        f"{'Iteration':<12}"
        f"{'Loss':<20}"
        f"{'Delta Loss':<20}"
    )

    print(
        f"{0:<12}"
        f"{old_loss:<20.12f}"
        f"{'-':<20}"
    )

    for iteration in range(1, max_iter + 1):

        gradient = compute_gradient(
            X,
            y,
            theta
        )

        H = compute_hessian(
            X,
            theta
        )

        # 数学公式：
        #
        # theta = theta - H^(-1) * gradient
        #
        # 编程时使用 solve，
        # 比直接求逆更加稳定
        step = np.linalg.solve(
            H,
            gradient
        )

        theta = theta - step

        new_loss = compute_loss(
            X,
            y,
            theta
        )

        delta_loss = abs(
            new_loss - old_loss
        )

        loss_history.append(
            new_loss
        )

        theta_history.append(
            theta.copy()
        )

        print(
            f"{iteration:<12}"
            f"{new_loss:<20.12f}"
            f"{delta_loss:<20.12e}"
        )

        # 只记录第一次达到收敛条件的时间
        if (
            delta_loss <= epsilon
            and first_convergence_iter is None
        ):
            first_convergence_iter = iteration

        old_loss = new_loss

    return {
        "theta": theta,
        "loss_history": np.array(loss_history),
        "theta_history": theta_history,
        "convergence_iter": first_convergence_iter
    }