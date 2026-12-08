import numpy as np

from logistic import (
    compute_loss,
    compute_gradient
)


# ============================================================
# 实验参数
# ============================================================

LEARNING_RATES = [
    0.01,
    0.05,
    0.1,
    0.3,
    0.5
]

EPSILON = 1e-6
MAX_ITER = 100000

NEWTON_LOSS = 0.4054474249282462


# ============================================================
# 读取原始数据
# ============================================================

x = np.loadtxt("ex2x.dat")
y = np.loadtxt("ex2y.dat")


# ============================================================
# 标准化特征
# ============================================================

mean = np.mean(x, axis=0)
std = np.std(x, axis=0)

x_scaled = (x - mean) / std


# 添加截距项 x0 = 1
X_scaled = np.column_stack(
    (
        np.ones(len(y)),
        x_scaled
    )
)


print("=" * 70)
print("Feature Scaling Information")
print("=" * 70)

print("Original feature mean:")
print(mean)

print()

print("Original feature std:")
print(std)

print()

print("Scaled feature mean:")
print(np.mean(x_scaled, axis=0))

print()

print("Scaled feature std:")
print(np.std(x_scaled, axis=0))

print()


# ============================================================
# 单个学习率实验
# ============================================================

def run_gradient_descent(alpha):

    theta = np.zeros(X_scaled.shape[1])

    old_loss = compute_loss(
        X_scaled,
        y,
        theta
    )

    first_convergence_iter = None

    final_loss = old_loss
    final_delta_loss = None

    stable = True

    for iteration in range(1, MAX_ITER + 1):

        gradient = compute_gradient(
            X_scaled,
            y,
            theta
        )

        theta = theta - alpha * gradient

        new_loss = compute_loss(
            X_scaled,
            y,
            theta
        )

        delta_loss = abs(
            new_loss - old_loss
        )

        # 数值异常检查
        if (
            not np.isfinite(new_loss)
            or not np.all(np.isfinite(theta))
        ):
            stable = False
            break

        # 如果 Loss 明显异常
        if new_loss > 100:
            stable = False
            break

        # 第一次满足实验给定的停止条件
        if (
            delta_loss <= EPSILON
            and first_convergence_iter is None
        ):
            first_convergence_iter = iteration

            # 这里直接停止
            # 因为这次我们关心的是收敛速度
            break

        old_loss = new_loss

        final_loss = new_loss
        final_delta_loss = delta_loss

    # 如果正好在 break 前收敛，需要保存最后一次结果
    final_loss = new_loss
    final_delta_loss = delta_loss

    loss_gap = abs(
        final_loss - NEWTON_LOSS
    )

    return {
        "alpha": alpha,
        "theta_scaled": theta,
        "convergence_iter": first_convergence_iter,
        "final_loss": final_loss,
        "delta_loss": final_delta_loss,
        "loss_gap": loss_gap,
        "stable": stable,
        "actual_iterations": iteration
    }


# ============================================================
# 将标准化空间 theta 转回原始特征空间
# ============================================================

def convert_theta_to_original(theta_scaled):
    """
    标准化：

        x_scaled = (x - mean) / std

    如果标准化空间模型为：

        theta0 + theta1*x1_scaled + theta2*x2_scaled

    则转换回原始特征空间。
    """

    theta_original = np.zeros(3)

    theta_original[1] = (
        theta_scaled[1] / std[0]
    )

    theta_original[2] = (
        theta_scaled[2] / std[1]
    )

    theta_original[0] = (
        theta_scaled[0]
        -
        theta_scaled[1] * mean[0] / std[0]
        -
        theta_scaled[2] * mean[1] / std[1]
    )

    return theta_original


# ============================================================
# 主实验
# ============================================================

results = []

for alpha in LEARNING_RATES:

    print("=" * 70)
    print(
        f"Testing scaled features with alpha = {alpha}"
    )
    print("=" * 70)

    result = run_gradient_descent(alpha)

    theta_original = convert_theta_to_original(
        result["theta_scaled"]
    )

    result["theta_original"] = theta_original

    results.append(result)

    print(
        "Stable:",
        result["stable"]
    )

    print(
        "Iterations:",
        result["actual_iterations"]
    )

    print(
        "First convergence iteration:",
        result["convergence_iter"]
    )

    print(
        "Final loss:",
        result["final_loss"]
    )

    print(
        "Gap to Newton loss:",
        result["loss_gap"]
    )

    print(
        "Theta in scaled feature space:"
    )

    print(
        result["theta_scaled"]
    )

    print(
        "Theta converted back to original feature space:"
    )

    print(
        result["theta_original"]
    )

    print()


# ============================================================
# 汇总表
# ============================================================

print()
print("=" * 95)
print("Feature Scaling + Learning Rate Comparison")
print("=" * 95)

print(
    f"{'Alpha':<10}"
    f"{'Iterations':<15}"
    f"{'Final Loss':<20}"
    f"{'Gap to Newton':<20}"
    f"{'Stable':<10}"
)

print("-" * 95)

for result in results:

    convergence = result[
        "convergence_iter"
    ]

    if convergence is None:
        convergence = "Not reached"

    print(
        f"{result['alpha']:<10}"
        f"{str(convergence):<15}"
        f"{result['final_loss']:<20.12f}"
        f"{result['loss_gap']:<20.12f}"
        f"{str(result['stable']):<10}"
    )