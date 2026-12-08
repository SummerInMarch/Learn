import numpy as np

from logistic import (
    compute_loss,
    compute_gradient
)


# ============================================================
# 实验参数
# ============================================================

LEARNING_RATES = [
    0.001,
    0.003,
    0.01,
    0.03,
    0.1
]

EPSILON = 1e-6
MAX_ITER = 100000

# Newton 法得到的参考最优 Loss
NEWTON_LOSS = 0.4054474249282462


# ============================================================
# 读取数据
# ============================================================

x = np.loadtxt("ex2x.dat")
y = np.loadtxt("ex2y.dat")

X = np.column_stack(
    (
        np.ones(len(y)),
        x
    )
)


# ============================================================
# 单个学习率实验
# ============================================================

def run_gradient_descent(alpha):

    theta = np.zeros(X.shape[1])

    old_loss = compute_loss(
        X,
        y,
        theta
    )

    first_convergence_iter = None

    is_stable = True

    final_loss = old_loss
    final_delta_loss = None

    for iteration in range(1, MAX_ITER + 1):

        gradient = compute_gradient(
            X,
            y,
            theta
        )

        theta = theta - alpha * gradient

        new_loss = compute_loss(
            X,
            y,
            theta
        )

        delta_loss = abs(
            new_loss - old_loss
        )

        # 检测是否出现 NaN / Inf
        if (
            not np.isfinite(new_loss)
            or not np.all(np.isfinite(theta))
        ):
            is_stable = False
            break

        # 如果 Loss 突然非常大，也认为不稳定
        if new_loss > 100:
            is_stable = False
            break

        # 第一次满足实验给定的停止条件
        if (
            delta_loss <= EPSILON
            and first_convergence_iter is None
        ):
            first_convergence_iter = iteration

        old_loss = new_loss

        final_loss = new_loss
        final_delta_loss = delta_loss

    loss_gap = abs(
        final_loss - NEWTON_LOSS
    )

    return {
        "alpha": alpha,
        "theta": theta,
        "first_convergence_iter": first_convergence_iter,
        "final_loss": final_loss,
        "delta_loss": final_delta_loss,
        "loss_gap": loss_gap,
        "stable": is_stable,
        "actual_iterations": iteration
    }


# ============================================================
# 主实验
# ============================================================

results = []

for alpha in LEARNING_RATES:

    print("=" * 70)
    print(
        f"Testing learning rate alpha = {alpha}"
    )
    print("=" * 70)

    result = run_gradient_descent(alpha)

    results.append(result)

    print(
        "Stable:",
        result["stable"]
    )

    print(
        "Actual iterations:",
        result["actual_iterations"]
    )

    print(
        "First convergence iteration:",
        result["first_convergence_iter"]
    )

    print(
        "Final loss:",
        result["final_loss"]
    )

    print(
        "Difference from Newton loss:",
        result["loss_gap"]
    )

    print(
        "Final theta:",
        result["theta"]
    )

    print()


# ============================================================
# 汇总表格
# ============================================================

print()
print("=" * 90)
print("Learning Rate Comparison")
print("=" * 90)

print(
    f"{'Alpha':<10}"
    f"{'Converged Iter':<20}"
    f"{'Final Loss':<18}"
    f"{'Gap to Newton':<18}"
    f"{'Stable':<10}"
)

print("-" * 90)

for result in results:

    convergence = result[
        "first_convergence_iter"
    ]

    if convergence is None:
        convergence = "Not reached"

    print(
        f"{result['alpha']:<10}"
        f"{str(convergence):<20}"
        f"{result['final_loss']:<18.12f}"
        f"{result['loss_gap']:<18.12f}"
        f"{str(result['stable']):<10}"
    )