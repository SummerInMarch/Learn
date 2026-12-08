import numpy as np

from logistic import (
    compute_loss,
    compute_gradient
)


# ============================================================
# 实验参数
# ============================================================

ALPHA = 0.001
EPSILON = 1e-6
MAX_ITER = 500000

OBSERVATION_POINTS = {
    68898,
    100000,
    200000,
    500000
}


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
# 梯度下降扩展实验
# ============================================================

theta = np.zeros(X.shape[1])

old_loss = compute_loss(
    X,
    y,
    theta
)

first_convergence_iter = None

results = {}


for iteration in range(1, MAX_ITER + 1):

    # 计算梯度
    gradient = compute_gradient(
        X,
        y,
        theta
    )

    # 梯度下降更新
    theta = theta - ALPHA * gradient

    # 新 Loss
    new_loss = compute_loss(
        X,
        y,
        theta
    )

    delta_loss = abs(
        new_loss - old_loss
    )

    # 第一次满足指导书的停止条件
    if (
        delta_loss <= EPSILON
        and first_convergence_iter is None
    ):
        first_convergence_iter = iteration

        results[iteration] = {
            "theta": theta.copy(),
            "loss": new_loss,
            "delta_loss": delta_loss
        }

    # 保存指定观察点
    if iteration in OBSERVATION_POINTS:

        results[iteration] = {
            "theta": theta.copy(),
            "loss": new_loss,
            "delta_loss": delta_loss
        }

    old_loss = new_loss


# ============================================================
# 输出结果
# ============================================================

print("=" * 65)
print("Gradient Descent Extended Experiment")
print("=" * 65)

print("Learning rate alpha =", ALPHA)
print("Epsilon =", EPSILON)

print()

print(
    "First iteration satisfying delta_loss <= epsilon:",
    first_convergence_iter
)

print()

for iteration in sorted(results):

    info = results[iteration]

    print("-" * 65)

    print(
        f"Iteration: {iteration}"
    )

    print(
        "theta:",
        info["theta"]
    )

    print(
        "loss:",
        info["loss"]
    )

    print(
        "delta loss:",
        info["delta_loss"]
    )

print("-" * 65)