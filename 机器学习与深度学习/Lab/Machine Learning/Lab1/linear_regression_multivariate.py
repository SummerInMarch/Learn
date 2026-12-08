import numpy as np
import matplotlib.pyplot as plt


# =========================
# 1. 读取数据
# =========================

x = np.loadtxt("data1/ex1_2x.dat")
y = np.loadtxt("data1/ex1_2y.dat")

m = len(y)

print("Number of training examples:", m)
print("Original x shape:", x.shape)


# =========================
# 2. 特征标准化
# =========================

# 每一列的均值
mu = np.mean(x, axis=0)

# MATLAB std() 默认使用样本标准差，因此 ddof=1
sigma = np.std(x, axis=0, ddof=1)

x_scaled = (x - mu) / sigma

print("\nMean:")
print(mu)

print("\nStandard deviation:")
print(sigma)

print("\nFirst 5 rows after feature scaling:")
print(x_scaled[:5])


# =========================
# 3. 添加 x0 = 1
# =========================

X = np.column_stack((
    np.ones(m),
    x_scaled
))

print("\nX shape:", X.shape)


# =========================
# 4. 定义损失函数
# =========================

def compute_cost(X, y, theta):

    prediction = X @ theta

    error = prediction - y

    cost = np.sum(error ** 2) / (2 * len(y))

    return cost


# =========================
# 5. 定义梯度下降
# =========================

def gradient_descent(X, y, alpha, iterations):

    theta = np.zeros(X.shape[1])

    cost_history = []

    for i in range(iterations):

        # 先记录当前的 loss
        cost = compute_cost(X, y, theta)

        cost_history.append(cost)

        # 计算预测值
        prediction = X @ theta

        # 计算梯度
        gradient = (
            X.T @ (prediction - y)
        ) / len(y)

        # 更新参数
        theta = theta - alpha * gradient

    return theta, cost_history


# =========================
# 6. 比较不同学习率
# =========================

learning_rates = [
    0.01,
    0.03,
    0.1,
    0.3,
    1.0
]

iterations = 50

plt.figure()

for alpha in learning_rates:

    theta_temp, cost_history = gradient_descent(
        X,
        y,
        alpha,
        iterations
    )

    plt.plot(
        range(iterations),
        cost_history,
        label=f"alpha={alpha}"
    )

    print(
        f"alpha={alpha}, "
        f"cost after 50 iterations="
        f"{cost_history[-1]}"
    )


plt.xlabel("Number of iterations")
plt.ylabel("Cost J")
plt.title("Learning Rate Comparison")
plt.legend()

plt.show()


# =========================
# 7. 测试过大的学习率
# =========================

large_alpha = 3.0

theta_large, cost_large = gradient_descent(
    X,
    y,
    large_alpha,
    20
)

print("\nLarge learning rate test:")
print("alpha =", large_alpha)
print("initial cost =", cost_large[0])
print("final cost =", cost_large[-1])


# =========================
# 8. 选择较好的学习率
# =========================

best_alpha = 1.0

theta, final_cost_history = gradient_descent(
    X,
    y,
    best_alpha,
    1000
)

final_cost = compute_cost(
    X,
    y,
    theta
)

print("\nFinal result:")
print("Best alpha =", best_alpha)

print("theta0 =", theta[0])
print("theta1 =", theta[1])
print("theta2 =", theta[2])

print("Final cost =", final_cost)


# =========================
# 9. 预测房价
# =========================

# 1650 平方英尺，3 个卧室
house = np.array([
    1650,
    3
])

# 必须使用训练数据相同的均值和标准差
house_scaled = (
    house - mu
) / sigma

# 加上 x0 = 1
house_input = np.array([
    1,
    house_scaled[0],
    house_scaled[1]
])

predicted_price = house_input @ theta

print("\nPrediction:")
print(
    "Predicted price for a "
    "1650 sq-ft, 3-bedroom house =",
    predicted_price
)