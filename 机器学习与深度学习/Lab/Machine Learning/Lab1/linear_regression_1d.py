import numpy as np
import matplotlib.pyplot as plt

# =========================
# 1. 读取实验数据
# =========================

x = np.loadtxt("data1/ex1_1x.dat")
y = np.loadtxt("data1/ex1_1y.dat")

m = len(y)

print("Number of training examples:", m)


# =========================
# 2. 绘制原始训练数据
# =========================

plt.scatter(x, y)

plt.xlabel("Age in years")
plt.ylabel("Height in meters")
plt.title("Training Data")

plt.show()


# =========================
# 3. 构造特征矩阵 X
# =========================

# 给每个样本增加 x0 = 1
X = np.column_stack((np.ones(m), x))

print("Shape of X:", X.shape)


# =========================
# 4. 初始化梯度下降参数
# =========================

theta = np.zeros(2)

# 实验要求的学习率
alpha = 0.07


# =========================
# 5. 运行第一次梯度下降
# =========================

prediction = X @ theta

gradient = (X.T @ (prediction - y)) / m

theta = theta - alpha * gradient

print("\nAfter first iteration:")
print("theta0 =", theta[0])
print("theta1 =", theta[1])


# =========================
# 6. 继续梯度下降直到约 1500 次
# =========================

# 上面已经运行过 1 次，所以这里再运行 1499 次
for i in range(1499):

    prediction = X @ theta

    gradient = (X.T @ (prediction - y)) / m

    theta = theta - alpha * gradient


# =========================
# 7. 输出最终参数
# =========================

print("\nAfter 1500 iterations:")
print("theta0 =", theta[0])
print("theta1 =", theta[1])


# =========================
# 8. 计算最终 loss
# =========================

prediction = X @ theta

loss = np.sum((prediction - y) ** 2) / (2 * m)

print("Final loss =", loss)


# =========================
# 9. 绘制最终拟合结果
# =========================

plt.scatter(x, y, label="Training data")

plt.plot(x, prediction, label="Linear regression")

plt.xlabel("Age in years")
plt.ylabel("Height in meters")
plt.title("Linear Regression")

plt.legend()

plt.show()


# =========================
# 10. 使用模型进行预测
# =========================

height_3_5 = np.array([1, 3.5]) @ theta
height_7 = np.array([1, 7.0]) @ theta

print("\nPredictions:")
print("Predicted height at age 3.5 =", height_3_5, "meters")
print("Predicted height at age 7 =", height_7, "meters")