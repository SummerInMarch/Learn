import numpy as np
import matplotlib.pyplot as plt

# 读取数据
x = np.loadtxt("data1/ex1_1x.dat")
y = np.loadtxt("data1/ex1_1y.dat")

# 样本数量
m = len(x)

# 初始化参数
theta0 = 0.7
theta1 = 0.08

# 学习率
alpha = 0.01

# 梯度下降
for i in range(1000):
    y_pred = theta0 + theta1 * x

    d0 = np.sum(y_pred - y) / m
    d1 = np.sum((y_pred - y) * x) / m

    theta0 = theta0 - alpha * d0
    theta1 = theta1 - alpha * d1

# 打印最终参数
print("theta0 =", theta0)
print("theta1 =", theta1)

# 用最终参数重新预测
y_pred = theta0 + theta1 * x

# 计算最终 loss
loss = np.sum((y_pred - y) ** 2) / (2 * m)
print("loss =", loss)

# 画图
plt.scatter(x, y)
plt.plot(x, y_pred)

plt.xlabel("x")
plt.ylabel("y")
plt.show()