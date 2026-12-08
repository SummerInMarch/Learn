import numpy as np
import matplotlib.pyplot as plt


# =========================
# 1. 读取数据
# =========================

x = np.loadtxt("data1/ex1_1x.dat")
y = np.loadtxt("data1/ex1_1y.dat")

m = len(y)

# 添加 x0 = 1
X = np.column_stack((np.ones(m), x))


# =========================
# 2. 定义损失函数 J(theta)
# =========================

def compute_cost(X, y, theta):
    prediction = X @ theta
    error = prediction - y

    cost = np.sum(error ** 2) / (2 * len(y))

    return cost


# =========================
# 3. 重新进行梯度下降
#    得到最终 theta
# =========================

theta = np.zeros(2)

alpha = 0.07

for i in range(1500):

    prediction = X @ theta

    gradient = (X.T @ (prediction - y)) / m

    theta = theta - alpha * gradient


print("Gradient descent result:")
print("theta0 =", theta[0])
print("theta1 =", theta[1])
print("cost =", compute_cost(X, y, theta))


# =========================
# 4. 构造 theta0、theta1 网格
# =========================

theta0_vals = np.linspace(-3, 3, 100)
theta1_vals = np.linspace(-1, 1, 100)

T0, T1 = np.meshgrid(theta0_vals, theta1_vals)

# 用来保存每一组 theta 对应的 J(theta)
J_vals = np.zeros((100, 100))


# =========================
# 5. 计算 10000 组 J(theta)
# =========================

for i in range(len(theta1_vals)):

    for j in range(len(theta0_vals)):

        current_theta = np.array([
            T0[i, j],
            T1[i, j]
        ])

        J_vals[i, j] = compute_cost(
            X,
            y,
            current_theta
        )


# =========================
# 6. 绘制 3D Surface
# =========================

fig = plt.figure()

ax = fig.add_subplot(
    111,
    projection="3d"
)

ax.plot_surface(
    T0,
    T1,
    J_vals
)

# 标出梯度下降最终找到的位置
final_cost = compute_cost(X, y, theta)

ax.scatter(
    theta[0],
    theta[1],
    final_cost,
    s=50
)

ax.set_xlabel("theta0")
ax.set_ylabel("theta1")
ax.set_zlabel("J(theta)")
ax.set_title("Cost Function Surface")

plt.show()


# =========================
# 7. 绘制 Contour 等高线图
# =========================

plt.figure()

# 使用对数分布的等高线，
# 对最低点附近通常看得更清楚
levels = np.logspace(
    np.log10(J_vals.min()),
    np.log10(J_vals.max()),
    30
)

plt.contour(
    T0,
    T1,
    J_vals,
    levels=levels
)

# 标记梯度下降得到的 theta
plt.scatter(
    theta[0],
    theta[1],
    s=50,
    label="Gradient descent result"
)

plt.xlabel("theta0")
plt.ylabel("theta1")
plt.title("Contour Plot of J(theta)")
plt.legend()

plt.show()