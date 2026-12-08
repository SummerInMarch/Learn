import numpy as np


def sigmoid(z):
    """
    Sigmoid 函数：
    将任意实数映射到 0~1
    """
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def compute_loss(X, y, theta):
    """
    计算 Logistic Regression 的平均交叉熵损失
    """
    z = X @ theta

    # 等价于标准交叉熵写法，
    # 但这种写法数值更稳定
    loss = np.mean(
        np.logaddexp(0, z) - y * z
    )

    return loss


def compute_gradient(X, y, theta):
    """
    计算损失函数关于 theta 的梯度
    """
    m = len(y)

    h = sigmoid(X @ theta)

    gradient = X.T @ (h - y) / m

    return gradient


def compute_hessian(X, theta):
    """
    计算 Newton 法需要的 Hessian 矩阵
    """
    m = X.shape[0]

    h = sigmoid(X @ theta)

    w = h * (1 - h)

    H = X.T @ (X * w[:, np.newaxis]) / m

    return H


def probability_not_admitted(theta, exam1, exam2):
    """
    计算某个学生不被录取的概率
    """
    student = np.array([
        1.0,
        exam1,
        exam2
    ])

    probability_admitted = sigmoid(student @ theta)

    return 1 - probability_admitted