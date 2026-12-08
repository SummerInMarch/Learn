import numpy as np


def polynomial_features(x, degree=5):
    """
    五阶多项式特征
    [1,x,x²,...,x⁵]
    """
    X = np.ones((len(x), 1))

    for i in range(1, degree + 1):
        X = np.column_stack((X, x ** i))

    return X



def regularized_normal_equation(X, y, lam):

    n = X.shape[1]

    # 正则矩阵
    L = np.eye(n)

    # theta0不正则化
    L[0,0] = 0


    theta = np.linalg.inv(
        X.T @ X + lam * L
    ) @ X.T @ y


    return theta



def predict(X, theta):

    return X @ theta