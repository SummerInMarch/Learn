import numpy as np

# ==========================
# Linear Regression
# ==========================

from regularized_linear_regression import (
    polynomial_features,
    regularized_normal_equation
)

from visualization import (
    plot_linear,
    plot_logistic_boundary
)


print("==============================")
print("Regularized Linear Regression")
print("==============================")


# 读取线性数据

x = np.loadtxt(
    "ex3Linx.dat"
)

y = np.loadtxt(
    "ex3Liny.dat"
)


# 五阶多项式特征

X = polynomial_features(
    x,
    degree=5
)


for lam in [0, 1, 10]:

    theta = regularized_normal_equation(
        X,
        y,
        lam
    )


    print()
    print("Linear lambda:", lam)

    print(theta)


    plot_linear(
        x,
        y,
        theta,
        lam
    )





# ==========================
# Logistic Regression
# ==========================


from feature_mapping import map_feature

from newton_method import train_newton

from regularized_logistic_regression import cost_function



print()
print("==============================")
print("Regularized Logistic Regression")
print("==============================")


# 读取数据
# 注意这里是逗号分隔

x = np.loadtxt(
    "ex3Logx.dat",
    delimiter=","
)


y = np.loadtxt(
    "ex3Logy.dat"
)



# 原始feature

u = x[:,0]

v = x[:,1]



# feature mapping
# (m,28)

X = map_feature(
    u,
    v
)


print("Feature shape:", X.shape)



for lam in [0,1,10]:


    theta, history = train_newton(
        X,
        y,
        lam
    )


    print()
    print("===================")
    print("Logistic lambda:", lam)


    print(
        "theta norm:",
        np.linalg.norm(theta)
    )


    print(
        "final cost:",
        cost_function(
            X,
            y,
            theta,
            lam
        )
    )


    # decision boundary

    plot_logistic_boundary(
        x,
        y,
        theta,
        lam
    )