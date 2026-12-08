import numpy as np

from regularized_logistic_regression import cost_function
from sigmoid import sigmoid


def newton_update(X, y, theta, lam):

    m, n = X.shape


    # prediction

    h = sigmoid(X @ theta)



    # =====================
    # Gradient
    # =====================

    grad = X.T @ (h - y) / m


    # regularization
    # theta0不参与正则化

    reg = np.zeros(n)

    reg[1:] = lam / m * theta[1:]


    grad += reg



    # =====================
    # Hessian
    # =====================


    S = np.diag(
        h * (1 - h)
    )


    H = X.T @ S @ X / m


    R = np.eye(n)

    # theta0不正则化

    R[0,0] = 0


    H += lam / m * R



    # Newton update
    # theta = theta - H^-1 * grad

    step = np.linalg.solve(
        H,
        grad
    )


    return theta - step





def train_newton(X, y, lam, max_iter=100):


    theta = np.zeros(
        X.shape[1]
    )


    loss_history = []



    print()
    print("-----------------------")
    print("Newton Method")
    print("lambda =", lam)
    print("-----------------------")



    for i in range(max_iter):


        old_theta = theta.copy()



        # update

        theta = newton_update(
            X,
            y,
            theta,
            lam
        )



        # calculate cost

        cost = cost_function(
            X,
            y,
            theta,
            lam
        )


        loss_history.append(cost)



        print(
            f"Iteration {i+1}: Cost={cost:.12f}"
        )



        # convergence

        theta_change = np.linalg.norm(
            theta - old_theta
        )


        if theta_change < 1e-6:

            print(
                "Converged at iteration",
                i+1
            )

            break



    return theta, np.array(loss_history)