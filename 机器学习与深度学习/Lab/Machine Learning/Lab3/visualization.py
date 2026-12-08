import matplotlib.pyplot as plt
import numpy as np
import os


# 创建图片保存目录

os.makedirs(
    "figures",
    exist_ok=True
)



def plot_linear(x, y, theta, lam):


    plt.figure(figsize=(7,5))


    plt.scatter(
        x,
        y,
        label="data"
    )


    x_plot = np.linspace(
        min(x),
        max(x),
        200
    )


    X = np.column_stack(
        [
            np.ones(len(x_plot)),
            x_plot,
            x_plot**2,
            x_plot**3,
            x_plot**4,
            x_plot**5
        ]
    )


    plt.plot(
        x_plot,
        X @ theta,
        label=f"lambda={lam}"
    )


    plt.xlabel("x")
    plt.ylabel("y")

    plt.title(
        f"Regularized Linear Regression (lambda={lam})"
    )


    plt.legend()
    plt.grid()



    # 保存图片

    filename = (
        f"figures/linear_lambda_{lam}.png"
    )


    plt.savefig(
        filename,
        dpi=300,
        bbox_inches="tight"
    )


    print(
        "Saved:",
        filename
    )


    plt.show()

    plt.close()





def plot_boundary(theta):

    pass





def plot_logistic_boundary(
        X_raw,
        y,
        theta,
        lam):



    plt.figure(
        figsize=(7,6)
    )



    pos = y == 1

    neg = y == 0



    plt.scatter(
        X_raw[pos,0],
        X_raw[pos,1],
        marker="+",
        label="y=1"
    )


    plt.scatter(
        X_raw[neg,0],
        X_raw[neg,1],
        marker="o",
        label="y=0"
    )



    u = np.linspace(
        -1,
        1.5,
        200
    )


    v = np.linspace(
        -1,
        1.5,
        200
    )


    z = np.zeros(
        (len(u), len(v))
    )



    from feature_mapping import map_feature



    for i in range(len(u)):

        for j in range(len(v)):

            z[i,j] = (
                map_feature(
                    u[i],
                    v[j]
                )
                @ theta
            )



    plt.contour(
        u,
        v,
        z.T,
        levels=[0]
    )



    plt.title(
        f"Decision Boundary lambda={lam}"
    )


    plt.xlabel("u")
    plt.ylabel("v")


    plt.legend()

    plt.grid()



    # 保存图片

    filename = (
        f"figures/boundary_lambda_{lam}.png"
    )


    plt.savefig(
        filename,
        dpi=300,
        bbox_inches="tight"
    )


    print(
        "Saved:",
        filename
    )


    plt.show()

    plt.close()
    
