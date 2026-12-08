import numpy as np


def map_feature(u, v, degree=6):

    out = []

    for i in range(degree+1):

        for j in range(i+1):

            out.append(
                (u ** (i-j)) *
                (v ** j)
            )


    return np.array(out).T