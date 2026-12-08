import numpy as np

from sigmoid import sigmoid

def cost_function(X,y,theta,lam):

    m=len(y)

    h=sigmoid(X@theta)


    eps=1e-10


    cost=(
        -y*np.log(h+eps)
        -(1-y)*np.log(1-h+eps)
    ).sum()/m


    reg=lam/(2*m)*np.sum(theta[1:]**2)


    return cost+reg