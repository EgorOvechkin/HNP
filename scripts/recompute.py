import numpy as np

def f_xy(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return x**2 + 3 * np.sin(x)**2 * np.sin(y)**2 - 4 * y**2 - 10 * np.sin(y)**2

def df_dx(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return 2 * x + 3 * np.sin(2 * x) * np.sin(y)**2

def df_dy(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return (3 * np.sin(x)**2 - 10) * np.sin(2 * y) - 8 * y

mu_1 = 1/16
mu_2 = 1/14
L_11 = 8
L_22 = 28
L_12 = L_21 = max(L_11, L_22)

gamma = 1e-3


def inner_ascent_y(xk, y0, max_inner_iters=10_000):
    y = np.array(y0, dtype=float, copy=True)
    for m in range(max_inner_iters):
        grad = df_dy(xk, y)
        grad_norm = np.linalg.norm(grad)
        if grad_norm <= mu_2 * gamma:
            break
        y = y + (1.0 / L_22) * grad
    return y, m + 1


def saddle_gradient_method(x0, y0, max_outer_iters=30_000, max_inner_iters=10_000):
    x = np.array(x0, dtype=float, copy=True)
    y = np.array(y0, dtype=float, copy=True)
    history = {"inner_iters": []}
    outer_tol = L_12 * gamma * np.sqrt(6.0)
    alpha_x = mu_2 / (L_11 * mu_2 + L_12**2)
    for k in range(max_outer_iters):
        y, inner_iters = inner_ascent_y(x, y, max_inner_iters=max_inner_iters)
        dfdx = df_dx(x, y)
        outer_grad_norm = np.linalg.norm(dfdx)
        history["inner_iters"].append(inner_iters)
        if outer_grad_norm <= outer_tol:
            break
        x = x - alpha_x * dfdx
    return x, y, history

x_hat, y_hat, hist = saddle_gradient_method(3.0, -3.0)
print('outer iters', len(hist['inner_iters']))
print('sum inner', sum(hist['inner_iters']))
print('max inner', max(hist['inner_iters']))
print('first 5 inner', hist['inner_iters'][:5])
