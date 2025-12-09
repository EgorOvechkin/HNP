import numpy as np
f = lambda x,y: x**2 + 3*np.sin(x)**2*np.sin(y)**2 - 4*y**2 - 10*np.sin(y)**2
y0=-3.0
y_star=0.0
xs = np.linspace(-10,10,4001)
diffs = f(xs,y_star) - f(xs,y0)
print('min diff', diffs.min(), 'max diff', diffs.max())
imax = diffs.argmax()
print('x at max', xs[imax], 'diff', diffs[imax])
