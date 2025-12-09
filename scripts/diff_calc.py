import numpy as np
x=0.0
# but independent of x
f = lambda x,y: x**2 + 3*np.sin(x)**2*np.sin(y)**2 - 4*y**2 - 10*np.sin(y)**2
for x in [0,1,2,3]:
    diff = f(x,0.0) - f(x,-3.0)
    print(x, diff)
