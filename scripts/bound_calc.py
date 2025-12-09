import math
C2=36.19914856674817
L22=28
mu2=1/14
gamma=1e-3
L12=28
p_bound = math.ceil(L22/mu2 * math.log((2*C2)/(L12**2 * gamma**2 * mu2**2)))
print(p_bound)
