import numpy as np
from scipy.optimize import least_squares
t = np.array([1, 2, 3, 5, 7, 10]) # maturities (years)
true_a, true_b = 0.03, 0.002 # true curve: z(t) = a + b*t
rng = np.random.default_rng(0)
price = 100 * np.exp(-(true_a + true_b * t) * t) + rng.normal(0, 0.5, t.size)
def residuals(params, t, price):
 a, b = params
 model = 100 * np.exp(-(a + b * t) * t)
 return model - price # one residual per bond
res = least_squares(residuals, x0=[0.5, 0.1], args=(t, price))
print(res.x, res.success, res.cost)
