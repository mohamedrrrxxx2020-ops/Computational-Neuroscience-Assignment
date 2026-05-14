import numpy as np

# tanh activation function
def tanh(x):
    return np.tanh(x)

# Inputs
i1 = 0.05
i2 = 0.10

# Bias values
b1 = 0.5
b2 = 0.7

# Random weights in range [-0.5, 0.5]
np.random.seed(42)

w1 = np.random.uniform(-0.5, 0.5)
w2 = np.random.uniform(-0.5, 0.5)
w3 = np.random.uniform(-0.5, 0.5)
w4 = np.random.uniform(-0.5, 0.5)

w5 = np.random.uniform(-0.5, 0.5)
w6 = np.random.uniform(-0.5, 0.5)
w7 = np.random.uniform(-0.5, 0.5)
w8 = np.random.uniform(-0.5, 0.5)

# Hidden layer calculations
net_h1 = (i1 * w1) + (i2 * w2) + b1
net_h2 = (i1 * w3) + (i2 * w4) + b1

out_h1 = tanh(net_h1)
out_h2 = tanh(net_h2)

# Output layer calculations
net_o1 = (out_h1 * w5) + (out_h2 * w6) + b2
net_o2 = (out_h1 * w7) + (out_h2 * w8) + b2

out_o1 = tanh(net_o1)
out_o2 = tanh(net_o2)

# Print outputs
print("Hidden Layer Outputs:")
print("h1 =", out_h1)
print("h2 =", out_h2)

print("\nOutput Layer Outputs:")
print("o1 =", out_o1)
print("o2 =", out_o2)
