import numpy as np

# Training data
X = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
Y = np.array([1.0, 1.5, 2.0, 2.5, 3.0])

# Initialize parameters
w = 1.0
b = 0.5

# Forward propagation
Y_pred = w * X + b

# Calculate errors
errors = Y_pred - Y

print("Predictions:", Y_pred)
print("Errors:", errors)