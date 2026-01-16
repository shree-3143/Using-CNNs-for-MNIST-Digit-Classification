import numpy as np

def mse(y_true, y_pred):
    return np.mean(np.power(y_true - y_pred, 2))

def mse_prime(y_true, y_pred):
    return 2 * (y_pred - y_true) / np.size(y_true)

# Measures differences between true labels and predicted probabilities for multi-class classification
def categorical_cross_entropy(y_true, y_pred):
    # Avoid log(0)
    return -np.sum(y_true * np.log(y_pred + 1e-8)) / y_true.shape[0]

# Computes gradient of the loss w.r.t. predictions for backpropagation
def categorical_cross_entropy_prime(y_true, y_pred):
    return -y_true / (y_pred + 1e-8)

