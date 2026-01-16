import numpy as np
from keras.datasets import mnist
from keras.utils import to_categorical

from dense import Dense
from convolutional import Convolutional
from reshape import Reshape
from activations import Sigmoid, Softmax
from losses import categorical_cross_entropy, categorical_cross_entropy_prime
from network import train, predict
import time
import matplotlib.pyplot as plt
import h5py
import random

np.random.seed(42)
random.seed(42)

def save_model_h5(network, filename="mnist_cnn.h5"):
    with h5py.File(filename, "w") as f:
        for i, layer in enumerate(network):
            grp = f.create_group(f"layer_{i}")
            if hasattr(layer, "kernels"):
                grp.create_dataset("kernels", data=layer.kernels)
            if hasattr(layer, "biases"):
                grp.create_dataset("biases", data=layer.biases)
    print(f"Model saved to {filename}")

def load_model_h5(network, filename="mnist_cnn.h5"):
    with h5py.File(filename, "r") as f:
        for i, layer in enumerate(network):
            grp = f[f"layer_{i}"]
            if hasattr(layer, "kernels") and "kernels" in grp:
                layer.kernels = grp["kernels"][:]
            if hasattr(layer, "biases") and "biases" in grp:
                layer.biases = grp["biases"][:]
    print(f"Model loaded from {filename}")


"""Preprocessing of data"""
def preprocess_data(x, y, limit_per_class=100):
  indices = []

  # Get limit_per_class samples for each digit (0-9)
  for digit in range(10):
    digit_indices = np.where(y==digit)[0][:limit_per_class]
    indices.extend(digit_indices)
  
  indices = np.random.permutation(indices)
  x, y = x[indices], y[indices]

  # Reshape and normalise
  x = x.reshape(len(x), 1, 28, 28).astype("float32") / 255.0

  # One-hot encode for 10 classes
  y = to_categorical(y, num_classes=10)
  y = y.reshape(len(y), 10, 1)

  return x, y

"""Load MNIST"""
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train, y_train = preprocess_data(x_train, y_train, limit_per_class=700) # 500 per class
x_test, y_test = preprocess_data(x_test, y_test, limit_per_class=100) # 100 per class

"""Define network"""
network = [
  Convolutional((1, 28, 28), 3, 5),
  Sigmoid(),
  Reshape(),
  Dense(None, 100),
  Sigmoid(),
  Dense(100, 10), # 10 outputs for digits 0-9
  Softmax() # multiclass output
]

"""Train network"""
start_time = time.time()

#Executing train function from network.py
train(
  network,
  categorical_cross_entropy, 
  categorical_cross_entropy_prime,
  x_train,
  y_train, 
  x_test=x_test,
  y_test=y_test,
  epochs=30,
  learning_rate=0.1
)

"""Pretrained model:"""
# load_model_h5(network, filename="/Users/shreejonnalagadda/Downloads/FINAL MNIST submission/mnist_cnn.h5")

end_time = time.time()
elapsed_time = end_time - start_time
print(f"Training completed in {elapsed_time:.2f} seconds")

# Save the trained model
save_model_h5(network, "mnist_cnn.h5")

"""Displaying classifications from testing dataset"""
# number of images to display per grid
num_images = 10

# pick the first num_images from the test set
images = x_test[:num_images]
labels = y_test[:num_images]

# Plots 10 images and their classifications
plt.figure(figsize=(15, 3))

for i, (x, y) in enumerate(zip(images, labels)):
  output = predict(network, x)
  pred_label = np.argmax(output)
  true_label = np.argmax(y)
  confidence = np.max(output)
  
  plt.subplot(1, num_images, i+1)
  plt.imshow(x[0], cmap="grey")
  plt.title(f"Pred: {pred_label}\nTrue: {true_label}\nConf: {confidence:.2f}")
  plt.axis('off')

plt.show()