import numpy as np
# Imports from parent class Layer
from layer import Layer

class Reshape(Layer):
  def forward(self, input):
    # Saves the original shape of the input array
    # Needed in backpropagation to reshape gradient back to original input shape
    self.input_shape = input.shape
    return input.reshape(-1, 1) # Flatten any input into column vector
  
  def backward(self, output_gradient, learning_rate):
    # Reshapes gradient back into shape of original input
    # Allows for the previous layer to process it correctly
    return output_gradient.reshape(self.input_shape)
