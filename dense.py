import numpy as np
from layer import Layer

"""Dense (fully connected) layer connects every input neuron to every output neuron to perform a linear transformation"""
# Refer to comments in convolutional.py to thoroughly understand forward and backwards propagation


class Dense(Layer):
  # Initialises Dense layer with input and output sizes
  def __init__(self, input_size=None, output_size=1):
    self.input_size = input_size # Number of input neurons (features)
    self.output_size = output_size # Number of output neurons
    self.weights = None # Placeholder for weight matrix; intialised during first forward pass
    self.bias = None # Placeholder for bias vector; intialised during first forward pass
    self.input = None # stores the input for use during backpropagation

  """Forward propagation: calculate output of the layer"""
  def forward(self, input):
    # Ensure input is a column vector
    if input.ndim == 1:
      input = input.reshape(-1, 1) # Convert 1D vector into a (n, 1) column vector
    
    # If weights and biases aren't initialised yet
    if self.weights is None:
      self.input_size = input.shape[0] # set the input size based on the incoming data
      # Initialise weights with small random values
      self.weights = np.random.randn(self.output_size, self.input_size) * 0.01
      # Initialise bias as zeroes
      self.bias = np.zeros((self.output_size, 1))
    
    self.input = input # Store input for use in backward pass
    # Compute output: weighted sum of inputs + bias
    return np.dot(self.weights, self.input) + self.bias 
  
  """Backward propagation: compute gradients and update parameters"""
  def backward(self, output_gradient, learning_rate):
    weights_gradient = np.dot(output_gradient, self.input.T) # Compute gradients of weights
    input_gradient = np.dot(self.weights.T, output_gradient) # Computes gradient of input to pass to previous layer (previous layer's output gradient)
    self.weights -= learning_rate * weights_gradient # Update weights using gradient descent
    self.bias -= learning_rate * output_gradient # Update bias using gradient descent

    # Return the input gradient to propagate backwards through the network
    return input_gradient
  

  