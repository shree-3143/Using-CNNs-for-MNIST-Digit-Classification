import numpy as np
from layer import Layer

# Convolutional layer performs:
# forward propagation and backward propagation

class Convolutional(Layer):
  def __init__(self, input_shape, depth, kernel_size):

    """Converting the local variables into instance variables"""
    self.depth = depth
    self.kernel_size = kernel_size
    self.input_shape = input_shape 

    """Defining dimensions for the input block"""
    # input_shape passed in is a tuple of (depth, height, width)
    # unpacking the tuple into separate variables
    # as the 3 variables don't exist yet, order of input_shape and the 3 variables matters
    # the 3 variables should come first, before the input_shape
    input_depth, input_height, input_width = input_shape
    self.input_depth = input_depth # number of input matrices
    self.input_height = input_height # height of every input matrix OR number of lists in each matrix
    self.input_width = input_width # width of every input matrix OR number of elements in each list

    """Defining dimensions for the kernel blocks 
    (comprises of multiple kernel blocks)"""
    self.kernel_depth = depth # number of kernel blocks, equivalent to number of output matrices produced

    # as the kernel is always square, its height and width will be EQUAL
    # kernel_size is the square length
    self.kernel_height = kernel_size
    self.kernel_width = kernel_size

    # number of matrices in each kernel block
    # equivalent to the number of matrices in the input block
    # same as the depth of the input
    self.kernel_matrices = input_depth

    """Defining dimensions for the output block
    (dependent on the dimensions of the input & the kernel blocks)
    """
    self.output_depth = depth # number of output matrices, equivalent to number of kernel blocks used
    self.output_height = input_height - self.kernel_height + 1 # how many times the kernel can slide vertically against the input height
    self.output_width = input_width - self.kernel_width + 1 # how many times the kernel can slide horizontally against the input width

    """Defining dimensions for the bias block
    (same dimensions as the output block)"""
    self.bias_depth = self.output_depth
    self.bias_height = self.output_height
    self.bias_width = self.output_width

    """Defining the final shapes of the involved blocks, for forward propagation
    using dimensions from before"""

    # defining shape of input blocks (3D tensor)
    self.input_shape = input_shape 
    # defining the shape of the kernel blocks (4D tensor)
    self.kernels_shape = (self.kernel_depth, self.kernel_matrices, self.kernel_height, self.kernel_width)
    # defining the shape of the output bloack (3D tensor)
    self.output_shape = (self.output_depth, self.output_height, self.output_width)
    # defining the shape of the bias block (3D tensor)
    self.bias_shape = (self.bias_depth, self.bias_height, self.bias_width)

    """Initialising the kernels and biases with random terms"""
    self.kernels = np.random.randn(*self.kernels_shape)
    self.biases = np.random.randn(*self.bias_shape)

  
  """Function that performs forward propagation on a given input - 
  according to the "valid" cross correlation operation - and returns the output.
  
  "Valid" cross correlation: the kernel is placed entirely on top of the input, and
  we stop sliding the kernel when it hits the border of the input"""
  def forward(self, input):
    # Attributing the input to the specific object
    self.input = input
    # Initialising the output tensor with the bias values generated above
    forward_prop_output = np.copy(self.biases)


    # Looping through every kernel block in the kernel tensor
    for kernel_block_index, kernel_block in enumerate(self.kernels):
      # Keeping track of the vertical and horizontal index of the kernel on top of the input
      # This tracks the position of the kernel when being slid across the input
      for count_vertical in range(self.output_height):
        for count_horizontal in range(self.output_width):
          # Initialising the sum taken from a particular receptive field as 0
          # Receptive field = region of input that the kernel is placed on top
          FINAL = 0
          # Looping through each element in each row of the matrix in each kernel block
          # "kernel_block[0]", as there is only 1 matrix in each kernel block
          # This is because the input_depth = 1 for images from MNIST
          for row_index, row in enumerate(kernel_block[0]):
            for element_index, element in enumerate(row):
              # Accessing each element in the kernel matrix and multiplying it by its corresponding position in the input matrix
              # The input matrix is accessed by "input[0]" because the input block only has 1 matrix (depth of 1)
              # Adding the computed value to the sum for that receptive field
              FINAL += ((kernel_block[0][row_index][element_index]) * (input[0][row_index + count_vertical][element_index + count_horizontal]))
          # For each position in which the kernel sits on top of the input matrix
          # Add the computed sum from that receptive field to the relative position within the output tensor
          # This adds the computed sum to the bias corresponding the sum's position in the output tensor    
          forward_prop_output[kernel_block_index][count_vertical][count_horizontal] += FINAL

    
    # Return the final output tensor, after all computations
    return forward_prop_output

  def backward(self, output_gradient, t, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
    """Updating kernel weights"""
    kernels_gradient = np.zeros(self.kernels_shape)
    input_gradient = np.zeros(self.input_shape)

    # Finds dE/dk by performing cross correlation between input and dE/dY
    for output_matrix_index, output_matrix in enumerate(output_gradient):
      for count_vertical in range(self.kernel_size):
        for count_horizontal in range(self.kernel_size):
          FINAL = 0
          for row_index, row in enumerate(output_matrix):
            for element_index, element in enumerate(row):
              FINAL += (output_matrix[row_index][element_index] * self.input[0][row_index + count_vertical][element_index + count_horizontal])

          kernels_gradient[output_matrix_index][0][count_vertical][count_horizontal] += FINAL
    
    # dE/db = dE/dY
    biases_gradient = output_gradient 

    # with padding for full convolution
    full_conv_height = self.output_height + 2 * (self.kernel_size - 1)
    full_conv_width = self.output_width + 2 * (self.kernel_size - 1)
    full_conv_depth = self.output_depth
    full_conv_input_shape = (full_conv_depth, full_conv_height, full_conv_width)
    full_conv_input = np.zeros(full_conv_input_shape)

    # Applies padding to matrix of dE/dY
    for output_matrix_index, output_matrix in enumerate(output_gradient):
      for row_index, row in enumerate(output_matrix):
        for element_index, element in enumerate(row):
          full_conv_input[0][row_index + self.kernel_size - 1][element_index + self.kernel_size - 1] += element

    # Rotates kernel matrices within kernel block by 180 degrees
    kernels_rot_180 = np.zeros(self.kernels_shape)
    for kernel_block_index, kernel_block in enumerate(self.kernels):
      for row_index, row in enumerate(kernel_block[0]):
        for element_index, element in enumerate(row):
          kernels_rot_180[kernel_block_index][0][self.kernel_size - 1 - row_index][self.kernel_size - 1 - element_index] += element
    
    # Performs FULL convolution (cross correlation except kernel rotated by 180 degrees, and cross correlation happens whenever kernel intersects the other matrix)
    # dE/dX = dE/dY *full K
    for kernel_block_index, kernel_block in enumerate(kernels_rot_180):
      for count_vertical in range(self.input_height):
        for count_horizontal in range(self.input_width):
          FINAL = 0
          for row_index, row in enumerate(kernel_block[0]):
            for element_index, element in enumerate(row):
              FINAL += (kernel_block[0][row_index][element_index] * full_conv_input[0][row_index + count_vertical][element_index + count_horizontal])

          input_gradient[0][count_vertical][count_horizontal] += FINAL
    
    """Implementation of adam optimizer """

    # Initialise Adam moment estimates on first call
    if not hasattr(self, "v_kernels"):
      self.v_kernels = np.zeros_like(self.kernels)
      self.s_kernels = np.zeros_like(self.kernels)
      self.v_biases = np.zeros_like(self.biases)
      self.s_biases = np.zeros_like(self.biases)
    
    # Adam updates:

    # Update biased first moment estimate (momentum)
    self.v_kernels = beta1 * self.v_kernels + (1-beta1) * kernels_gradient
    self.v_biases = beta1 * self.v_biases + (1-beta1) * biases_gradient

    # Update biased second raw moment estimate (RMS)
    self.s_kernels = beta2 * self.s_kernels + (1-beta2) * np.square(kernels_gradient)
    self.s_biases = beta2 * self.s_biases + (1-beta2) * np.square(biases_gradient)

    # Compute bias corrected moments:
    v_kernels_corr = self.v_kernels / (1 - np.power(beta1, t))
    v_biases_corr = self.v_biases / (1 - np.power(beta1, t))
    s_kernels_corr = self.s_kernels / (1 - np.power(beta2, t))
    s_biases_corr = self.s_biases / (1 - np.power(beta2, t))

    # Parameter update using Adam

    self.kernels -= learning_rate * v_kernels_corr / (np.sqrt(s_kernels_corr) + epsilon)
    self.biases -= learning_rate * v_biases_corr / (np.sqrt(s_biases_corr) + epsilon)
    

