import numpy as np

"""Forward pass for the CNN"""
# Takes in 2 arguments:
# network - list of layers
# input - single image (28x28 MNIST image)
def predict(network, input):
  # Starts the forward pass with the image
  # Initialises output with the input image
  # Output will be updated as it passes through each layer
  output = input
  # Loops over all layers in the network, with the input passed in
  # Loops through a list of layers, where each layer is a list instance that's called on the layer
  for i, layer in enumerate(network):
    # Feeds the output through the current layer
    output = layer.forward(output)
  # transformed output
  # Returns the output - final prediction of the network
  # The result of forward propagation is the prediction - and this is the output
  return output



# Parameters taken in:
#   network - the order of layers
#   function - loss function
#   function - derivative of loss function
#   training images + labels
#   learning rate - hyperparameter
#   test data possibly passed in
"""Training function for the CNN """
def train(network, loss_fn, loss_prime_fn, x_train, y_train, x_test=None, y_test=None, epochs=20, learning_rate=0.1):
  # Completes the folowing steps for the number of epochs specified
  for epoch in range(epochs):
    # Computes loss and accuracy for each epoch
    epoch_loss = 0
    correct = 0

    # Forward pass on all images
    for x, y in zip(x_train, y_train):
      output = x 

      for layer in network:
        output = layer.forward(output)

      # Compute loss
      loss = loss_fn(y, output)
      epoch_loss += loss

      # Compute accuracy
      pred = np.argmax(output)
      true = np.argmax(y)
      if pred == true:
        correct += 1

      # Backward pass - to move backwards throughout layers and adjust kernels & biases
      grad = loss_prime_fn(y, output)
      for layer in reversed(network):
        grad = layer.backward(grad, learning_rate)
    
    # Compute average loss & training accuracy from each epoch
    epoch_loss /= len(x_train)
    accuracy = correct / len(x_train)
    print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f}, Accuracy: {accuracy:.4f}")
  
  # Final testing accuracy
  if x_test is not None and y_test is not None:
    correct_test = 0
    
    # Forward pass on all images
    for x, y in zip(x_test, y_test):
      output = x 

      for layer in network:
        output = layer.forward(output)
      
      # If the predicted value is equivalent to the actual (true) value, add 1 on to the number of correctly identified images
      if np.argmax(output) == np.argmax(y):
        correct_test += 1

    test_acc = correct_test / len(x_test)
    print(f"Final testing accuracy: {test_acc*100:.2f}%")





  