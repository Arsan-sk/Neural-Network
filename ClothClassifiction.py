import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt

data = keras.datasets.fashion_mnist

(train_images, train_labels), (test_images, test_labels) = data.load_data() # this load datasets accouding to train and test split as intigrated with keras if we have personal data we have to do it by ourself
# here we have total of 10labels from 0-9 each represent a different classsuch as T-shirt, Trouser, Pullover, etc.

class_name = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
              'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# print(train_labels[4])  # have a label based on classification

# each image is store as a 28x28 pixel array where each pixel is represented by a value between 0 and 255 its ina grayscale where each channel have same value like 0-0-0 or 255-255-255
# total 28 arrays each with 28 values

# print(train_images[4])  # this is the image data

# as value is between 0-255 we can normalize it to be between 0-1 by dividing by 255 to make it easier for the model to learn
train_images = train_images / 255.0 
test_images = test_images / 255.0

# plt.imshow(train_images[4], cmap=plt.cm.binary)  # cmap is used to set the color map, binary is for black and white
# plt.show()

# now as forinput instead of providing array such as  [[1][2][3]] we flatten it for neural network to 1D as [1, 2, 3] 
# and in our case since its 28x28 we will have 784 values in total i.e 784 input neurons

# as for the output side we have 0-9 labels so we will use softmax activation function to get the probability of each clas
#  and based on the class with high robabilityit will adjust the weights and bias accordingly and will learn the pattern
# softmax activation - it will convert the output to a probability distribution where the sum of all probabilities is 1

# we add a hidden layer now why is it so its for the model to learn the complex patterns in the data based on different combinations of pixels
# we will use 128 neurons in the hidden layer and use relu activation function to introduce non-linearity 
# relu activation - it will set all negative values to 0 and keep positive values as is, this helps the model to learn complex patterns

model = keras.Sequential([
    keras.layers.Flatten(input_shape=(28, 28)), # flatten the input image to 1D array of 784 values
    keras.layers.Dense(128, activation='relu'), # dense layer with 128 neurons and relu activation
    keras.layers.Dense(10, activation='softmax') # output layer with 10 neurons and softmax activation
])

# model specification
model.compile(optimizer='adam',  loss='sparse_categorical_crossentropy', metrics=['accuracy']) # compile the model with adam optimizer, loss function and metrics to track
# optimzer - it will adjust the weights and bias based on the loss function, where adam - it is an adaptive learning rate optimization algorithm that is used to update the weights and bias
# loss function - it will calculate the difference between the predicted output and the actual output, where sparse_categorical_crossentropy is used for multi-class classification problems
# metrics - it will track the accuracy of the model during training and testing

model.fit(train_images, train_labels, epochs=5) # train the model for 5 epochs
#  epoch - it is one complete pass through the training data, where the model will learn the patterns in the data and adjust the weights and bias accordingly
# epoch example based onthe dataset we have of cloths class with epoch = 5 - Lets say we have 1000 images of cloths, so in the first epoch the model will learn from the first 1000 images, in the second epoch it will learn from the same 1000 images again but with adjusted weights and bias, and so on for 5 epochs
# after 5 epochs the model will have learned the patterns in the data and will be able to predict the labels for the test data 

# test_loss, test_acc = model.evaluate(test_images, test_labels) # evaluate the model on the test data 
# print('Test accuracy:', test_acc) # print the accuracy of the model on the test data

prediction = model.predict(test_images) # predict the labels for the test data
# prediction will be an array of probabilities for each class, where the class with the highest probability will be the predicted class
# we can use argmax to get the index of the class with the highest probability

# print(prediction[0])  # print the probabilities for the first test image
# # this will show the probabilities for each class for the first test image
# # [9.1553638e-06 8.8133509e-09 8.4154306e-07 1.0152529e-07 5.8776305e-07
# #  2.9590527e-02 3.1566908e-06 3.0543940e-02 9.0268724e-05 9.3976146e-01]

# print('\nPredicted class for the first test image:')
# print(class_name[np.argmax(prediction[0])])  # print the predicted class for the first test image
# # np.argmax will return the index of the class with the highest probability, which is the predicted class
# Predicted class for the first test image:
# Ankle boot

# Now we will visualize the predictions for the first 5 test images
for i in range(5):
    plt.grid(False)  # disable the grid
    plt.imshow(test_images[i], cmap=plt.cm.binary)  # show the test image
    plt.xlabel('Actual: ' + class_name[test_labels[i]])  # show the actual label
    plt.title('Predicted: ' + class_name[np.argmax(prediction[i])])  # show the predicted label
    plt.show()  # show the image with actual and predicted labels