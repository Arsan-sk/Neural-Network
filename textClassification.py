import tensorflow as tf
from tensorflow import keras
import numpy as np

# || Text Classification Neural Network for Movie Review ||

# ----------------Data Preprocessing----------------
data = keras.datasets.imdb
# data is review i.e sequence of worss while label store that, that perticular review is positive or negative so model will predict based on that data
(train_data, train_labels), (test_data, test_labels) = data.load_data(num_words=88000)
# num_words=88000 limits the vocabulary to the top 10,000 most frequent words because
# the IMDB dataset contains a large number of words, and we want to focus on the most relevant ones.

# print(train_data[0]) # This will print the first review as a sequence of integers each represrnts aword. as wordsare encoded as integers.
# print(train_labels[0]) # This will print the label of the first review, either 0 (negative) or 1 (positive) and so on.

word_index = data.get_word_index() # gives the tupple that have those key and values for each word that which integer signifies which word 
# word index have a all words encoded in it

# here keys = word and values are intigers
word_index = {k:(v+3) for k,v in word_index.items()} #
word_index["<PAD>"] = 0 # its add to smaller ones tomake allwords ofsame length so its eay for making array of same lengths
word_index["<START>"] = 1 # 
word_index["<UNK>"] = 2 # Unknown if the word is 
word_index["<UNUSED>"] = 3 # forunused words

# as we want word for integer reverse the key value pair
reverse_word_index = dict([(value, key) for (key, value) in word_index.items()])

# for data here we sets max length for each review is 250 if its lower it will add padding at end as "post" with value of padd 2 in both train and test datan 
train_data = keras.preprocessing.sequence.pad_sequences(train_data, value=word_index["<PAD>"], padding="post", maxlen=250)
test_data = keras.preprocessing.sequence.pad_sequences(test_data, value=word_index["<PAD>"], padding="post", maxlen=250)

# ----

# decider for terning intigers intowords is here
def decode_review(text):
    return " ".join([reverse_word_index.get(i, "?") for i in text])
# this function takes review pass each intiger as key of reverse_sord index as key to get its respective word value and return and if not exist that key its return a ?

# print(decode_review(test_data[0])) # printing the first review

# wangt to check the review is good or review is bad as final output i.e one neuron at output with 1 or 0 value or some where in between

# # -------------------Model Define------------------
# model = keras.Sequential() # ither than last timewe are using add function to add layers instead of list
# model.add(keras.layers.Embedding(88000, 16)) # takes data makes vectors for easy prediction relation building
# # embedding is something wherewe make a vector for each word inahyperspace of n dimention herre its 16 dimention with 10000 words 
# # so based on the angle difference between two words we make sure are they signifies same thing or different ascomputers cant get feeling like good and great 
# # so in embeding we make a angles between the words close with each othe less like near to 0 degree as its give 1 in return in cos funcn that is highest number show closeness 
# # while make sure that word with totally differenet meaning (not just wors here can come image audio video and etc) far away in the hyper space make close or exact 90 degree difference i.e. 0 value in cos funcn
# # example here we wnat +ve or -ve review : so if its good or great any one its show +ve review as they have low difference from +ve review and show +ve 
# model.add(keras.layers.GlobalAveragePooling1D())
# # as 16dimention with that much data is too much we use this just for normalizing data to small value like 1-100 --> 10 --> 0-1 which make computations easy less power consuming and faster
# model.add(keras.layers.Dense(16, activation="relu")) # 16 is arbitary number can take any one for dense layer [play around here to train best network with high accuracy]
# # here when actual classification done
# # Dense Layer - looks for patterns of words and try to classify them positive and negative 
# model.add(keras.layers.Dense(1, activation="sigmoid")) # Sigmoid functions are widely used in neural networks, especially in the output layer for binary classification tasks.
# # sigmoid - a mathematical function, commonly used in neural networks, that maps any input value to a range between 0 and 1
# #The output of the sigmoid function always falls between 0 and 1, making it suitable for representing probabilities or binary outcomes. 

# # This Neyral Network we make looks something like that 

# # ---------------------------Model Train------------------------------
# model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
# # optimzer - it will adjust the weights and bias based on the loss function, where adam - it is an adaptive learning rate optimization algorithm that is used to update the weights and bias
# # loss function - it will calculate the difference between the predicted output and the actual output, where binary_categorical_crossentropy is used for binary classification lets we have 0.2 and actual value is 0 so its find loss of .2 which help to adjust wight
# # metrics - it will track the accuracy of the model during training and testing

# x_val = train_data[:10000] # for validation from start till 10000 its like test data for validation 
# x_train = train_data[10000:] # for train from 10000 to end

# y_val = train_labels[:10000] # same for label its like test data for validation 
# y_train = train_labels[10000:] # samefor label

# fitModel= model.fit(x_train, y_train, epochs=40, batch_size=512, validation_data=(x_val, y_val), verbose=1)
# #  epoch - it is one complete pass through the training data, where the model will learn the patterns in the data and adjust the weights and bias accordingly
# # batch_size - how many review we are gonna give at once
# # validation_data - for validating the neural network

# results = model.evaluate(test_data, test_labels) # returns the loss value along with any metrics that were specified during the model's compilation.
# print(results)

# # model.save("TesxtNN.h5") # just like pickein ml to save model in binary formate its used with extention h5, so that we can try multiple configuration andsave model with high accuracy to use later

# # NOTE : our model is takes 2D input with batch size and words per review so we must pass both not just 1 as other wise its like passing 1D array for @d operation

# test_review = test_data[0] # cant give just a single input as sahpe / batch size is of 250
# predict = model.predict(np.expand_dims(test_review, axis=0))  # axis = 0 means add dimension befor 255 not after or its change total meaning like from 1 size batch 250 words to 250 batch size with 1 word
# print("Review: ")
# print(decode_review(test_review))
# print("Prediction " + str(predict[0]))
# print("Actual: " + str(test_labels[0]))
# print(results)

# print("Sentiment: Positive" if predict[0][0] > 0.5 else "Sentiment: Negative")

#---------------------Using savd Model-----------------------------
# here we have provided a new review out of dataset on which model is trained
def review_encode(s):
    encode = [1] # as review start with <"START"> = 1 
    for word in s:
        if word in word_index:
            encode.append(word_index[word]) # appending value (encoded intiger) for that key word
        else:
            encode.append(2) # as <"UNK"> = 2
    return encode

model = keras.models.load_model("model.h5")

with open("intersteller.txt", encoding="utf-8") as f:
    # for line in f.readlines(): # to pass one line at a time
        line = f.read() # to pass whole review
        nline = line.replace(",", "").replace(".", "").replace("(", "").replace(")", "").replace(":", "").replace("\"", "").strip().split(" ")
        encode = review_encode(nline)
        encode = keras.preprocessing.sequence.pad_sequences([encode], value=word_index["<PAD>"], padding="post", maxlen=250)
        predict = model.predict(encode)
        print(line)
        print(encode)
        print(predict[0])









# || ----------We have not test the previous model of cloth classification as uploaded just after i trained it So LETS DO IT-------------- ||