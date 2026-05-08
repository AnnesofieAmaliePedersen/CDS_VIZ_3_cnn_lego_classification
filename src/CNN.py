# imports
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Activation, Flatten, Dense, Input

# create CNN model
def CNN_model(input_shape, num_classes):

    # define model
    model = Sequential()
    model.add(Input(shape=input_shape))

    # first set of layers
    model.add(Conv2D(32, (3,3), padding="same"))
    model.add(Activation("relu"))
    model.add(MaxPooling2D(pool_size=(2,2)))

    # second set of layers
    model.add(Conv2D(50, (3,3), padding="same"))
    model.add(Activation("relu"))
    model.add(MaxPooling2D(pool_size=(2,2)))

    # FC layer
    model.add(Flatten())
    model.add(Dense(128))
    model.add(Activation("relu"))

    # softmax classifier
    model.add(Dense(num_classes))
    model.add(Activation("softmax"))

    return model