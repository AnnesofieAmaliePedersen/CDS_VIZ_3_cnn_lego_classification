# imports
import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import Flatten, Dense, BatchNormalization
from tensorflow.keras.models import Model

# create CNN model using VGG16
def CNNVGG16_model(input_shape, num_classes):

    # load model without classifier labels
    model = VGG16(
        include_top=False,
        weights='imagenet',
        pooling='avg',
        input_shape=input_shape)

    # freeze convolution layers
    for layer in model.layers:
        layer.trainable = False

    # add new classifier layers
    flat1 = Flatten()(model.output)
    class1 = Dense(128,
                   activation='relu')(flat1)
    batchnorm = BatchNormalization()(class1)
    output = Dense(num_classes,
                   activation='softmax')(batchnorm)

    # define full model
    model = Model(inputs=model.input, outputs=output)

    return model