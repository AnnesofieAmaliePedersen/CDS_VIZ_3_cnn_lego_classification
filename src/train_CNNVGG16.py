# imports
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report
from load_data import load_data
from CNNVGG16 import CNNVGG16_model
import os
import tensorflow as tf

# train
def train_CNNVGG16_model(data_dir):

    # load data
    train_ds, val_ds, class_names = load_data(data_dir)
    num_classes = len(class_names)

    # create model
    model = CNNVGG16_model((224, 224, 3), num_classes)

    # compile
    model.compile(loss="sparse_categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"])

    # train
    H = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=20,
        verbose=1)

    # predictions
    y_true = []
    y_pred = []

    for images, labels in val_ds:
        preds = model.predict(images)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))

    # report
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names)

    return model, H, report