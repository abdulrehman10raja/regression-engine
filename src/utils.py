import numpy as np
import pandas as pd
import os


def load_dataset(name, config):
    path = config.DATASETS[name]
    df = pd.read_csv(path)
    if name == "synthetic":
        X = df[["sqft", "bedrooms", "bathrooms", "age"]].values
        y = df["price"].values
        feature_names = ["sqft", "bedrooms", "bathrooms", "age"]
    else:
        X = df[["hours_studied"]].values
        y = df["score"].values
        feature_names = ["hours_studied"]
    return X, y, feature_names


def save_weights(model, path="outputs/models"):
    os.makedirs(path, exist_ok=True)
    np.save(os.path.join(path, "weights.npy"), model.weights)
    np.save(os.path.join(path, "bias.npy"), np.array([model.bias]))


def load_weights(model, path="outputs/models"):
    model.weights = np.load(os.path.join(path, "weights.npy"))
    model.bias    = float(np.load(os.path.join(path, "bias.npy"))[0])
    return model
