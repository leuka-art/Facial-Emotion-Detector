import numpy as np
import pandas as pd
import torch


def data_loader(path='../data/fer2013.csv'):
    df = pd.read_csv(path)
    return df


def data_split(df):
    training_df = df[df['Usage'] == 'Training'].drop('Usage', axis=1)
    validation_df = df[df['Usage'] == 'PublicTest'].drop('Usage', axis=1)
    final_df = df[df['Usage'] == 'PrivateTest'].drop('Usage', axis=1)
    return training_df, validation_df, final_df


def data_processing(df):
    X = np.stack(
        [np.fromstring(p, sep=' ').reshape(48, 48) for p in df['pixels']])
    y = df['emotion'].to_numpy()
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.long)

    X = X.unsqueeze(1) / 255.0
    return X, y


class FerDataset(torch.utils.data.Dataset):

    def __init__(self, image, label):
        self.images, self.labels = image, label

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (self.images[idx], self.labels[idx])
