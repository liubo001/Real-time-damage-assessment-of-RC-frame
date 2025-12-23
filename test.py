import os
import time
import torch
import h5py
import numpy as np
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def normalize(values, min_val, max_val):
    return (values - min_val) / (max_val - min_val)


def get_dataset(fileName):
    with h5py.File(fileName, 'r') as file:
        data = file["Data"][()]

    intensitys = data[1,:] - 6
    NStories = data[2,:]
    LCols = data[5,:]
    LSpans = data[6,:]
    LBeam1s = data[7,:]
    LBeam2s = data[8,:]

    DIs = data[9,:]
    Y = np.log(DIs)

    PGAs = data[10,:]
    PGVs = data[11,:]
    VAs  = data[12,:]
    SIs  = data[13,:]
    PSA1s = data[14,:]
    PSA2s = data[15,:]
    PSA3s = data[16,:]

    EnergySpectra = data[17:,:]
    X_ES = EnergySpectra.T   # (N, 2048)

    intensity_tensor = torch.tensor(intensitys, dtype=torch.long)
    intensity_onehots = torch.nn.functional.one_hot(intensity_tensor, num_classes=3).numpy()

    StrInfo = np.column_stack((
        intensity_onehots,
        normalize(NStories, 3, 12),
        normalize(LCols, 3000, 3600),
        normalize(LSpans, 3600, 7200),
        normalize(LBeam1s, 5400, 6600),
        normalize(LBeam2s, 2400, 3600),
    ))

    GMInfo = np.column_stack((PGAs, PGVs, VAs, SIs, PSA1s, PSA2s, PSA3s))

    return StrInfo, GMInfo, X_ES, Y


class Dataset:
    def __init__(self, filepath):
        self.filepath = filepath

    def load(self):
        self.X_str, self.X_GM, self.X_ES, self.Y = get_dataset(self.filepath)


class StrModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8,64), nn.LeakyReLU(0.05),
            nn.Linear(64,64), nn.LeakyReLU(0.05),
            nn.Linear(64,8), nn.LeakyReLU(0.05),
        )
    def forward(self,x): return self.net(x)

class GMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(7,64), nn.LeakyReLU(0.05),
            nn.Linear(64,64), nn.LeakyReLU(0.05),
            nn.Linear(64,8), nn.LeakyReLU(0.05),
        )
    def forward(self,x): return self.net(x)

class ESModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1,8,2,padding='same'), nn.MaxPool1d(2), nn.LeakyReLU(0.05),
            nn.Conv1d(8,16,2,padding='same'), nn.MaxPool1d(2), nn.LeakyReLU(0.05),
            nn.Conv1d(16,32,2,padding='same'), nn.MaxPool1d(2), nn.LeakyReLU(0.05),
            nn.Conv1d(32,64,2,padding='same'), nn.MaxPool1d(2), nn.LeakyReLU(0.05),
            nn.Flatten(),
            nn.Linear(8192,64), nn.LeakyReLU(0.05),
            nn.Linear(64,16), nn.LeakyReLU(0.05),
        )
    def forward(self,x): return self.net(x)

class Model_NN(nn.Module):
    def __init__(self, esd_mean):
        super().__init__()
        self.register_buffer(
            "esd_mean",
            torch.tensor(esd_mean, dtype=torch.float32)
        )
        self.str_model = StrModel()
        self.gm_model = GMModel()
        self.es_model = ESModel()
        self.out = nn.Sequential(
            nn.Linear(33,64), nn.LeakyReLU(0.05),
            nn.Linear(64,64), nn.LeakyReLU(0.05),
            nn.Linear(64,1),
        )

    def forward(self, xs, xg, xe, flag):
        xe = xe * flag + self.esd_mean * (1 - flag)
        xe = xe.unsqueeze(1)
        h = torch.cat([
            self.str_model(xs),
            self.gm_model(xg),
            self.es_model(xe),
            flag
        ], dim=1)
        return self.out(h)


def evaluate(model, dataset, mode="full", batch_size=1):
    model.eval()
    loader = DataLoader(
        TensorDataset(
            torch.tensor(dataset.X_str).float(),
            torch.tensor(dataset.X_GM).float(),
            torch.tensor(dataset.X_ES).float(),
            torch.tensor(dataset.Y).float()
        ),
        batch_size=batch_size,
        shuffle=False
    )

    preds, trues = [], []

    with torch.no_grad():
        for batch_idx, (xs, xg, xe, y) in enumerate(loader):
            xs, xg, xe, y = xs.to(device), xg.to(device), xe.to(device), y.to(device)

            if mode == "full":
                flag = torch.ones(xs.size(0),1,device=device)
            elif mode == "no_esd":
                flag = torch.zeros(xs.size(0),1,device=device)

            else:
                raise ValueError("Unknown mode")

            pred = model(xs, xg, xe, flag)
            preds.append(pred.cpu().numpy())
            trues.append(y.cpu().numpy())
            print(f"test Batch {batch_idx + 1}/{len(loader)}")

    preds = np.concatenate(preds).squeeze()
    trues = np.concatenate(trues).squeeze()
    return preds, trues


if __name__ == "__main__":

    os.makedirs("./predicts-test", exist_ok=True)

    dataset = Dataset("..\\RealtimeData_test.h5")
    dataset.load()

    esd_mean = np.load("./model/esd_mean.npy")

    model = Model_NN(esd_mean).to(device)
    model.load_state_dict(torch.load("./model/best_model.pth", map_location=device))

    for mode in ["full", "no_esd"]:
        preds, trues = evaluate(model, dataset, mode)
        np.savetxt(f"./predicts-test/preds_{mode}.txt", preds)
        np.savetxt(f"./predicts-test/truths_{mode}.txt", trues)
        print(f"{mode} done, N={len(preds)}")
