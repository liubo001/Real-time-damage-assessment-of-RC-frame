import os
import time
import torch
import h5py
import numpy as np
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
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
    X_ES = EnergySpectra.T
    esd_mean = np.mean(X_ES, axis=0)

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

    return StrInfo, GMInfo, X_ES, Y, esd_mean


class Dataset:
    def load(self):
        self.X_str_train, self.X_GM_train, self.X_ES_train, self.Y_train, esd_mean = \
            get_dataset("..\\RealtimeData_train.h5")

        self.X_str_val, self.X_GM_val, self.X_ES_val, self.Y_val, _ = \
            get_dataset("..\\RealtimeData_val.h5")

        self.esd_mean = esd_mean
        np.save("./model/esd_mean.npy", esd_mean)


class EarlyStopping:
    def __init__(self, patience=10, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.counter = 0
        self.stop = False

    def step(self, loss):
        if loss < self.best_loss - self.min_delta:
            self.best_loss = loss
            self.counter = 0
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True
            return False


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
        self.register_buffer("esd_mean", torch.tensor(esd_mean,dtype=torch.float32))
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


def train(batch_size=256, nb_epoch=100):
    dataset = Dataset()
    dataset.load()

    model = Model_NN(dataset.esd_mean).to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    stopper = EarlyStopping()

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(dataset.X_str_train).float(),
            torch.tensor(dataset.X_GM_train).float(),
            torch.tensor(dataset.X_ES_train).float(),
            torch.tensor(dataset.Y_train).float()
        ), batch_size=batch_size, shuffle=True)

    val_loader = DataLoader(
        TensorDataset(
            torch.tensor(dataset.X_str_val).float(),
            torch.tensor(dataset.X_GM_val).float(),
            torch.tensor(dataset.X_ES_val).float(),
            torch.tensor(dataset.Y_val).float()
        ), batch_size=batch_size, shuffle=False)

    best_loss = float('inf')
    train_losses = []
    val_losses = []
    for epoch in range(nb_epoch):
        running_loss = 0.0
        model.train()
        for xs, xg, xe, y in train_loader:
            xs, xg, xe, y = xs.to(device), xg.to(device), xe.to(device), y.to(device)
            flag = (torch.rand(xs.size(0),1,device=device) > 0.3).float()

            pred = model(xs, xg, xe, flag)
            loss = criterion(pred.squeeze(), y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        running_losses = running_loss / len(train_loader)
        train_losses.append(running_losses)

        model.eval()
        with torch.no_grad():
            val_loss = 0
            for xs, xg, xe, y in val_loader:
                xs, xg, xe, y = xs.to(device), xg.to(device), xe.to(device), y.to(device)
                flag = torch.ones(xs.size(0),1,device=device)
                val_loss += criterion(
                    model(xs, xg, xe, flag).squeeze(), y
                ).item()

        val_loss /= len(val_loader)
        val_losses.append(val_loss)

        print(f"Epoch [{epoch + 1}/{nb_epoch}], Loss: {running_losses:.4f}, Val Loss: {val_loss:.4f}")
        torch.save(model.state_dict(), f"./model/model_{epoch + 1}_{val_loss:.4f}.pth")

        if stopper.step(val_loss):
            torch.save(model.state_dict(), "./model/best_model.pth")

        if stopper.stop:
            print("Early stopping triggered.")
            break

    np.savetxt("./result_data/train_losses.txt", train_losses, fmt="%s")
    np.savetxt("./result_data/val_losses.txt", val_losses, fmt="%s")
    print("Training and validation losses saved.")

    iters = range(epoch + 1)
    plt.figure()
    plt.plot(iters, train_losses, 'k', label='train loss')
    plt.plot(iters, val_losses, 'r', label='val loss')
    plt.grid(True)
    plt.xlabel("Epoch")
    plt.ylabel('loss')
    plt.legend(loc="upper right")
    plt.savefig("./result_data/loss.png")


if __name__ == "__main__":
    os.makedirs("./model", exist_ok=True)
    os.makedirs("./result_data", exist_ok=True)

    batch_size, nb_epoch = 256, 100
    train(batch_size, nb_epoch)
