import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score

from utils.data_loader import get_cifar_data

# The torch version is 2.5.1.
# Train time: 80.45 %
# Test score: 54.18 %

IMAGE_H, IMAGE_W, INPUT_CHANNELS = 32, 32, 3
NUMBER_OF_CLASSES = 10
BATCH_SIZE = 64
N_EPOCHS = 10


class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()

        hidden_state_size = 128

        self.lstm = nn.LSTM(input_size=IMAGE_W * INPUT_CHANNELS, hidden_size=hidden_state_size, batch_first=True)
        self.fc = nn.Linear(hidden_state_size, NUMBER_OF_CLASSES)

    def forward(self, x):
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        x = self.fc(x)
        x = F.log_softmax(x, dim=1)
        return x


if __name__ == '__main__':
    X_train, X_test, y_train, y_test = get_cifar_data()

    # Reshape for LSTM: (N, 32, 32, 3) -> (N, 32, 32*3)
    # Each row becomes a timestep with all channels concatenated
    X_train = X_train.reshape(-1, IMAGE_H, IMAGE_W * INPUT_CHANNELS)
    X_test = X_test.reshape(-1, IMAGE_H, IMAGE_W * INPUT_CHANNELS)

    print('X_train.shape', X_train.shape)
    print('X_test.shape', X_test.shape)
    print('y_train.shape', y_train.shape)
    print('y_test.shape', y_test.shape)

    print('-' * 60)
    print('The torch version is {}.'.format(torch.__version__))

    device = torch.device("cpu")

    model = Net().to(device)

    print(model)

    X_train = torch.Tensor(X_train)
    y_train = torch.Tensor(y_train)
    y_train = y_train.type(torch.LongTensor)

    train_dataset = TensorDataset(X_train, y_train)
    train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE)

    t0 = time.time()
    optimizer = optim.Adam(model.parameters())
    model.train()
    for epoch in range(0, N_EPOCHS):
        for batch_idx, (data, target) in enumerate(train_dataloader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = F.nll_loss(output, target)
            loss.backward()
            optimizer.step()

        print('Train Epoch: {} Loss: {:.6f}'.format(epoch, loss.item()))
    print("Train time: %.2f s" % (time.time() - t0))

    model.eval()
    with torch.no_grad():
        X_test = torch.Tensor(X_test)
        y_pred = model(X_test).argmax(dim=1)
        y_pred = y_pred.cpu().detach().numpy()

        score = accuracy_score(y_test, y_pred)
        print("Test score: %.2f %%" % (score * 100.0))