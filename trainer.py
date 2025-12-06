import os
import torch
import torch.utils.data as data
from torch import nn, utils
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor
from model import LitAutoEncoder
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint


encoder = nn.Sequential(nn.Linear(28 * 28, 64), nn.ReLU(), nn.Linear(64, 3))
decoder = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 28 * 28))
autoencoder = LitAutoEncoder(encoder, decoder)

transform = ToTensor()
train_set = MNIST(os.getcwd(), download=True, transform=transform)
test_set = MNIST(os.getcwd(), download=True, train=False, transform=transform)
train_set_size = int(len(train_set) * 0.9)
valid_set_size = len(train_set) - train_set_size
seed = torch.Generator().manual_seed(42)
train_set, valid_set = data.random_split(train_set, [train_set_size, valid_set_size], generator=seed)
train_loader = data.DataLoader(train_set)
valid_loader = data.DataLoader(valid_set)
test_loader = data.DataLoader(test_set)


checkpoint_callback = ModelCheckpoint(save_top_k=2, monitor="val_loss")
max_epochs = 1
trainer = L.Trainer(callbacks=[checkpoint_callback], max_epochs=max_epochs, check_val_every_n_epoch=1)
trainer.fit(model=autoencoder, train_dataloaders=train_loader, val_dataloaders=valid_loader)
trainer.test(model=autoencoder, dataloaders=test_loader)

print("Best model: ", checkpoint_callback.best_model_path)
