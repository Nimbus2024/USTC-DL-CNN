import torch
import torch.nn as nn
import matplotlib.pyplot as plt  # 绘图必备

from tqdm import tqdm

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

from evaluate import test,plot_confusion_matrix

from torchinfo import summary

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

import random
seed = 42
random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# 让 CuDNN 确定性，保证完全复现
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

import shutil

import os

# class ConvBlock(nn.Module):
#     def __init__(self, inchannels = 3, outchannels = 10,kernel_size = 3, padding = 1):
#         super(ConvBlock, self).__init__()
#         self.hidchannels = inchannels//2 if inchannels//2 > 0 else 1
#         layers = []
#         layers.append(nn.Conv2d(in_channels=inchannels, out_channels=self.hidchannels, kernel_size=1, padding=0))
#         layers.append(nn.ReLU())
#         layers.append(nn.Conv2d(in_channels=self.hidchannels, out_channels=self.hidchannels, kernel_size=kernel_size, padding=padding))
#         layers.append(nn.ReLU())
#         layers.append(nn.Conv2d(in_channels=self.hidchannels, out_channels=outchannels, kernel_size=1, padding=0))
#         layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
#         self.conv = nn.Sequential(*layers)

#     def forward(self, x):
#         x = self.conv(x)
#         return x

class ConvBlock(nn.Module):
    def __init__(self, inchannels=3, outchannels=10, kernel_size=3, padding=1):
        super().__init__()
        self.hidchannels = inchannels // 2 if inchannels // 2 > 0 else 1

        self.main = nn.Sequential(
            nn.Conv2d(inchannels, self.hidchannels, 1, padding=0),
            nn.ReLU(),
            nn.Conv2d(self.hidchannels, self.hidchannels, kernel_size, padding=padding),
            nn.ReLU(),
            nn.Conv2d(self.hidchannels, outchannels, 1, padding=0),
        )

        self.downsample = None
        if inchannels != outchannels:
            self.downsample = nn.Conv2d(inchannels, outchannels, 1, bias=False)
            with torch.no_grad():
                self.downsample.weight.copy_(torch.eye(outchannels, inchannels).view(outchannels, inchannels, 1, 1))
            self.downsample.weight.requires_grad = False  

        # self.pool = nn.MaxPool2d(2, 2)
        self.pool = nn.AvgPool2d(2, 2)

    def forward(self, x):
        residual = self.downsample(x) if self.downsample is not None else x
        out = self.main(x)
        out = out + residual
        out = self.pool(out)
        return out

class CNN(nn.Module):
    def __init__(self, inchannels = 3, hidchannels = 16, outchannels = 10):
        super(CNN, self).__init__()
        blocks = []
        k = 3
        p = k//2
        blocks.append(ConvBlock(inchannels=inchannels, outchannels=hidchannels, kernel_size=k, padding=p)) #14
        blocks.append(ConvBlock(inchannels=hidchannels, outchannels=hidchannels, kernel_size=k, padding=p)) #7
        blocks.append(ConvBlock(inchannels=hidchannels, outchannels=outchannels, kernel_size=k, padding=p)) #3
        
        # blocks.append(ConvBlock(inchannels=inchannels, outchannels=outchannels, kernel_size=3, padding=1)) #14

        # blocks.append(ConvBlock(inchannels=inchannels, outchannels=hidchannels, kernel_size=k, padding=p)) #14
        # blocks.append(ConvBlock(inchannels=hidchannels, outchannels=outchannels, kernel_size=k, padding=p)) #7

        # blocks.append(ConvBlock(inchannels=inchannels, outchannels=hidchannels, kernel_size=3, padding=1)) #14
        # blocks.append(ConvBlock(inchannels=hidchannels, outchannels=hidchannels, kernel_size=3, padding=1)) #7
        # blocks.append(ConvBlock(inchannels=hidchannels, outchannels=hidchannels, kernel_size=3, padding=1)) #3
        # blocks.append(ConvBlock(inchannels=hidchannels, outchannels=outchannels, kernel_size=3, padding=1)) #1
        
        blocks.append(nn.Flatten(start_dim=2))
        blocks.append(nn.Linear(in_features=3*3, out_features=1))
        blocks.append(nn.Flatten(start_dim=1))
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):
        return self.blocks(x)
    
    def load_model(self, path='best_model.pth'):
        self.load_state_dict(torch.load(path))

def plot_loss_curve(train_losses, val_losses, save_path="loss_curve.png"):
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train Loss", linewidth=2, color="#3366ff")
    plt.plot(val_losses, label="Val Loss", linewidth=2, color="#ff4444")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train & Validation Loss Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"\n 损失曲线已保存至：{save_path}")

class Trainer():
    def __init__(self, model, optimizer, criterion):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.best_val_loss = float('inf')
        self.patience = 5

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.writer = SummaryWriter(log_dir=f"/root/tf-logs/run_{timestamp}")

        self.train_loss_history = []
        self.val_loss_history = []

    def train_epoch(self, train_loader: DataLoader, val_loader: DataLoader, epoch: int, num_epochs: int):
        self.model.train()
        epochbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} Training', unit='batch',leave=False)
        train_loss = 0.0
        for images, labels in epochbar:
            images = images.to(device)
            labels = labels.to(device)
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            train_loss += loss.item()
            epochbar.set_postfix({'batch_loss': loss.item()})

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        train_loss /= len(train_loader)

        self.model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                val_loss += loss.item()
            val_loss /= len(val_loader)

        if val_loss > self.best_val_loss:
            self.patience -= 1
        else:
            self.best_val_loss = val_loss
            torch.save(self.model.state_dict(), 'best_model.pth')

        return train_loss, val_loss
    
    def fit(self, train_loader: DataLoader, val_loader: DataLoader, num_epochs: int):
        trainbar = tqdm(range(num_epochs), desc='Total', unit='epoch')
        for epoch in trainbar:
            train_loss, val_loss = self.train_epoch(train_loader, val_loader, epoch, num_epochs)

            self.writer.add_scalar("Train Loss", train_loss, epoch)
            self.writer.add_scalar("Val Loss", val_loss, epoch)
            
            self.train_loss_history.append(train_loss)
            self.val_loss_history.append(val_loss)

            trainbar.set_postfix({'Train Loss': train_loss, 'Val Loss': val_loss})
            if self.patience <= 0:
                print('Early stopping triggered.')
                break

        self.writer.close()
        plot_loss_curve(self.train_loss_history, self.val_loss_history)
        

def data_preprocess():
    train_val_dataset = datasets.FashionMNIST(root='./data', train=True, transform=transforms.ToTensor(), download=False)
    test_dataset = datasets.FashionMNIST(root='./data', train=False, transform=transforms.ToTensor(), download=False)

    train_size = int(0.8 * len(train_val_dataset))
    val_size = len(train_val_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(train_val_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True,num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False,num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False,num_workers=4)
    return train_loader, val_loader , test_loader

if __name__ == "__main__":
    model = CNN(inchannels=1, outchannels=10).to(device)
    
    from torchinfo import summary

    summary(
        model=model,
        input_size=(1, 1, 28, 28),  
        col_width=20,
        col_names=["input_size", "output_size", "num_params", "trainable"],
        row_settings=["var_names"]
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    trainer = Trainer(model, optimizer, criterion)

    train_loader, val_loader, test_loader = data_preprocess()
    trainer.fit(train_loader, val_loader, num_epochs=200)

    model.load_state_dict(torch.load("best_model.pth"))  # 加载最优模型

    #按时间戳保存到./pth目录下
    # 获取 tensorboard 对应的时间戳（和日志目录完全一致）
    timestamp = trainer.writer.log_dir.split("/")[-1].replace("run_", "")
    target_path = f"./pth/best_model_{timestamp}.pth"
    os.makedirs("pth", exist_ok=True)
    shutil.copy("best_model.pth", target_path)

    # test_loss, y_true, y_pred = test(model, test_loader, criterion, device)
    # print(f"\n Test Loss: {test_loss:.4f}")
    # plot_confusion_matrix(y_true, y_pred)