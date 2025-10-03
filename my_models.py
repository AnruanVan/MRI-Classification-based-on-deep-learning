import torch
import tqdm
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import lr_scheduler
import torch.backends.cudnn as cudnn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import cv2
import torchvision
from torchvision import datasets, models, transforms
from torchvision.transforms import v2
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import time
import os
import PIL
from PIL import Image
from sklearn.metrics import f1_score
cudnn.benchmark = True
from torchvision.datasets import ImageFolder
from PIL import Image, UnidentifiedImageError

import os
import random
from torchvision.datasets import ImageFolder
from PIL import Image, UnidentifiedImageError

device = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

class BaselineCNN(nn.Module):
    def __init__(self, num_classes=2, freeze_backbone=True):
        super(BaselineCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.batchnorm1 = nn.BatchNorm2d(num_features=32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 32 * 32, 128)
        self.out = nn.Linear(128, num_classes)

        # 冻结 backbone (conv + batchnorm)
        if freeze_backbone:
            for param in self.conv1.parameters():
                param.requires_grad = False
            for param in self.conv2.parameters():
                param.requires_grad = False
            for param in self.batchnorm1.parameters():
                param.requires_grad = False

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        x = self.batchnorm1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = self.out(x)
        return x

def train_model(model, loader, optimizer, num_epochs, weight=1.0, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    train_losses = []
    epoch_range = tqdm.tqdm(range(num_epochs), total=num_epochs)

    for epoch in epoch_range:
        running_loss = 0.0
        count = 0
        model.train()

        for batch in loader:
            # 适配不同数据batch格式
            if isinstance(batch, (list, tuple)):
                inputs, labels = batch
            else:
                inputs = batch['input']
                labels = batch['label']

            inputs = inputs.to(device)
            labels = labels.to(device)

            # 检查标签类型和范围
            if labels.dtype != torch.long:
                raise TypeError(f"Labels dtype should be torch.long, got {labels.dtype}")

        

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels) * weight
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            count += 1

        epoch_loss = running_loss / count if count > 0 else 0
        train_losses.append(epoch_loss)

        epoch_range.set_description(f"Epoch {epoch+1}/{num_epochs} Loss: {epoch_loss:.4f}")

    print(f'Finished Training with weight = {weight}')
    return model, train_losses

def predict(m, dl, device):
    m.eval()  # Set model to evaluation mode
    predictions = []
    true_labels = []
    
    with torch.no_grad():  # Disable gradient computation for inference
        for images, labels in dl:
            images = images.to(device)
            outputs = m(images)
            _, preds = torch.max(outputs, 1)  # Get the index of the max log-probability
            predictions.extend(preds.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())
    
    return predictions, true_labels

def result_summary(predictions, true_labels):
    # Accuracy
    accuracy = accuracy_score(true_labels, predictions)
    print(f'Accuracy: {accuracy:.4f}')

    # Confusion Matrix
    conf_matrix = confusion_matrix(true_labels, predictions)
    # y_true 是真实标签，y_pred 是预测标签（都可以是 list 或 numpy array）
    macro_f1 = f1_score(predictions, true_labels, average='macro')

    print("Macro F1 Score:", macro_f1)
    print('Confusion Matrix:')
    print(conf_matrix)

# ============= 示例训练函数 =============
def train_mixed(model, loader_main, loader_new, optimizer, num_epochs, device, alpha=0.7):
    """
    混合训练：在原数据集 (loader_main) 和新数据集 (loader_new) 上按比例训练
    alpha: 原数据集 loss 权重 (0~1)，小数据集权重 = 1 - alpha
    """

    criterion = nn.CrossEntropyLoss()
    model.to(device)

    # 确保 loader_new 不会过快耗尽
    iter_main = iter(loader_main)
    iter_new = iter(loader_new)

    train_losses = []
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        # 用较大的数据集作为主循环
        for i in tqdm.tqdm(range(len(loader_main)), desc=f"Epoch {epoch+1}/{num_epochs}"):
            try:
                inputs_main, labels_main = next(iter_main)
            except StopIteration:
                iter_main = iter(loader_main)
                inputs_main, labels_main = next(iter_main)

            try:
                inputs_new, labels_new = next(iter_new)
            except StopIteration:
                iter_new = iter(loader_new)
                inputs_new, labels_new = next(iter_new)

            inputs_main, labels_main = inputs_main.to(device), labels_main.to(device)
            inputs_new, labels_new = inputs_new.to(device), labels_new.to(device)

            optimizer.zero_grad()

            # forward
            outputs_main = model(inputs_main)
            outputs_new = model(inputs_new)

            # loss = 加权组合
            loss_main = criterion(outputs_main, labels_main)
            loss_new = criterion(outputs_new, labels_new)
            loss = alpha * loss_main + (1 - alpha) * loss_new

            # backward
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        epoch_loss = running_loss / len(loader_main)
        train_losses.append(epoch_loss)
        print(f"Epoch [{epoch+1}/{num_epochs}] Loss: {epoch_loss:.4f}")

    print("Finished Mixed Training")
    return model, train_losses

class SafeImageFolder(ImageFolder):
    def __init__(self, root, transform=None, target_transform=None, max_per_class=1000):
        super().__init__(root, transform=transform, target_transform=target_transform)

        # 构建类别到图像路径的映射
        class_to_samples = {}
        for path, label in self.samples:
            class_to_samples.setdefault(label, []).append((path, label))

        # 限制每个类别最多 max_per_class 张
        self.samples = []
        for label, samples in class_to_samples.items():
            if len(samples) > max_per_class:
                samples = random.sample(samples, max_per_class)
            self.samples.extend(samples)

        self.targets = [s[1] for s in self.samples]  # 重新构造 targets

    def __getitem__(self, index):
        path, target = self.samples[index]
        try:
            sample = self.loader(path)
        except (UnidentifiedImageError, OSError) as e:
            print(f"跳过坏图像: {path}")
            # 返回下一个图像（循环）
            return self.__getitem__((index + 1) % len(self.samples))

        if self.transform is not None:
            sample = self.transform(sample)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return sample, target

        