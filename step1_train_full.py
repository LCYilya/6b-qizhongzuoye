"""
step1_train_full.py - 完整CIFAR-10 ResNet-18训练
带tqdm进度条和ETA预估
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.models import resnet18
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
from datasets import load_dataset
from tqdm import tqdm
import time

os.makedirs('models', exist_ok=True)
os.makedirs('figures', exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

mean = np.array([0.4914, 0.4822, 0.4465])
std = np.array([0.2023, 0.1994, 0.2010])
classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

print('Loading CIFAR-10 from HuggingFace...')
dataset = load_dataset('cifar10', trust_remote_code=False)

def preprocess_fn(example):
    img = np.array(example['img']).astype(np.float32) / 255.0
    img = (img - mean) / std
    img = img.transpose(2, 0, 1)
    return {'pixel_values': img, 'label': example['label']}

train_data = dataset['train'].map(preprocess_fn)
test_data = dataset['test'].map(preprocess_fn)
train_images = torch.FloatTensor(np.stack(train_data['pixel_values']))
train_labels = torch.LongTensor(np.array(train_data['label']))
test_images = torch.FloatTensor(np.stack(test_data['pixel_values']))
test_labels = torch.LongTensor(np.array(test_data['label']))

# 数据增强
class AugCIFAR10(torch.utils.data.Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels
    def __len__(self):
        return len(self.images)
    def __getitem__(self, idx):
        img = self.images[idx]
        lbl = self.labels[idx]
        # 随机裁剪 + 水平翻转
        h = 32
        pad = 4
        padded = torch.zeros(3, h+2*pad, h+2*pad)
        padded[:, pad:pad+h, pad:pad+h] = img
        top = np.random.randint(0, 2*pad)
        left = np.random.randint(0, 2*pad)
        img_cropped = padded[:, top:top+h, left:left+h]
        if np.random.random() > 0.5:
            img_cropped = img_cropped.flip(-1)
        return img_cropped, lbl

train_dataset = AugCIFAR10(train_images, train_labels)
test_dataset = TensorDataset(test_images, test_labels)
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=100, shuffle=False, num_workers=0)

# 构建模型
net = resnet18(weights=None)
net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
net.maxpool = nn.Identity()
net.fc = nn.Linear(512, 10)
net = net.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)

num_epochs = 100
train_losses, train_accs, test_accs = [], [], []
best_acc = 0.0
t_start = time.time()

print(f'\nStarting training for {num_epochs} epochs...')
for epoch in range(num_epochs):
    net.train()
    running_loss, correct, total = 0.0, 0, 0
    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}', leave=False)
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    train_loss = running_loss / len(train_dataset)
    train_acc = 100.0 * correct / total
    train_losses.append(train_loss)
    train_accs.append(train_acc)

    # 测试
    net.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = net(inputs)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    test_acc = 100.0 * correct / total
    test_accs.append(test_acc)
    scheduler.step()

    if test_acc > best_acc:
        best_acc = test_acc
        torch.save(net.state_dict(), 'models/clean_model.pt')

    elapsed = time.time() - t_start
    eta = elapsed / (epoch + 1) * (num_epochs - epoch - 1)
    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(f'Epoch {epoch+1:3d}/{num_epochs} | Loss: {train_loss:.4f} | Train: {train_acc:.2f}% | Test: {test_acc:.2f}% | Elapsed: {elapsed:.0f}s | ETA: {eta:.0f}s')

print(f'\nTraining complete! Best Test Acc: {best_acc:.2f}% | Total time: {time.time()-t_start:.0f}s')

# 训练曲线
plt.figure(figsize=(14, 5))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Loss', color='#e74c3c')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss Curve')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(train_accs, label='Train Accuracy', color='#2ecc71')
plt.plot(test_accs, label='Test Accuracy', color='#3498db')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.title('Training & Test Accuracy Curves')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/training_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved figures/training_curves.png')
