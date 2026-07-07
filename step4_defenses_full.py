"""
step4_defenses_full.py - 完整对抗训练 + JPEG压缩防御
带tqdm进度条和ETA预估
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision.models import resnet18
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datasets import load_dataset
from PIL import Image
import io, os, time
from tqdm import tqdm

os.makedirs('models', exist_ok=True)
os.makedirs('figures', exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

mean = np.array([0.4914, 0.4822, 0.4465])
std = np.array([0.2023, 0.1994, 0.2010])
classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

def preprocess_fn(example):
    img = np.array(example['img']).astype(np.float32) / 255.0
    img = (img - mean) / std
    img = img.transpose(2, 0, 1)
    return {'pixel_values': img, 'label': example['label']}

print('Loading dataset...')
dataset = load_dataset('cifar10', trust_remote_code=False)
train_data = dataset['train'].map(preprocess_fn)
test_data = dataset['test'].map(preprocess_fn)
train_images = torch.FloatTensor(np.stack(train_data['pixel_values']))
train_labels = torch.LongTensor(np.array(train_data['label']))
test_images = torch.FloatTensor(np.stack(test_data['pixel_values']))
test_labels = torch.LongTensor(np.array(test_data['label']))
train_loader = DataLoader(TensorDataset(train_images, train_labels), batch_size=128, shuffle=True, num_workers=0)
test_loader = DataLoader(TensorDataset(test_images, test_labels), batch_size=100, shuffle=False, num_workers=0)
print(f'Train: {len(train_images)}, Test: {len(test_images)}')

def make_model():
    net = resnet18(weights=None)
    net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    net.fc = nn.Linear(512, 10)
    return net.to(device)

# ============ 对抗训练 ============
print('\n===== 对抗训练 (Adversarial Training, 40 epochs) =====')
at_model = make_model()
optimizer = optim.SGD(at_model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40)
criterion = nn.CrossEntropyLoss()
t_start = time.time()

num_epochs = 40

for epoch in range(num_epochs):
    at_model.train()
    running_loss = 0.0
    pbar = tqdm(train_loader, desc=f'AT Epoch {epoch+1}/{num_epochs}', leave=False)
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device), labels.to(device)
        # PGD生成对抗样本 (7步)
        x_adv = inputs.clone().detach() + torch.zeros_like(inputs).uniform_(-0.03, 0.03)
        for _ in range(7):
            x_adv.requires_grad_(True)
            outputs = at_model(x_adv)
            loss = F.cross_entropy(outputs, labels)
            at_model.zero_grad()
            loss.backward()
            x_adv = x_adv.detach() + 0.007 * x_adv.grad.sign()
            delta = torch.clamp(x_adv - inputs, -0.03, 0.03)
            x_adv = torch.clamp(inputs + delta, -2.5, 2.5)

        # 混合训练
        mixed_x = torch.cat([inputs, x_adv], dim=0)
        mixed_y = torch.cat([labels, labels], dim=0)
        optimizer.zero_grad()
        outputs = at_model(mixed_x)
        loss = criterion(outputs, mixed_y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    scheduler.step()

    # 测试
    at_model.eval()
    test_correct = 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = at_model(inputs)
            test_correct += (outputs.argmax(1) == labels).sum().item()
    test_acc = 100.0 * test_correct / len(test_images)

    elapsed = time.time() - t_start
    eta = elapsed / (epoch + 1) * (num_epochs - epoch - 1)
    print(f'Epoch {epoch+1:2d}/{num_epochs} | Loss: {running_loss/len(train_loader):.4f} | Test Acc: {test_acc:.1f}% | Elapsed: {elapsed:.0f}s | ETA: {eta:.0f}s')

    if (epoch + 1) % 10 == 0:
        torch.save(at_model.state_dict(), 'models/adv_trained_model.pt')

torch.save(at_model.state_dict(), 'models/adv_trained_model.pt')
print(f'\nAT done! Total time: {time.time()-t_start:.0f}s')

# ============ JPEG压缩防御 ============
print('\n===== JPEG压缩防御实验 =====')
clean_model = make_model()
clean_model.load_state_dict(torch.load('models/clean_model.pt'))
clean_model.eval()
at_model.eval()

jpeg_qualities = [10, 20, 30, 50, 70, 90]
jpeg_clean_accs = []
jpeg_at_accs = []

for q in jpeg_qualities:
    clean_correct, at_correct, total = 0, 0, 0
    for images, labels in tqdm(test_loader, desc=f'JPEG Q={q}', leave=False):
        images, labels = images.to(device), labels.to(device)
        imgs_np = images.cpu().numpy()
        defended = []
        for i in range(len(images)):
            img = imgs_np[i].transpose(1, 2, 0)
            img = img * std + mean
            img = np.clip(img, 0, 1)
            img_uint8 = (img * 255).astype(np.uint8)
            pil_img = Image.fromarray(img_uint8)
            buf = io.BytesIO()
            pil_img.save(buf, format='JPEG', quality=q)
            buf.seek(0)
            pil_img2 = Image.open(buf)
            img_rec = np.array(pil_img2).astype(np.float32) / 255.0
            img_rec = (img_rec - mean) / std
            img_rec = img_rec.transpose(2, 0, 1)
            defended.append(img_rec)
        defended = torch.FloatTensor(np.stack(defended)).to(device)
        with torch.no_grad():
            out_clean = clean_model(defended)
            out_at = at_model(defended)
            clean_correct += (out_clean.argmax(1) == labels).sum().item()
            at_correct += (out_at.argmax(1) == labels).sum().item()
        total += labels.size(0)
    jpeg_clean_accs.append(100.0 * clean_correct / total)
    jpeg_at_accs.append(100.0 * at_correct / total)
    print(f'JPEG Q={q}: Clean Acc={jpeg_clean_accs[-1]:.1f}%, AT Acc={jpeg_at_accs[-1]:.1f}%')

plt.figure(figsize=(9, 6))
plt.plot(jpeg_qualities, jpeg_clean_accs, 'o-', color='#3498db', linewidth=2, markersize=8, label='Clean Model')
plt.plot(jpeg_qualities, jpeg_at_accs, 's-', color='#2ecc71', linewidth=2, markersize=8, label='AT Model')
plt.xlabel('JPEG Quality Q', fontsize=13)
plt.ylabel('Accuracy (%)', fontsize=13)
plt.title('JPEG Compression Defense: Quality vs Accuracy', fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.gca().invert_xaxis()
plt.tight_layout()
plt.savefig('figures/jpeg_q_acc.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved figures/jpeg_q_acc.png')

# 防御前后对比
with torch.no_grad():
    clean_correct = 0
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = clean_model(images)
        clean_correct += (outputs.argmax(1) == labels).sum().item()
clean_acc_baseline = 100.0 * clean_correct / len(test_images)

at_model.eval()
with torch.no_grad():
    at_correct = 0
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = at_model(images)
        at_correct += (outputs.argmax(1) == labels).sum().item()
at_acc_baseline = 100.0 * at_correct / len(test_images)

plt.figure(figsize=(10, 6))
models_names = ['Clean Model\n(No Defense)', 'Adversarial\nTraining', 'Clean+JPEG\n(Q=50)', 'AT+JPEG\n(Q=50)', 'Clean+JPEG\n(Q=10)', 'AT+JPEG\n(Q=10)']
acc_values = [clean_acc_baseline, at_acc_baseline, jpeg_clean_accs[3], jpeg_at_accs[3], jpeg_clean_accs[0], jpeg_at_accs[0]]
colors = ['#95a5a6', '#2ecc71', '#85c1e9', '#82e0aa', '#e74c3c', '#e67e22']
bars = plt.bar(models_names, acc_values, color=colors, alpha=0.85, edgecolor='gray', linewidth=1.5)
for bar, val in zip(bars, acc_values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.4, f'{val:.1f}%', ha='center', fontsize=10, fontweight='bold')
plt.ylabel('Clean Test Accuracy (%)', fontsize=13)
plt.title('Defense Methods: Clean Accuracy Comparison', fontsize=14, fontweight='bold')
plt.grid(axis='y', alpha=0.3)
plt.ylim(0, max(acc_values) * 1.3)
plt.tight_layout()
plt.savefig('figures/defense_clean_acc.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved figures/defense_clean_acc.png')

print('\n===== Step 4 防御实验全部完成! =====')
