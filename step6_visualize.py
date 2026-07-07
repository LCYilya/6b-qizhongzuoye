"""
step6_visualize.py - 对抗样本可视化与脆弱性分析
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datasets import load_dataset
import os
from tqdm import tqdm

os.makedirs('figures', exist_ok=True)
os.makedirs('adversarial_examples', exist_ok=True)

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

def unnormalize(tensor):
    img = tensor.cpu().numpy().transpose(1, 2, 0)
    img = img * std + mean
    return np.clip(img, 0, 1)

print('Loading dataset...')
dataset = load_dataset('cifar10', trust_remote_code=False)
test_data = dataset['test'].map(preprocess_fn)
test_images = torch.FloatTensor(np.stack(test_data['pixel_values']))
test_labels = torch.LongTensor(np.array(test_data['label']))
test_loader = DataLoader(TensorDataset(test_images, test_labels), batch_size=100, shuffle=False, num_workers=0)

def make_model():
    net = resnet18(weights=None)
    net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    net.fc = nn.Linear(512, 10)
    return net.to(device)

print('Loading models...')
clean_model = make_model()
clean_model.load_state_dict(torch.load('models/clean_model.pt'))
clean_model.eval()

at_model = make_model()
at_model.load_state_dict(torch.load('models/adv_trained_model.pt'))
at_model.eval()

def fgsm_attack(model, x, y, eps=0.03):
    x = x.clone().detach().requires_grad_(True)
    outputs = model(x)
    loss = F.cross_entropy(outputs, y)
    model.zero_grad()
    loss.backward()
    x_adv = x + eps * x.grad.sign()
    return torch.clamp(x_adv, -2.5, 2.5).detach()

def pgd_attack(model, x, y, eps=0.03, alpha=0.007, steps=20):
    x_adv = x.clone().detach() + torch.zeros_like(x).uniform_(-eps, eps)
    for _ in range(steps):
        x_adv.requires_grad_(True)
        outputs = model(x_adv)
        loss = F.cross_entropy(outputs, y)
        model.zero_grad()
        loss.backward()
        x_adv = x_adv.detach() + alpha * x_adv.grad.sign()
        delta = torch.clamp(x_adv - x, -eps, eps)
        x_adv = torch.clamp(x + delta, -2.5, 2.5)
    return x_adv.detach()

# ============ 可视化1: 攻击样本对比网格图 ============
print('\n=== 生成对抗样本可视化网格图 ===')
# 选择3张不同类别的图片
sample_indices = [0, 100, 200, 500, 800]
sample_imgs = test_images[sample_indices].to(device)
sample_lbls = test_labels[sample_indices].to(device)

# 确保都被正确分类
with torch.no_grad():
    preds = clean_model(sample_imgs)
for i in range(len(sample_imgs)):
    print(f'  Sample {i}: true={classes[sample_lbls[i].item()]}, pred={classes[preds[i].argmax().item()]}')

# 生成对抗样本
fgsm_advs = fgsm_attack(clean_model, sample_imgs, sample_lbls)
pgd_advs = pgd_attack(clean_model, sample_imgs, sample_lbls)

with torch.no_grad():
    fgsm_preds = clean_model(fgsm_advs).argmax(1)
    pgd_preds = clean_model(pgd_advs).argmax(1)

fig, axes = plt.subplots(len(sample_imgs), 5, figsize=(18, 3*len(sample_imgs)))
for i in range(len(sample_imgs)):
    axes[i, 0].imshow(unnormalize(sample_imgs[i]))
    axes[i, 0].set_title(f'Original\n{classes[sample_lbls[i].item()]}', fontsize=10)
    axes[i, 0].axis('off')

    axes[i, 1].imshow(unnormalize(fgsm_advs[i]))
    axes[i, 1].set_title(f'FGSM\n→ {classes[fgsm_preds[i].item()]}', fontsize=10, color='red')
    axes[i, 1].axis('off')

    axes[i, 2].imshow(unnormalize(pgd_advs[i]))
    axes[i, 2].set_title(f'PGD\n→ {classes[pgd_preds[i].item()]}', fontsize=10, color='red')
    axes[i, 2].axis('off')

    # 扰动放大 ×20
    fgsm_diff = (fgsm_advs[i] - sample_imgs[i]).abs().cpu().numpy().transpose(1, 2, 0)
    fgsm_diff = fgsm_diff / fgsm_diff.max() * 5
    axes[i, 3].imshow(np.clip(fgsm_diff, 0, 1))
    axes[i, 3].set_title(f'FGSM Perturbation\n(x20 amplified)', fontsize=10)
    axes[i, 3].axis('off')

    pgd_diff = (pgd_advs[i] - sample_imgs[i]).abs().cpu().numpy().transpose(1, 2, 0)
    pgd_diff = pgd_diff / pgd_diff.max() * 5
    axes[i, 4].imshow(np.clip(pgd_diff, 0, 1))
    axes[i, 4].set_title(f'PGD Perturbation\n(x20 amplified)', fontsize=10)
    axes[i, 4].axis('off')

plt.suptitle('Adversarial Examples: Original vs Attacked vs Perturbation (×20)', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('figures/adv_vs_clean_grid.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved figures/adv_vs_clean_grid.png')

# ============ 可视化2: 各类别ASR ============
print('\n=== 各类别ASR分析 ===')
num_batches = 50
per_class_total = np.zeros(10)
per_class_fgsm_success = np.zeros(10)
per_class_pgd_success = np.zeros(10)

for batch_idx, (images, labels) in enumerate(tqdm(test_loader, desc='Analyzing per-class ASR')):
    if batch_idx >= num_batches:
        break
    images, labels = images.to(device), labels.to(device)
    x_fgsm = fgsm_attack(clean_model, images, labels, eps=0.03)
    x_pgd = pgd_attack(clean_model, images, labels)
    with torch.no_grad():
        clean_out = clean_model(images)
        fgsm_out = clean_model(x_fgsm)
        pgd_out = clean_model(x_pgd)
        clean_correct = clean_out.argmax(1) == labels
        for c in range(10):
            cls_mask = labels == c
            per_class_total[c] += cls_mask.sum().item()
            per_class_fgsm_success[c] += ((fgsm_out.argmax(1) != labels) & clean_correct & cls_mask).sum().item()
            per_class_pgd_success[c] += ((pgd_out.argmax(1) != labels) & clean_correct & cls_mask).sum().item()

fgsm_class_asr = 100.0 * per_class_fgsm_success / np.maximum(per_class_total, 1)
pgd_class_asr = 100.0 * per_class_pgd_success / np.maximum(per_class_total, 1)

plt.figure(figsize=(14, 7))
x = np.arange(10)
width = 0.35
bars1 = plt.bar(x - width/2, fgsm_class_asr, width, label='FGSM (ε=0.03)', color='#e74c3c', alpha=0.85)
bars2 = plt.bar(x + width/2, pgd_class_asr, width, label='PGD (ε=0.03, steps=20)', color='#2980b9', alpha=0.85)
plt.xlabel('Class', fontsize=13)
plt.ylabel('Attack Success Rate (ASR %)', fontsize=13)
plt.title('Per-Class Attack Success Rate', fontsize=14, fontweight='bold')
plt.xticks(x, classes, rotation=30, fontsize=10)
plt.legend(fontsize=11)
plt.grid(axis='y', alpha=0.3)
for bar in bars1:
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{bar.get_height():.1f}', ha='center', fontsize=8)
for bar in bars2:
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{bar.get_height():.1f}', ha='center', fontsize=8)
plt.tight_layout()
plt.savefig('figures/per_class_asr.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved figures/per_class_asr.png')

# ============ 可视化3: 各模型各类别精度对比 ============
clean_class_correct = np.zeros(10)
at_class_correct = np.zeros(10)
class_total = np.zeros(10)

for images, labels in tqdm(test_loader, desc='Class-level accuracy'):
    images, labels = images.to(device), labels.to(device)
    with torch.no_grad():
        clean_out = clean_model(images)
        at_out = at_model(images)
        for c in range(10):
            cls_mask = labels == c
            class_total[c] += cls_mask.sum().item()
            clean_class_correct[c] += (clean_out.argmax(1) == labels)[cls_mask].sum().item()
            at_class_correct[c] += (at_out.argmax(1) == labels)[cls_mask].sum().item()

clean_class_acc = 100.0 * clean_class_correct / np.maximum(class_total, 1)
at_class_acc = 100.0 * at_class_correct / np.maximum(class_total, 1)

plt.figure(figsize=(14, 7))
x = np.arange(10)
width = 0.35
bars1 = plt.bar(x - width/2, clean_class_acc, width, label='Clean Model', color='#3498db', alpha=0.85)
bars2 = plt.bar(x + width/2, at_class_acc, width, label='Adversarially Trained', color='#2ecc71', alpha=0.85)
plt.xlabel('Class', fontsize=13)
plt.ylabel('Accuracy (%)', fontsize=13)
plt.title('Per-Class Accuracy: Clean Model vs Adversarially Trained Model', fontsize=14, fontweight='bold')
plt.xticks(x, classes, rotation=30, fontsize=10)
plt.legend(fontsize=11)
plt.grid(axis='y', alpha=0.3)
for bar1, bar2 in zip(bars1, bars2):
    plt.text(bar1.get_x() + bar1.get_width()/2, bar1.get_height() + 0.5, f'{bar1.get_height():.1f}', ha='center', fontsize=7)
    plt.text(bar2.get_x() + bar2.get_width()/2, bar2.get_height() + 0.5, f'{bar2.get_height():.1f}', ha='center', fontsize=7)
plt.tight_layout()
plt.savefig('figures/per_class_accuracy.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved figures/per_class_accuracy.png')

# ============ 可视化4: 最脆弱样本展示 ============
print('\n=== 最脆弱样本分析 ===')
vuln_samples = []
for idx in tqdm(range(min(500, len(test_images))), desc='Finding vulnerable samples'):
    img = test_images[idx].unsqueeze(0).to(device)
    lbl = test_labels[idx].unsqueeze(0).to(device)
    with torch.no_grad():
        pred = clean_model(img).argmax(1)
    if pred.item() != lbl.item():
        continue  # 只考虑正确分类的样本
    x_adv = fgsm_attack(clean_model, img, lbl, eps=0.03)
    with torch.no_grad():
        adv_pred = clean_model(x_adv).argmax(1)
    if adv_pred.item() != lbl.item():
        pert = (x_adv - img).norm().item()
        vuln_samples.append((pert, idx, classes[lbl.item()], classes[adv_pred.item()]))

vuln_samples.sort(key=lambda x: x[0], reverse=True)
print(f'Found {len(vuln_samples)} vulnerable samples')

top_vuln = vuln_samples[:min(9, len(vuln_samples))]
fig, axes = plt.subplots(3, 3, figsize=(12, 12))
for i, (pert, idx, true_cls, adv_cls) in enumerate(top_vuln):
    row, col = i // 3, i % 3
    img = test_images[idx]
    adv = fgsm_attack(clean_model, img.unsqueeze(0).to(device),
                     test_labels[idx].unsqueeze(0).to(device), eps=0.03).squeeze(0)
    diff = (adv - img.to(device)).abs().cpu().numpy().transpose(1, 2, 0)
    diff = diff / diff.max() * 5
    axes[row, col].imshow(unnormalize(img))
    axes[row, col].set_title(f'True: {true_cls} → {adv_cls}\nPert: {pert:.4f}', fontsize=10)
    axes[row, col].axis('off')
plt.suptitle('Most Vulnerable Samples (Easily Fooled by FGSM)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/most_vulnerable.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved figures/most_vulnerable.png')

# ============ 可视化5: t-SNE特征空间 ============
print('\n=== t-SNE特征空间可视化 ===')
from sklearn.manifold import TSNE

tsne_samples = 300
tsne_clean = []
tsne_adv = []
tsne_labels = []
tsne_types = []  # 0=clean, 1=adv

idx = 0
for images, labels in test_loader:
    if idx >= tsne_samples:
        break
    images, labels = images.to(device), labels.to(device)
    x_adv = fgsm_attack(clean_model, images, labels, eps=0.05)
    # get features from the penultimate layer
    def get_features(model, x):
        x = model.conv1(x)
        x = model.bn1(x)
        x = model.relu(x)
        x = model.maxpool(x)
        x = model.layer1(x)
        x = model.layer2(x)
        x = model.layer3(x)
        x = model.layer4(x)
        x = model.avgpool(x)
        return x.flatten(1)
    with torch.no_grad():
        feat_clean = get_features(clean_model, images)
        feat_adv = get_features(clean_model, x_adv)
    tsne_clean.append(feat_clean.cpu())
    tsne_adv.append(feat_adv.cpu())
    tsne_labels.extend(labels.cpu().numpy())
    tsne_types.extend([0] * len(labels))
    idx += len(labels)

tsne_clean = torch.cat(tsne_clean)[:tsne_samples]
tsne_adv = torch.cat(tsne_adv)[:tsne_samples]
tsne_labels = np.array(tsne_labels[:tsne_samples])
tsne_types = np.array(tsne_types[:tsne_samples])

features = torch.cat([tsne_clean, tsne_adv]).numpy()
print(f't-SNE on {features.shape[0]} samples, dim={features.shape[1]}...')
tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=500)
embeddings = tsne.fit_transform(features)

clean_emb = embeddings[:tsne_samples]
adv_emb = embeddings[tsne_samples:]

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
scatter1 = axes[0].scatter(clean_emb[:, 0], clean_emb[:, 1], c=tsne_labels, cmap='tab10', s=15, alpha=0.8)
axes[0].set_title('Clean Samples (t-SNE)', fontsize=13, fontweight='bold')
axes[0].grid(True, alpha=0.2)
plt.colorbar(scatter1, ax=axes[0], ticks=range(10), label='Class')
axes[0].set_xlabel('t-SNE dim 1')
axes[0].set_ylabel('t-SNE dim 2')

scatter2 = axes[1].scatter(adv_emb[:, 0], adv_emb[:, 1], c=tsne_labels, cmap='tab10', s=15, alpha=0.8)
axes[1].set_title('Adversarial Samples (t-SNE)', fontsize=13, fontweight='bold')
axes[1].grid(True, alpha=0.2)
plt.colorbar(scatter2, ax=axes[1], ticks=range(10), label='Class')
axes[1].set_xlabel('t-SNE dim 1')
axes[1].set_ylabel('t-SNE dim 2')
plt.tight_layout()
plt.savefig('figures/tsne_adv_vs_clean.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved figures/tsne_adv_vs_clean.png')

# ============ 可视化6: 扰动放大对比(单样本多方法) ============
print('\n=== 扰动放大对比 ===')
sample_idx = 100
img = test_images[sample_idx].unsqueeze(0).to(device)
lbl = test_labels[sample_idx].unsqueeze(0).to(device)

with torch.no_grad():
    true_class = classes[clean_model(img).argmax(1).item()]

eps_values = [0.01, 0.03, 0.05, 0.1]
fig, axes = plt.subplots(1, len(eps_values)+1, figsize=(16, 3.5))
axes[0].imshow(unnormalize(img.squeeze(0)))
axes[0].set_title(f'Original\n{true_class}', fontsize=11)
axes[0].axis('off')

for i, eps in enumerate(eps_values):
    x_adv = fgsm_attack(clean_model, img, lbl, eps=eps)
    diff = (x_adv - img).abs().squeeze(0).cpu().numpy().transpose(1, 2, 0)
    diff = diff / diff.max() * 3
    axes[i+1].imshow(np.clip(diff, 0, 1))
    with torch.no_grad():
        adv_cls = classes[clean_model(x_adv).argmax(1).item()]
    axes[i+1].set_title(f'FGSM ε={eps}\n→ {adv_cls}\nPerturbation', fontsize=10, color='red')
    axes[i+1].axis('off')
plt.suptitle('FGSM Perturbation Magnitude vs Attack Strength', fontsize=14, fontweight='bold', y=1.05)
plt.tight_layout()
plt.savefig('figures/perturbation_magnitude.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved figures/perturbation_magnitude.png')

print('\n===== Step 6 全部完成! =====')
