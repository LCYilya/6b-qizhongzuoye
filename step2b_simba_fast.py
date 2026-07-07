"""
step2b_simba_fast.py - 快速SimBA黑盒攻击 + 攻击对比图
使用随机方向替代DCT基，大幅加速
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
import os, random

os.makedirs('figures', exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

mean = np.array([0.4914, 0.4822, 0.4465])
std = np.array([0.2023, 0.1994, 0.2010])

def preprocess_fn(example):
    img = np.array(example['img']).astype(np.float32) / 255.0
    img = (img - mean) / std
    img = img.transpose(2, 0, 1)
    return {'pixel_values': img, 'label': example['label']}

print('Loading dataset...')
dataset = load_dataset('cifar10', trust_remote_code=False)
test_data = dataset['test'].map(preprocess_fn)
test_images = torch.FloatTensor(np.stack(test_data['pixel_values']))
test_labels = torch.LongTensor(np.array(test_data['label']))

def make_model():
    net = resnet18(weights=None)
    net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    net.fc = nn.Linear(512, 10)
    return net.to(device)

net = make_model()
net.load_state_dict(torch.load('models/clean_model.pt'))
net.eval()
print('Model loaded.')

def simba_fast(model, x, y, num_iters=300, epsilon=0.1):
    """快速SimBA: 使用随机各向同性方向替代DCT基"""
    x = x.clone().detach()
    with torch.no_grad():
        out = model(x.unsqueeze(0))
    orig_label = out.argmax(1).item()
    orig_prob = F.softmax(out, dim=1)[0, orig_label].item()

    x_adv = x.clone()
    h, w = x.shape[1], x.shape[2]
    for _ in range(num_iters):
        d = torch.randn(3, h, w, device=device)
        d = d / (d.norm() + 1e-8)

        for sign in [epsilon, -epsilon]:
            cand = torch.clamp(x_adv + sign * d, -2.5, 2.5)
            with torch.no_grad():
                out_cand = model(cand.unsqueeze(0))
            if out_cand.argmax(1).item() != orig_label:
                return cand, _ + 1
            prob_new = F.softmax(out_cand, dim=1)[0, orig_label].item()
            if prob_new < orig_prob:
                x_adv = cand
                orig_prob = prob_new
                break
    return x_adv, num_iters

# 只选前50个正确分类的样本
with torch.no_grad():
    preds = net(test_images[:500].to(device)).argmax(1)
correct_idx = torch.where(preds == test_labels[:500].to(device))[0][:50]

print(f'Running SimBA on {len(correct_idx)} samples...')
simba_success = 0
simba_queries = []
for i, idx in enumerate(correct_idx):
    img = test_images[idx].to(device)
    lbl = test_labels[idx].to(device)
    x_adv, q = simba_fast(net, img, lbl, num_iters=300, epsilon=0.1)
    with torch.no_grad():
        pred_adv = net(x_adv.unsqueeze(0)).argmax(1).item()
        if pred_adv != lbl.item():
            simba_success += 1
        simba_queries.append(q)
    if (i+1) % 10 == 0:
        print(f'  [{i+1}/50] ASR so far: {100.0*simba_success/(i+1):.1f}%')

simba_asr = 100.0 * simba_success / len(correct_idx)
print(f'\nSimBA ASR: {simba_asr:.1f}% | Avg Queries: {np.mean(simba_queries):.0f}')

# 查询次数分布
plt.figure(figsize=(8, 5))
plt.hist(simba_queries, bins=15, color='#27ae60', edgecolor='white', alpha=0.7)
plt.xlabel('Number of Queries', fontsize=13)
plt.ylabel('Frequency', fontsize=13)
plt.title('SimBA (Black-box): Query Count Distribution', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.axvline(np.mean(simba_queries), color='red', linestyle='--', lw=2, label=f'Mean: {np.mean(simba_queries):.0f}')
plt.legend()
plt.tight_layout()
plt.savefig('figures/simba_queries.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved figures/simba_queries.png')

# 三种攻击ASR对比图
eps_compare = 0.03

def fgsm_attack(model, x, y, eps):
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

test_loader = DataLoader(TensorDataset(test_images, test_labels), batch_size=100, shuffle=False)
fgsm_asr_comp = 0
pgd_asr_comp = 0
total = 0
for images, labels in test_loader:
    images, labels = images.to(device), labels.to(device)
    x_fgsm = fgsm_attack(net, images, labels, eps_compare)
    x_pgd = pgd_attack(net, images, labels)
    with torch.no_grad():
        clean_out = net(images)
        clean_correct = clean_out.argmax(1) == labels
        fgsm_asr_comp += ((net(x_fgsm).argmax(1) != labels) & clean_correct).sum().item()
        pgd_asr_comp += ((net(x_pgd).argmax(1) != labels) & clean_correct).sum().item()
    total += labels.size(0)
fgsm_asr_comp = 100.0 * fgsm_asr_comp / total
pgd_asr_comp = 100.0 * pgd_asr_comp / total

attacks = ['FGSM\n(White-box)', 'PGD\n(White-box)', 'SimBA\n(Black-box)']
asr_values = [fgsm_asr_comp, pgd_asr_comp, simba_asr]
colors = ['#e74c3c', '#2980b9', '#27ae60']

plt.figure(figsize=(9, 6))
bars = plt.bar(attacks, asr_values, color=colors, alpha=0.8, edgecolor='gray', linewidth=1.5)
for bar, val in zip(bars, asr_values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
             f'{val:.1f}%', ha='center', fontsize=13, fontweight='bold')
plt.ylabel('Attack Success Rate (ASR %)', fontsize=13)
plt.title(f'Attack Method Comparison (ε={eps_compare})', fontsize=14, fontweight='bold')
plt.grid(axis='y', alpha=0.3)
plt.ylim(0, max(asr_values) * 1.3)
plt.tight_layout()
plt.savefig('figures/attack_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved figures/attack_comparison.png')

print('\nSimBA done!')
