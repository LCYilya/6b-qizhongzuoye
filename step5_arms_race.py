"""
step5_arms_race.py - 攻防军备竞赛实验
带tqdm进度条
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
from PIL import Image
import io, os
from tqdm import tqdm

os.makedirs('models', exist_ok=True)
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

def jpeg_preprocess(images, quality):
    imgs_np = images.cpu().numpy()
    defended = []
    for i in range(len(images)):
        img = imgs_np[i].transpose(1, 2, 0)
        img = img * std + mean
        img = np.clip(img, 0, 1)
        img_uint8 = (img * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_uint8)
        buf = io.BytesIO()
        pil_img.save(buf, format='JPEG', quality=quality)
        buf.seek(0)
        pil_img2 = Image.open(buf)
        img_rec = np.array(pil_img2).astype(np.float32) / 255.0
        img_rec = (img_rec - mean) / std
        img_rec = img_rec.transpose(2, 0, 1)
        defended.append(img_rec)
    return torch.FloatTensor(np.stack(defended)).to(device)

# 防御配置
defense_configs = [
    ('No Defense (Clean)', clean_model, None),
    ('Adversarial Training', at_model, None),
    ('JPEG Q=30', clean_model, 30),
    ('JPEG Q=50', clean_model, 50),
    ('AT + JPEG Q=30', at_model, 30),
]

attacks = [
    ('FGSM (ε=0.03)', lambda m, x, y: fgsm_attack(m, x, y, 0.03)),
    ('FGSM (ε=0.1)', lambda m, x, y: fgsm_attack(m, x, y, 0.1)),
    ('PGD (ε=0.03, steps=20)', lambda m, x, y: pgd_attack(m, x, y, 0.03, 0.007, 20)),
    ('PGD (ε=0.05, steps=20)', lambda m, x, y: pgd_attack(m, x, y, 0.05, 0.01, 20)),
]

num_batches = 50
results = np.zeros((len(attacks), len(defense_configs)))
clean_accs = []

print(f'\n===== 军备竞赛实验 (每项 {num_batches*100} 张测试图) =====')
for d_idx, (d_name, model, jpeg_q) in enumerate(defense_configs):
    model.eval()
    total, clean_total = 0, 0
    pbar = tqdm(test_loader, desc=f'Defense: {d_name[:20]}', position=0, leave=True)
    for batch_idx, (images, labels) in enumerate(pbar):
        if batch_idx >= num_batches:
            break
        images, labels = images.to(device), labels.to(device)
        with torch.no_grad():
            clean_out = model(images)
            clean_total += (clean_out.argmax(1) == labels).sum().item()
        total += labels.size(0)
        for a_idx, (a_name, attack_fn) in enumerate(attacks):
            x_adv = attack_fn(model, images, labels)
            if jpeg_q is not None:
                x_adv = jpeg_preprocess(x_adv, quality=jpeg_q)
            with torch.no_grad():
                adv_out = model(x_adv)
                clean_correct = clean_out.argmax(1) == labels
                adv_wrong = adv_out.argmax(1) != labels
                results[a_idx, d_idx] += (clean_correct & adv_wrong).float().sum().item()
        pbar.set_postfix({'clean': f'{100.0*clean_total/total:.1f}%'})

    clean_acc = 100.0 * clean_total / total
    clean_accs.append(clean_acc)
    print(f'  {d_name}: Clean Acc={clean_acc:.1f}%')

results_pct = 100.0 * results / (num_batches * 100)

print('\n===== 攻防结果汇总 =====')
print(f'{"Attack Method":<35}', end='')
for d_name, _, _ in defense_configs:
    print(f'{d_name[:14]:<16}', end='')
print()
print('=' * 110)
for a_idx, (a_name, _) in enumerate(attacks):
    print(f'{a_name:<35}', end='')
    for d_idx in range(len(defense_configs)):
        print(f'{results_pct[a_idx, d_idx]:>8.1f}%    ', end='')
    print()
print(f'{"Clean Accuracy":<35}', end='')
for acc in clean_accs:
    print(f'{acc:>8.1f}%    ', end='')
print()

# ============ 热力图 ============
plt.figure(figsize=(14, 8))
attack_labels_short = [a[0] for a in attacks]
defense_labels = [d[0] for d in defense_configs]
im = plt.imshow(results_pct, cmap='YlOrRd', aspect='auto', vmin=0, vmax=100)
plt.colorbar(im, label='Attack Success Rate (ASR %)')
plt.xticks(range(len(defense_labels)), defense_labels, rotation=20, ha='right', fontsize=10)
plt.yticks(range(len(attack_labels_short)), attack_labels_short, fontsize=10)
plt.title('Attack-Defense Arms Race: ASR Heatmap', fontsize=15, fontweight='bold')
for i in range(len(attack_labels_short)):
    for j in range(len(defense_labels)):
        val = results_pct[i, j]
        color = 'white' if val > 60 else 'black'
        plt.text(j, i, f'{val:.1f}%', ha='center', va='center', fontsize=10, fontweight='bold', color=color)
plt.tight_layout()
plt.savefig('figures/arms_race_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved figures/arms_race_heatmap.png')

# ============ 防御有效性柱状图 ============
plt.figure(figsize=(14, 7))
x = np.arange(len(attack_labels_short))
width = 0.17
for d_idx in range(len(defense_configs)):
    bars = plt.bar(x + d_idx * width, results_pct[:, d_idx], width,
                   label=defense_configs[d_idx][0], alpha=0.85)
plt.xlabel('Attack Method', fontsize=13)
plt.ylabel('Attack Success Rate (ASR %)', fontsize=13)
plt.title('Defense Effectiveness Across Different Attacks', fontsize=14, fontweight='bold')
plt.xticks(x + width * (len(defense_configs)-1)/2, attack_labels_short, fontsize=9, rotation=10)
plt.legend(fontsize=9, loc='upper left')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('figures/defense_effectiveness.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved figures/defense_effectiveness.png')

# ============ ASR下降比例图 ============
no_defense = results_pct[:, 0]
improvements = []
for d_idx in range(1, len(defense_configs)):
    imp = ((no_defense - results_pct[:, d_idx]) / (no_defense + 1e-8)) * 100
    improvements.append(imp)

plt.figure(figsize=(12, 6))
x = np.arange(len(attack_labels_short))
width = 0.22
for i, (d_name, imp) in enumerate(zip(defense_configs[1:], improvements)):
    bars = plt.bar(x + i * width, imp, width, label=d_name, alpha=0.85)
plt.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
plt.xlabel('Attack Method', fontsize=13)
plt.ylabel('ASR Reduction (%)', fontsize=13)
plt.title('Defense Effectiveness: ASR Reduction Relative to No Defense', fontsize=14, fontweight='bold')
plt.xticks(x + width, attack_labels_short, fontsize=9)
plt.legend(fontsize=9)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('figures/asr_reduction.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved figures/asr_reduction.png')

print('\n===== Step 5 全部完成! =====')
