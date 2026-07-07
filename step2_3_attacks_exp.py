"""
step2_attacks.py - FGSM, PGD, SimBA 攻击实现 + 攻击实验
包含所有攻击函数和实验图表生成
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datasets import load_dataset
from torch.utils.data import DataLoader, TensorDataset
import os, random, math
from tqdm import tqdm

os.makedirs('models', exist_ok=True)
os.makedirs('figures', exist_ok=True)
os.makedirs('adversarial_examples', exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ============ 数据加载 ============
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
test_data = dataset['test'].map(preprocess_fn)
test_images = torch.FloatTensor(np.stack(test_data['pixel_values']))
test_labels = torch.LongTensor(np.array(test_data['label']))
test_dataset = TensorDataset(test_images, test_labels)
test_loader = DataLoader(test_dataset, batch_size=100, shuffle=False, num_workers=0)
print(f'Test samples: {len(test_images)}')

# ============ 模型加载 ============
def load_model(path='models/clean_model.pt'):
    net = resnet18(weights=None)
    net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    net.fc = nn.Linear(512, 10)
    net.load_state_dict(torch.load(path, map_location=device))
    net = net.to(device)
    net.eval()
    return net

net = load_model()

# ============ 攻击函数 ============

def fgsm_attack(model, x, y, eps):
    """Fast Gradient Sign Method"""
    x = x.clone().detach().requires_grad_(True)
    outputs = model(x)
    loss = F.cross_entropy(outputs, y)
    model.zero_grad()
    loss.backward()
    grad_sign = x.grad.sign()
    x_adv = x + eps * grad_sign
    x_adv = torch.clamp(x_adv, -2.5, 2.5)
    return x_adv.detach()

def pgd_attack(model, x, y, eps, alpha, steps):
    """Projected Gradient Descent"""
    x_adv = x.clone().detach() + torch.randn_like(x) * 1e-3
    x_adv = x_adv + torch.zeros_like(x_adv).uniform_(-eps, eps)
    for _ in range(steps):
        x_adv.requires_grad_(True)
        outputs = model(x_adv)
        loss = F.cross_entropy(outputs, y)
        model.zero_grad()
        loss.backward()
        grad = x_adv.grad.sign()
        x_adv = x_adv.detach() + alpha * grad
        delta = torch.clamp(x_adv - x, -eps, eps)
        x_adv = torch.clamp(x + delta, -2.5, 2.5)
    return x_adv.detach()

def simba_attack(model, x, y, num_iters=1000, freq=30, epsilon=0.05):
    """
    Simple Black-box Attack (SimBA)
    基于DCT基随机方向的黑盒攻击
    """
    x = x.clone().detach()
    original_output = model(x.unsqueeze(0))
    original_label = original_output.argmax(1).item()
    target_label = y.item()

    if original_label != target_label:
        return x, 0

    import scipy.fftpack as fft
    c, h, w = x.shape
    # 生成DCT基
    basis = np.zeros((h * w, h, w))
    for i in range(h):
        for j in range(w):
            basis[i * w + j, :, :] = np.outer(
                np.cos(np.pi * i / h * (np.arange(h) + 0.5)),
                np.cos(np.pi * j / w * (np.arange(w) + 0.5))
            )
    # 归一化
    for i in range(h * w):
        basis[i] /= np.linalg.norm(basis[i])
    basis = torch.FloatTensor(basis).to(device)

    queries = 0
    x_adv = x.clone()
    indices = list(range(h * w))
    random.shuffle(indices)

    for idx in indices[:num_iters]:
        if idx >= len(basis):
            continue
        d = basis[idx].reshape(1, h, w).expand(c, -1, -1) * 0.1

        for delta in [epsilon * d, -epsilon * d]:
            queries += 1
            cand = torch.clamp(x_adv + delta, -2.5, 2.5)
            out = model(cand.unsqueeze(0))
            prob = F.softmax(out, dim=1)[0, original_label].item()

            if out.argmax(1).item() != original_label:
                x_adv = cand.clone()
                return x_adv, queries

            if prob < F.softmax(model(x_adv.unsqueeze(0)), dim=1)[0, original_label].item():
                x_adv = cand.clone()
                delta = epsilon * d  # Continue in this direction
                break

        if queries % freq == 0 and queries > 0:
            out = model(x_adv.unsqueeze(0))
            if out.argmax(1).item() != original_label:
                break

    return x_adv, queries

def simba_batch(model, images, labels, num_iters=500, epsilon=0.05):
    """SimBA on a batch"""
    x_adv_list = []
    queries_list = []
    for i in range(len(images)):
        x_adv, q = simba_attack(model, images[i], labels[i], num_iters=num_iters, epsilon=epsilon)
        x_adv_list.append(x_adv)
        queries_list.append(q)
    return torch.stack(x_adv_list), queries_list

# ============ 评估函数 ============
def eval_attack(model, attack_fn, attack_kwargs, desc='', num_batches=20):
    asr_total, correct_total, total = 0, 0, 0
    all_perturbations = []
    for batch_idx, (images, labels) in enumerate(test_loader):
        if batch_idx >= num_batches:
            break
        images, labels = images.to(device), labels.to(device)
        x_adv = attack_fn(model, images, labels, **attack_kwargs)
        with torch.no_grad():
            clean_out = model(images)
            adv_out = model(x_adv)
            clean_correct = clean_out.argmax(1) == labels
            adv_wrong = adv_out.argmax(1) != labels
            asr = (clean_correct & adv_wrong).float().sum().item()
            total += labels.size(0)
            asr_total += asr
            correct_total += clean_correct.sum().item()
            pert = (x_adv - images).norm(p=float('inf'), dim=(1,2,3)).cpu().numpy()
            all_perturbations.extend(pert.tolist())
    asr = 100.0 * asr_total / total
    clean_acc = 100.0 * correct_total / total
    return asr, clean_acc, all_perturbations

# ============ 实验1: FGSM epsilon扫描 ============
print('\n=== FGSM Epsilon扫描 ===')
epsilons = [0.01, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3]
fgsm_asrs = []
for eps in epsilons:
    asr, acc, _ = eval_attack(net, fgsm_attack, {'eps': eps}, f'FGSM eps={eps}')
    fgsm_asrs.append(asr)
    print(f'  eps={eps:.2f}: ASR={asr:.1f}%, Clean Acc={acc:.1f}%')

plt.figure(figsize=(8, 5))
plt.plot(epsilons, fgsm_asrs, 'o-', color='#e74c3c', linewidth=2, markersize=8)
plt.xlabel('Perturbation Magnitude (ε)', fontsize=13)
plt.ylabel('Attack Success Rate (ASR %)', fontsize=13)
plt.title('FGSM: Epsilon vs Attack Success Rate', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.xlim(0, max(epsilons)+0.02)
plt.xticks(epsilons, [str(e) for e in epsilons])
for i, (e, a) in enumerate(zip(epsilons, fgsm_asrs)):
    plt.annotate(f'{a:.1f}%', (e, a), textcoords='offset points', xytext=(0,12), ha='center', fontsize=9)
plt.tight_layout()
plt.savefig('figures/fgsm_eps_asr.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved figures/fgsm_eps_asr.png')

# ============ 实验2: PGD 迭代次数扫描 ============
print('\n=== PGD 迭代次数扫描 ===')
pgd_eps = 0.03
pgd_alpha = 0.007
pgd_steps_list = [5, 10, 15, 20, 30, 40]
pgd_asrs = []
for steps in pgd_steps_list:
    asr, acc, _ = eval_attack(net, pgd_attack, {'eps': pgd_eps, 'alpha': pgd_alpha, 'steps': steps},
                               f'PGD steps={steps}')
    pgd_asrs.append(asr)
    print(f'  steps={steps}: ASR={asr:.1f}%, Clean Acc={acc:.1f}%')

plt.figure(figsize=(8, 5))
plt.plot(pgd_steps_list, pgd_asrs, 's-', color='#2980b9', linewidth=2, markersize=8)
plt.xlabel('Number of Iterations', fontsize=13)
plt.ylabel('Attack Success Rate (ASR %)', fontsize=13)
plt.title(f'PGD (ε={pgd_eps}): Iterations vs Attack Success Rate', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
for i, (s, a) in enumerate(zip(pgd_steps_list, pgd_asrs)):
    plt.annotate(f'{a:.1f}%', (s, a), textcoords='offset points', xytext=(0,12), ha='center', fontsize=9)
plt.tight_layout()
plt.savefig('figures/pgd_iter_asr.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved figures/pgd_iter_asr.png')

# ============ 实验3: PGD eps扫描 ============
print('\n=== PGD Epsilon扫描 ===')
pgd_eps_list = [0.01, 0.02, 0.03, 0.05, 0.08, 0.1]
pgd_eps_asrs = []
for eps in pgd_eps_list:
    asr, acc, _ = eval_attack(net, pgd_attack, {'eps': eps, 'alpha': eps/4, 'steps': 20},
                               f'PGD eps={eps}')
    pgd_eps_asrs.append(asr)
    print(f'  eps={eps:.2f}: ASR={asr:.1f}%')

plt.figure(figsize=(8, 5))
plt.plot(pgd_eps_list, pgd_eps_asrs, 's-', color='#8e44ad', linewidth=2, markersize=8)
plt.xlabel('Perturbation Magnitude (ε)', fontsize=13)
plt.ylabel('Attack Success Rate (ASR %)', fontsize=13)
plt.title('PGD (steps=20): Epsilon vs Attack Success Rate', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
for i, (e, a) in enumerate(zip(pgd_eps_list, pgd_eps_asrs)):
    plt.annotate(f'{a:.1f}%', (e, a), textcoords='offset points', xytext=(0,12), ha='center', fontsize=9)
plt.tight_layout()
plt.savefig('figures/pgd_eps_asr.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved figures/pgd_eps_asr.png')

# ============ 实验4: SimBA黑盒攻击 ============
print('\n=== SimBA黑盒攻击 ===')
simba_subset = 200  # SimBA较慢，用子集测试
simba_images = test_images[:simba_subset].to(device)
simba_labels = test_labels[:simba_subset].to(device)

# 先过滤出正确分类的样本
net.eval()
with torch.no_grad():
    preds = net(simba_images).argmax(1)
correct_mask = preds == simba_labels
correct_idx = torch.where(correct_mask)[0][:100]
simba_images_sel = simba_images[correct_idx]
simba_labels_sel = simba_labels[correct_idx]

simba_success = 0
simba_queries = []
total_attacked = len(simba_images_sel)
print(f'SimBA attacking {total_attacked} correctly classified samples...')

for i in tqdm(range(total_attacked)):
    x_adv, q = simba_attack(net, simba_images_sel[i], simba_labels_sel[i],
                            num_iters=500, epsilon=0.05)
    with torch.no_grad():
        pred_adv = net(x_adv.unsqueeze(0)).argmax(1).item()
        if pred_adv != simba_labels_sel[i].item():
            simba_success += 1
        simba_queries.append(q)

simba_asr = 100.0 * simba_success / total_attacked
print(f'SimBA ASR: {simba_asr:.1f}%  |  Avg Queries: {np.mean(simba_queries):.0f}')

plt.figure(figsize=(8, 5))
plt.hist(simba_queries, bins=20, color='#27ae60', edgecolor='white', alpha=0.7)
plt.xlabel('Number of Queries', fontsize=13)
plt.ylabel('Frequency', fontsize=13)
plt.title('SimBA: Query Count Distribution', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.axvline(np.mean(simba_queries), color='red', linestyle='--', linewidth=2,
            label=f'Mean: {np.mean(simba_queries):.0f}')
plt.legend()
plt.tight_layout()
plt.savefig('figures/simba_queries.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved figures/simba_queries.png')

# ============ 实验5: 三种攻击ASR对比 ============
print('\n=== 三种攻击ASR对比 ===')
eps_compare = 0.03
fgsm_asr_comp, _, fgsm_perts = eval_attack(net, fgsm_attack, {'eps': eps_compare},
                                            'FGSM-compare', num_batches=50)
pgd_asr_comp, _, pgd_perts = eval_attack(net, pgd_attack,
                                         {'eps': eps_compare, 'alpha': 0.007, 'steps': 20},
                                         'PGD-compare', num_batches=50)
# SimBA on small set
simba_asr_comp = simba_asr

attacks = ['FGSM', 'PGD', 'SimBA (Black-box)']
asr_values = [fgsm_asr_comp, pgd_asr_comp, simba_asr_comp]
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

# ============ 实验6: 扰动大小分布对比 ============
plt.figure(figsize=(10, 6))
plt.hist(fgsm_perts, bins=50, alpha=0.5, label=f'FGSM (mean={np.mean(fgsm_perts):.3f})', color='#e74c3c')
plt.hist(pgd_perts, bins=50, alpha=0.5, label=f'PGD (mean={np.mean(pgd_perts):.3f})', color='#2980b9')
plt.xlabel('L∞ Perturbation Magnitude', fontsize=13)
plt.ylabel('Frequency', fontsize=13)
plt.title('Perturbation Distribution Comparison (ε=0.03)', fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/perturbation_hist.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved figures/perturbation_hist.png')

print('\n=== Step 2&3 全部完成! ===')
