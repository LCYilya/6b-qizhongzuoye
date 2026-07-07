"""
eval_consistent_batched.py - Batch-processed consistent ASR evaluation
"""
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision.models import resnet18
from torch.utils.data import DataLoader, TensorDataset
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datasets import load_dataset
import gc

device = 'cuda'
print('Loading data...', flush=True)
mean = np.array([0.4914, 0.4822, 0.4465])
std = np.array([0.2023, 0.1994, 0.2010])
def pre(eg):
    img = np.array(eg['img']).astype(np.float32) / 255.0
    img = (img - mean) / std; img = img.transpose(2, 0, 1)
    return {'pixel_values': img, 'label': eg['label']}

ds = load_dataset('cifar10', trust_remote_code=False)
td = ds['test'].map(pre)
N = 2000
ti = torch.FloatTensor(np.stack(td['pixel_values']))[:N]
tl = torch.LongTensor(np.array(td['label']))[:N]
loader = DataLoader(TensorDataset(ti, tl), batch_size=100, shuffle=False)

net = resnet18(weights=None)
net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
net.maxpool = nn.Identity(); net.fc = nn.Linear(512, 10)
net.load_state_dict(torch.load('models/clean_model.pt'))
net = net.to(device); net.eval()

def evaluate_attack(attack_fn, attack_kwargs):
    """Evaluate attack using batched processing"""
    asr_total = 0; total = 0
    for im, lb in loader:
        im, lb = im.to(device), lb.to(device)
        with torch.no_grad():
            clean_out = net(im)
            clean_correct = clean_out.argmax(1) == lb
        xa = attack_fn(net, im, lb, **attack_kwargs)
        with torch.no_grad():
            adv_out = net(xa)
            asr_total += ((clean_correct) & (adv_out.argmax(1) != lb)).float().sum().item()
        total += lb.size(0)
    return 100.0 * asr_total / total

def fgsm(m, x, y, eps):
    x = x.clone().detach().requires_grad_(True)
    o = m(x); l = F.cross_entropy(o, y); m.zero_grad(); l.backward()
    return torch.clamp(x + eps * x.grad.sign(), -2.5, 2.5).detach()

def pgd(m, x, y, eps, alpha, steps):
    xa = x.clone().detach() + torch.zeros_like(x).uniform_(-eps, eps)
    for _ in range(steps):
        xa.requires_grad_(True)
        o = m(xa); l = F.cross_entropy(o, y); m.zero_grad(); l.backward()
        xa = xa.detach() + alpha * xa.grad.sign()
        d = torch.clamp(xa - x, -eps, eps)
        xa = torch.clamp(x + d, -2.5, 2.5)
    return xa.detach()

# FGSM
print('\nFGSM epsilon scan...', flush=True)
epsilons = [0.01, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3]
fgsm_asrs = []
for eps in epsilons:
    asr = evaluate_attack(fgsm, {'eps': eps})
    fgsm_asrs.append(asr)
    print(f'  FGSM eps={eps:.2f}: ASR={asr:.1f}%', flush=True)

plt.figure(figsize=(8, 5))
plt.plot(epsilons, fgsm_asrs, 'o-', color='#e74c3c', lw=2, markersize=8)
plt.xlabel('Perturbation Magnitude (ε)', fontsize=13)
plt.ylabel('Attack Success Rate (ASR %)', fontsize=13)
plt.title('FGSM: Epsilon vs Attack Success Rate', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
for e, a in zip(epsilons, fgsm_asrs):
    plt.annotate(f'{a:.1f}%', (e, a), textcoords='offset points', xytext=(0, 12), ha='center', fontsize=9)
plt.savefig('figures/fgsm_eps_asr.png', dpi=150, bbox_inches='tight'); plt.close()
print('Saved fgsm_eps_asr.png', flush=True)
gc.collect(); torch.cuda.empty_cache()

# PGD iter
print('\nPGD iteration scan...', flush=True)
iters = [5, 10, 15, 20, 30, 40]
pgd_asrs = []
for s in iters:
    asr = evaluate_attack(pgd, {'eps': 0.03, 'alpha': 0.007, 'steps': s})
    pgd_asrs.append(asr)
    print(f'  PGD steps={s}: ASR={asr:.1f}%', flush=True)

plt.figure(figsize=(8, 5))
plt.plot(iters, pgd_asrs, 's-', color='#2980b9', lw=2, markersize=8)
plt.xlabel('Number of Iterations', fontsize=13)
plt.ylabel('Attack Success Rate (ASR %)', fontsize=13)
plt.title('PGD (ε=0.03): Iterations vs Attack Success Rate', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
for s, a in zip(iters, pgd_asrs):
    plt.annotate(f'{a:.1f}%', (s, a), textcoords='offset points', xytext=(0, 12), ha='center', fontsize=9)
plt.savefig('figures/pgd_iter_asr.png', dpi=150, bbox_inches='tight'); plt.close()
print('Saved pgd_iter_asr.png', flush=True)
gc.collect(); torch.cuda.empty_cache()

# PGD eps
print('\nPGD epsilon scan...', flush=True)
pe = [0.01, 0.02, 0.03, 0.05, 0.08, 0.1]
pa = []
for e in pe:
    asr = evaluate_attack(pgd, {'eps': e, 'alpha': e / 4, 'steps': 20})
    pa.append(asr)
    print(f'  PGD eps={e:.2f}: ASR={asr:.1f}%', flush=True)

plt.figure(figsize=(8, 5))
plt.plot(pe, pa, 's-', color='#8e44ad', lw=2, markersize=8)
plt.xlabel('Perturbation Magnitude (ε)', fontsize=13)
plt.ylabel('Attack Success Rate (ASR %)', fontsize=13)
plt.title('PGD (steps=20): Epsilon vs Attack Success Rate', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
for e, a in zip(pe, pa):
    plt.annotate(f'{a:.1f}%', (e, a), textcoords='offset points', xytext=(0, 12), ha='center', fontsize=9)
plt.savefig('figures/pgd_eps_asr.png', dpi=150, bbox_inches='tight'); plt.close()
print('Saved pgd_eps_asr.png', flush=True)

# Attack comparison
print('\nAttack comparison...', flush=True)
fgsm_c = evaluate_attack(fgsm, {'eps': 0.03})
pgd_c = evaluate_attack(pgd, {'eps': 0.03, 'alpha': 0.007, 'steps': 20})
print(f'FGSM(0.03)={fgsm_c:.1f}%, PGD(0.03,20)={pgd_c:.1f}%', flush=True)

plt.figure(figsize=(9, 6))
vs = ['FGSM\n(White-box)', 'PGD\n(White-box)']; vals = [fgsm_c, pgd_c]
bars = plt.bar(vs, vals, color=['#e74c3c', '#2980b9'], alpha=0.8, edgecolor='gray', linewidth=1.5)
for bar, val in zip(bars, vals):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f'{val:.1f}%', ha='center', fontsize=13, fontweight='bold')
plt.ylabel('ASR (%)', fontsize=13)
plt.title('Attack Comparison (ε=0.03)', fontsize=14, fontweight='bold')
plt.grid(axis='y', alpha=0.3)
plt.savefig('figures/attack_comparison.png', dpi=150, bbox_inches='tight'); plt.close()
print('Saved attack_comparison.png', flush=True)

# Output consistent data
print('\n===== CONSISTENT DATA FOR REPORT =====', flush=True)
print('FGSM table:', flush=True)
for e, a in zip(epsilons, fgsm_asrs):
    print(f'  ε={e:.2f}: ASR={a:.1f}%')
print('PGD iter table:', flush=True)
for s, a in zip(iters, pgd_asrs):
    print(f'  steps={s}: ASR={a:.1f}%')
print('PGD eps table:', flush=True)
for e, a in zip(pe, pa):
    print(f'  ε={e:.2f}: ASR={a:.1f}%')
print('ALL DONE', flush=True)
