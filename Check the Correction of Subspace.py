"""
Dynamic Covariance Calibration for OOD Detection
=================================================
Modified version:
1. Output variance statistics for each method
2. Check if V_bottom vectors are null space
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
plt.style.use('seaborn-v0_8-whitegrid')

# =========================================================
# 0) Basic Utilities
# =========================================================
def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def auroc_id_vs_ood(id_scores, ood_scores):
    y_true = np.concatenate([np.ones_like(id_scores), np.zeros_like(ood_scores)])
    y_score = np.concatenate([id_scores, ood_scores])
    return float(roc_auc_score(y_true, y_score))

def fpr95_id_vs_ood(id_scores, ood_scores):
    threshold = np.percentile(id_scores, 5)
    fpr = (ood_scores >= threshold).mean()
    return float(fpr)

def compute_metrics(id_scores, ood_scores):
    return {
        'auroc': auroc_id_vs_ood(id_scores, ood_scores),
        'fpr95': fpr95_id_vs_ood(id_scores, ood_scores)
    }

def msp_confidence(logits):
    probs = torch.softmax(logits, dim=1)
    return probs.max(dim=1)[0].detach().cpu().numpy()

def temperature_scaling_confidence(logits, temperature=1.5):
    probs = torch.softmax(logits / temperature, dim=1)
    return probs.max(dim=1)[0].detach().cpu().numpy()

# =========================================================
# 1) ResNet-18 Model
# =========================================================
class BasicBlock(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride, bias=False),
                nn.BatchNorm2d(planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))

class ResNet18(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, 2, 1)
        self.layer2 = self._make_layer(128, 2, 2)
        self.layer3 = self._make_layer(256, 2, 2)
        self.layer4 = self._make_layer(512, 2, 2)
        self.linear = nn.Linear(512, num_classes)

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x, return_feature=True):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        feat = F.avg_pool2d(out, 4).view(out.size(0), -1)
        logits = self.linear(feat)
        if return_feature:
            return feat, logits
        return logits

# =========================================================
# 2) Numerically Stable Matrix Operations
# =========================================================
def safe_inverse(A, jitter=1e-6):
    A = 0.5 * (A + A.T)
    try:
        L = torch.linalg.cholesky(A + jitter * torch.eye(A.shape[0], device=A.device))
        return torch.cholesky_inverse(L)
    except:
        U, S, Vh = torch.linalg.svd(A)
        S_inv = torch.where(S > 1e-6, 1.0 / S, torch.zeros_like(S))
        return (Vh.T * S_inv) @ U.T

def safe_eigh(A):
    A = 0.5 * (A + A.T)
    return torch.linalg.eigh(A)

# =========================================================
# 3) Feature Extraction
# =========================================================
@torch.no_grad()
def extract_features(model, loader, device):
    model.eval()
    feats, logits_list, labels_list = [], [], []
    for x, y in tqdm(loader, desc="Extracting", leave=False):
        x, y = x.to(device), y.to(device)
        feat, logits = model(x)
        feats.append(feat)
        logits_list.append(logits)
        labels_list.append(y)
    return torch.cat(feats), torch.cat(logits_list), torch.cat(labels_list)

# =========================================================
# 4) Fitter Class (with detailed output)
# =========================================================
class UnifiedFitter:
    def __init__(self, num_classes=10, tau=1.0, jitter=1e-6):
        self.num_classes = num_classes
        self.tau = tau
        self.alpha = 1.0 / tau
        self.jitter = jitter
        
        self.H = None
        self.posterior_cov = None
        self.H_eigenvalues = None
        self.H_eigenvectors = None
        self.class_means = None
        self.global_mean = None
        self.shared_cov = None
        self.shared_cov_inv = None
        self.global_cov = None
        self.global_cov_inv = None
        self.llla_stats = None
        self.rmd_stats = None
    
    def fit(self, features, logits, labels):
        device = features.device
        N, d = features.shape
        
        print(f"[Fitter] N={N}, d={d}")
        print(f"[Fitter] τ = {self.tau}, α = 1/τ = {self.alpha}")
        
        probs = torch.softmax(logits, dim=1)
        r = 1.0 - (probs ** 2).sum(dim=1)
        Phi_w = features * torch.sqrt(r.clamp(min=1e-8)).unsqueeze(1)
        self.H = Phi_w.T @ Phi_w
        
        precision = self.H + self.tau * torch.eye(d, device=device)
        self.posterior_cov = safe_inverse(precision)
        self.H_eigenvalues, self.H_eigenvectors = safe_eigh(self.H)
        
        llla_var = (features @ self.posterior_cov * features).sum(dim=1)
        self.llla_stats = (llla_var.mean().item(), llla_var.std().item())
        
        self.class_means = torch.zeros(self.num_classes, d, device=device)
        for c in range(self.num_classes):
            mask = (labels == c)
            if mask.sum() > 0:
                self.class_means[c] = features[mask].mean(dim=0)
        
        mu_per_sample = self.class_means[labels]
        X_centered = features - mu_per_sample
        self.shared_cov = (X_centered.T @ X_centered) / max(N - 1, 1)
        self.shared_cov = self.shared_cov + self.jitter * torch.eye(d, device=device)
        self.shared_cov_inv = safe_inverse(self.shared_cov)
        
        self.global_mean = features.mean(dim=0)
        X_global = features - self.global_mean
        self.global_cov = (X_global.T @ X_global) / max(N - 1, 1)
        self.global_cov = self.global_cov + self.jitter * torch.eye(d, device=device)
        self.global_cov_inv = safe_inverse(self.global_cov)
        
        rmd = self._compute_rmd_raw(features)
        self.rmd_stats = (rmd.mean().item(), rmd.std().item())
        
        print(f"[Fitter] H eigenvalues: min={self.H_eigenvalues.min():.4f}, max={self.H_eigenvalues.max():.4f}")
        
        # ==================== New: Detailed eigenvalue output ====================
        self._print_eigenvalue_details()
    
    def _print_eigenvalue_details(self):
        """Print detailed eigenvalue information"""
        eigenvalues = self.H_eigenvalues.cpu().numpy()
        d = len(eigenvalues)
        
        print("\n" + "="*70)
        print("EIGENVALUE DETAILS")
        print("="*70)
        
        print(f"\nTotal dimensions: d = {d}")
        print(f"Eigenvalue range: [{eigenvalues.min():.6f}, {eigenvalues.max():.6f}]")
        print(f"Eigenvalue mean: {eigenvalues.mean():.6f}")
        print(f"Eigenvalue std: {eigenvalues.std():.6f}")
        
        # Percentiles
        percentiles = [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]
        print(f"\nEigenvalue percentiles:")
        for p in percentiles:
            val = np.percentile(eigenvalues, p)
            print(f"  {p:3d}%: {val:.6f}")
        
        # Check how many eigenvalues are close to 0
        thresholds = [1e-6, 1e-4, 1e-2, 0.1, 1.0]
        print(f"\nNumber of eigenvalues below thresholds:")
        for t in thresholds:
            count = (eigenvalues < t).sum()
            print(f"  < {t}: {count} ({100*count/d:.1f}%)")
        
        # Top-k and Bottom-k eigenvalues
        k = 5
        print(f"\nBottom-{k} eigenvalues (smallest): {eigenvalues[:k]}")
        print(f"Top-{k} eigenvalues (largest): {eigenvalues[-k:]}")
        
        print("="*70)
    
    def _compute_rmd_raw(self, features):
        all_d = []
        for c in range(self.num_classes):
            diff = features - self.class_means[c]
            d_c = (diff @ self.shared_cov_inv * diff).sum(dim=1)
            all_d.append(d_c)
        min_d = torch.stack(all_d, dim=1).min(dim=1)[0]
        diff_g = features - self.global_mean
        d_g = (diff_g @ self.global_cov_inv * diff_g).sum(dim=1)
        return min_d - d_g
    
    def inspect_V_vectors(self, k=5):
        """
        Detailed inspection of V_top and V_bottom vectors
        Confirm they are not zero vectors
        """
        print("\n" + "="*70)
        print(f"INSPECTING V VECTORS (k={k})")
        print("="*70)
        
        d = self.H_eigenvectors.shape[0]
        
        V_bottom = self.H_eigenvectors[:, :k]  # First k columns (smallest eigenvalues)
        V_top = self.H_eigenvectors[:, -k:]    # Last k columns (largest eigenvalues)
        
        print(f"\nV shape: ({d}, {k})")
        print(f"  - V_bottom: eigenvectors for smallest {k} eigenvalues")
        print(f"  - V_top: eigenvectors for largest {k} eigenvalues")
        
        # V_bottom check
        print(f"\n--- V_bottom (smallest {k} eigenvalues) ---")
        print(f"Corresponding eigenvalues: {self.H_eigenvalues[:k].cpu().numpy()}")
        
        for i in range(k):
            v = V_bottom[:, i]
            norm = torch.norm(v).item()
            max_val = v.abs().max().item()
            min_val = v.abs().min().item()
            mean_val = v.abs().mean().item()
            print(f"  v_{i}: norm={norm:.6f}, |max|={max_val:.6f}, |min|={min_val:.6f}, |mean|={mean_val:.6f}")
        
        # V_top check
        print(f"\n--- V_top (largest {k} eigenvalues) ---")
        print(f"Corresponding eigenvalues: {self.H_eigenvalues[-k:].cpu().numpy()}")
        
        for i in range(k):
            v = V_top[:, i]
            norm = torch.norm(v).item()
            max_val = v.abs().max().item()
            min_val = v.abs().min().item()
            mean_val = v.abs().mean().item()
            print(f"  v_{i}: norm={norm:.6f}, |max|={max_val:.6f}, |min|={min_val:.6f}, |mean|={mean_val:.6f}")
        
        # Orthogonality check
        print(f"\n--- Orthogonality check ---")
        VtV_bottom = (V_bottom.T @ V_bottom).cpu().numpy()
        VtV_top = (V_top.T @ V_top).cpu().numpy()
        
        print(f"V_bottom^T @ V_bottom (should be identity):")
        print(f"  Diagonal: {np.diag(VtV_bottom)}")
        print(f"  Off-diagonal max: {np.abs(VtV_bottom - np.eye(k)).max():.6f}")
        
        print(f"V_top^T @ V_top (should be identity):")
        print(f"  Diagonal: {np.diag(VtV_top)}")
        print(f"  Off-diagonal max: {np.abs(VtV_top - np.eye(k)).max():.6f}")
        
        # Orthogonality between V_top and V_bottom
        VtopT_Vbottom = (V_top.T @ V_bottom).cpu().numpy()
        print(f"\nV_top^T @ V_bottom (should be ~0 since orthogonal):")
        print(f"  Max absolute value: {np.abs(VtopT_Vbottom).max():.6f}")
        
        print("="*70)
        
        return V_bottom, V_top


# =========================================================
# 5) Static and Dynamic Methods (with variance output)
# =========================================================
class StaticLLLA:
    def __init__(self, fitter):
        self.fitter = fitter
    
    def compute_variance(self, features):
        device = features.device
        posterior_cov = self.fitter.posterior_cov.to(device)
        return (features @ posterior_cov * features).sum(dim=1)
    
    def compute_confidence(self, features, logits, verbose=False):
        sigma2 = self.compute_variance(features).clamp(min=1e-6)
        
        if verbose:
            print(f"\n[StaticLLLA] Variance stats:")
            print(f"  σ² mean: {sigma2.mean().item():.6f}")
            print(f"  σ² std:  {sigma2.std().item():.6f}")
            print(f"  σ² min:  {sigma2.min().item():.6f}")
            print(f"  σ² max:  {sigma2.max().item():.6f}")
        
        kappa = 1.0 / torch.sqrt(1.0 + (np.pi / 8.0) * sigma2)
        probs = torch.softmax(logits * kappa.unsqueeze(1), dim=1)
        return probs.max(dim=1)[0].detach().cpu().numpy()


class DynamicLLLA:
    def __init__(self, fitter, residual_dim=10, direction='top', verbose=True):
        self.fitter = fitter
        self.k = min(residual_dim, fitter.H_eigenvectors.shape[0])
        self.direction = direction
        d = fitter.H_eigenvectors.shape[0]
        
        if direction == 'top':
            self.V_blind = fitter.H_eigenvectors[:, -self.k:].clone()
        elif direction == 'bottom':
            self.V_blind = fitter.H_eigenvectors[:, :self.k].clone()
        elif direction == 'random':
            random_matrix = torch.randn(d, self.k, device=fitter.H_eigenvectors.device)
            self.V_blind, _ = torch.linalg.qr(random_matrix)
        
        if verbose:
            print(f"[DynamicLLLA] k={self.k}, α=1/τ={fitter.alpha:.6f}, direction={direction}")
    
    def compute_variance(self, features):
        device = features.device
        Sigma_W = self.fitter.posterior_cov.to(device)
        V_blind = self.V_blind.to(device)
        alpha = self.fitter.alpha
        
        if features.dim() == 1:
            features = features.unsqueeze(0)
        
        sigma2_base = (features @ Sigma_W * features).sum(dim=1)
        proj_coords = features @ V_blind
        proj_norm_sq = (proj_coords ** 2).sum(dim=1)
        return sigma2_base + alpha * proj_norm_sq, sigma2_base, proj_norm_sq
    
    def compute_confidence(self, features, logits, verbose=False):
        sigma2_total, sigma2_base, proj_norm_sq = self.compute_variance(features)
        sigma2 = sigma2_total.clamp(min=1e-6)
        
        if verbose:
            alpha = self.fitter.alpha
            print(f"\n[DynamicLLLA-{self.direction}] Variance breakdown:")
            print(f"  σ²_base (LLLA part) mean: {sigma2_base.mean().item():.6f}")
            print(f"  ||V^T φ||² mean: {proj_norm_sq.mean().item():.6f}")
            print(f"  α * ||V^T φ||² mean: {(alpha * proj_norm_sq).mean().item():.6f}")
            print(f"  σ²_total mean: {sigma2.mean().item():.6f}")
            print(f"  RC contribution: {((alpha * proj_norm_sq) / sigma2 * 100).mean().item():.1f}%")
        
        kappa = 1.0 / torch.sqrt(1.0 + (np.pi / 8.0) * sigma2)
        probs = torch.softmax(logits * kappa.unsqueeze(1), dim=1)
        return probs.max(dim=1)[0].detach().cpu().numpy()


# =========================================================
# 6) Adversarial Attacks
# =========================================================
def fgsm_attack(model, x, y, eps=8/255):
    model.eval()
    with torch.enable_grad():
        x_adv = x.clone().requires_grad_(True)
        _, logits = model(x_adv)
        loss = F.cross_entropy(logits, y)
        grad = torch.autograd.grad(loss, x_adv)[0]
    x_adv = x + eps * grad.sign()
    return x_adv.clamp(0, 1).detach()


def pgd_attack(model, x, y, eps=8/255, alpha=2/255, steps=10):
    model.eval()
    x_adv = x.clone()
    x_adv = x_adv + torch.empty_like(x_adv).uniform_(-eps, eps)
    x_adv = x_adv.clamp(0, 1)
    
    for _ in range(steps):
        with torch.enable_grad():
            x_adv = x_adv.clone().requires_grad_(True)
            _, logits = model(x_adv)
            loss = F.cross_entropy(logits, y)
            grad = torch.autograd.grad(loss, x_adv)[0]
        x_adv = x_adv.detach() + alpha * grad.sign()
        x_adv = torch.max(torch.min(x_adv, x + eps), x - eps)
        x_adv = x_adv.clamp(0, 1)
    return x_adv.detach()


def cw_attack(model, x, y, c=1.0, kappa=0, steps=50, lr=0.01):
    model.eval()
    device = x.device
    batch_size = x.shape[0]
    w = torch.zeros_like(x, requires_grad=True)
    optimizer = torch.optim.Adam([w], lr=lr)
    best_adv = x.clone()
    best_dist = torch.full((batch_size,), float('inf'), device=device)
    
    for step in range(steps):
        x_adv = 0.5 * (torch.tanh(w) + 1)
        dist = ((x_adv - x) ** 2).view(batch_size, -1).sum(dim=1)
        with torch.enable_grad():
            _, logits = model(x_adv)
        one_hot = F.one_hot(y, num_classes=logits.shape[1]).float()
        real = (one_hot * logits).sum(dim=1)
        other = ((1 - one_hot) * logits - one_hot * 1e4).max(dim=1)[0]
        f_loss = torch.clamp(real - other + kappa, min=0)
        loss = dist.sum() + c * f_loss.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        with torch.no_grad():
            x_adv_eval = 0.5 * (torch.tanh(w) + 1)
            _, logits_eval = model(x_adv_eval)
            pred = logits_eval.argmax(dim=1)
            success = (pred != y)
            dist_eval = ((x_adv_eval - x) ** 2).view(batch_size, -1).sum(dim=1)
            update_mask = success & (dist_eval < best_dist)
            best_adv[update_mask] = x_adv_eval[update_mask]
            best_dist[update_mask] = dist_eval[update_mask]
    
    return best_adv.detach()


def extract_adversarial_features_paired(model, loader, device, attack_fn, max_batches=40, **kwargs):
    """Extract paired clean and adversarial features"""
    model.eval()
    feats_clean, feats_adv = [], []
    logits_clean, logits_adv = [], []
    labels_list = []
    
    for i, (x, y) in enumerate(tqdm(loader, desc="Attacking (paired)", leave=False)):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        
        with torch.no_grad():
            feat_c, logits_c = model(x)
            feats_clean.append(feat_c)
            logits_clean.append(logits_c)
        
        x_adv = attack_fn(model, x, y, **kwargs)
        with torch.no_grad():
            feat_a, logits_a = model(x_adv)
            feats_adv.append(feat_a)
            logits_adv.append(logits_a)
        
        labels_list.append(y)
    
    return (torch.cat(feats_clean), torch.cat(feats_adv), 
            torch.cat(logits_clean), torch.cat(logits_adv),
            torch.cat(labels_list))


# =========================================================
# 7) Evaluation Functions (with variance output)
# =========================================================
def evaluate_all_methods_with_variance(fitter, feat_id, logits_id, feat_test, logits_test, 
                                       test_name="Test", residual_dims=[5, 10, 20]):
    """Evaluate all methods and output variance statistics"""
    
    print(f"\n{'='*70}")
    print(f"Evaluating: {test_name}")
    print(f"{'='*70}")
    
    results = {}
    
    # MSP
    msp_id = msp_confidence(logits_id)
    msp_test = msp_confidence(logits_test)
    results['MSP'] = compute_metrics(msp_id, msp_test)
    print(f"\n[MSP] No variance (deterministic)")
    
    # Static LLLA
    static_llla = StaticLLLA(fitter)
    print(f"\n--- Static LLLA on ID samples ---")
    conf_id = static_llla.compute_confidence(feat_id, logits_id, verbose=True)
    print(f"\n--- Static LLLA on {test_name} samples ---")
    conf_test = static_llla.compute_confidence(feat_test, logits_test, verbose=True)
    results['Static_LLLA'] = compute_metrics(conf_id, conf_test)
    
    # Dynamic LLLA - Top
    best_k = residual_dims[0]
    dyn_top = DynamicLLLA(fitter, residual_dim=best_k, direction='top', verbose=False)
    print(f"\n--- Dynamic LLLA (top-{best_k}) on ID samples ---")
    conf_id = dyn_top.compute_confidence(feat_id, logits_id, verbose=True)
    print(f"\n--- Dynamic LLLA (top-{best_k}) on {test_name} samples ---")
    conf_test = dyn_top.compute_confidence(feat_test, logits_test, verbose=True)
    results['Dynamic_LLLA_top'] = compute_metrics(conf_id, conf_test)
    
    # Dynamic LLLA - Bottom
    dyn_bottom = DynamicLLLA(fitter, residual_dim=best_k, direction='bottom', verbose=False)
    print(f"\n--- Dynamic LLLA (bottom-{best_k}) on ID samples ---")
    conf_id = dyn_bottom.compute_confidence(feat_id, logits_id, verbose=True)
    print(f"\n--- Dynamic LLLA (bottom-{best_k}) on {test_name} samples ---")
    conf_test = dyn_bottom.compute_confidence(feat_test, logits_test, verbose=True)
    results['Dynamic_LLLA_bottom'] = compute_metrics(conf_id, conf_test)
    
    # Dynamic LLLA - Random
    dyn_random = DynamicLLLA(fitter, residual_dim=best_k, direction='random', verbose=False)
    print(f"\n--- Dynamic LLLA (random-{best_k}) on ID samples ---")
    conf_id = dyn_random.compute_confidence(feat_id, logits_id, verbose=True)
    print(f"\n--- Dynamic LLLA (random-{best_k}) on {test_name} samples ---")
    conf_test = dyn_random.compute_confidence(feat_test, logits_test, verbose=True)
    results['Dynamic_LLLA_random'] = compute_metrics(conf_id, conf_test)
    
    # Print results summary
    print(f"\n{'='*50}")
    print(f"AUROC Summary for {test_name}")
    print(f"{'='*50}")
    for method, metrics in results.items():
        print(f"  {method:<25}: AUROC={metrics['auroc']:.4f}")
    
    return results


# =========================================================
# 8) Experiment F: ρ(u) and γ(u) Analysis (with complete baseline comparison)
# =========================================================
def experiment_F_rho_gamma_with_baselines(fitter, adv_paired_data, k=5, save_dir="figures"):
    """
    Experiment F: Correctly compute ρ(u) and γ(u) for adversarial samples
    """
    print(f"\n[Exp F] Computing ρ(u) and γ(u) with baselines (k={k})...")
    
    device = fitter.H_eigenvectors.device
    d = fitter.H_eigenvectors.shape[0]
    alpha = fitter.alpha
    
    # Three types of directions
    V_top = fitter.H_eigenvectors[:, -k:].to(device)
    V_bottom = fitter.H_eigenvectors[:, :k].to(device)
    
    set_seed(42)
    random_matrix = torch.randn(d, k, device=device)
    V_random, _ = torch.linalg.qr(random_matrix)
    
    Sigma_W = fitter.posterior_cov.to(device)
    random_baseline = k / d
    
    results = {}
    
    for attack_name, (feat_clean, feat_adv) in adv_paired_data.items():
        feat_clean = feat_clean.to(device)
        feat_adv = feat_adv.to(device)
        
        delta_phi = feat_adv - feat_clean
        delta_norm = torch.norm(delta_phi, dim=1, keepdim=True)
        
        valid_mask = (delta_norm.squeeze() > 1e-6)
        delta_phi_valid = delta_phi[valid_mask]
        delta_norm_valid = delta_norm[valid_mask]
        
        u = delta_phi_valid / delta_norm_valid
        
        rho_top = ((u @ V_top) ** 2).sum(dim=1)
        rho_bottom = ((u @ V_bottom) ** 2).sum(dim=1)
        rho_random = ((u @ V_random) ** 2).sum(dim=1)
        
        gamma = ((u @ Sigma_W) * u).sum(dim=1)
        
        results[attack_name] = {
            'rho_top': rho_top.cpu().numpy(),
            'rho_bottom': rho_bottom.cpu().numpy(),
            'rho_random': rho_random.cpu().numpy(),
            'gamma': gamma.cpu().numpy(),
            'delta': delta_norm_valid.squeeze().cpu().numpy(),
            'n_samples': len(rho_top)
        }
        
        print(f"  {attack_name}: {len(rho_top)} valid samples")
    
    # ==================== Print Statistics ====================
    print(f"\n[Exp F] Statistics (k={k}, d={d}, α={alpha:.4f}):")
    print("=" * 120)
    print(f"{'Attack':<10} | {'ρ_top':<12} | {'ρ_bottom':<12} | {'ρ_random':<12} | {'top/bottom':<12} | {'γ(u)':<12} | {'RC contrib':<10}")
    print("-" * 120)
    
    summary_data = {}
    
    for name, data in results.items():
        rho_top_mean = data['rho_top'].mean()
        rho_top_std = data['rho_top'].std()
        rho_bottom_mean = data['rho_bottom'].mean()
        rho_bottom_std = data['rho_bottom'].std()
        rho_random_mean = data['rho_random'].mean()
        rho_random_std = data['rho_random'].std()
        gamma_mean = data['gamma'].mean()
        
        ratio = rho_top_mean / rho_bottom_mean if rho_bottom_mean > 1e-8 else float('inf')
        rc_contrib = (alpha * rho_top_mean) / (gamma_mean + alpha * rho_top_mean) * 100
        
        summary_data[name] = {
            'rho_top': (rho_top_mean, rho_top_std),
            'rho_bottom': (rho_bottom_mean, rho_bottom_std),
            'rho_random': (rho_random_mean, rho_random_std),
        }
        
        print(f"{name:<10} | {rho_top_mean:.4f}±{rho_top_std:.4f} | {rho_bottom_mean:.4f}±{rho_bottom_std:.4f} | {rho_random_mean:.4f}±{rho_random_std:.4f} | {ratio:<12.1f}x | {gamma_mean:<12.6f} | {rc_contrib:<10.1f}%")
    
    print("-" * 120)
    print(f"Theoretical random baseline: k/d = {k}/{d} = {random_baseline:.4f}")
    print("=" * 120)
    
    return results, summary_data


# =========================================================
# 9) Training Function
# =========================================================
def train_model(model, train_loader, device, epochs=50, weight_decay=5e-4):
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    for epoch in range(epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            _, logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        scheduler.step()
    
    return model


# =========================================================
# 10) Main Function
# =========================================================
def main():
    set_seed(42)
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {DEVICE}")
    
    BATCH_SIZE = 128
    WEIGHT_PATH = "resnet18_cifar10_weights.pth"
    SAVE_DIR = "figures"
    TAU = 1
    K = 5  # k value for analysis
    
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    # Data preparation
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    print("Loading datasets...")
    ds_train = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_train)
    ds_test = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_test)
    
    transform_fit = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    ds_fit = datasets.CIFAR10(root="./data", train=True, download=False, transform=transform_fit)
    
    train_loader = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    fit_loader = DataLoader(ds_fit, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(ds_test, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    # Model
    model = ResNet18(num_classes=10).to(DEVICE)
    
    if os.path.exists(WEIGHT_PATH):
        print(f"Loading weights from {WEIGHT_PATH}")
        model.load_state_dict(torch.load(WEIGHT_PATH, map_location=DEVICE, weights_only=True))
    else:
        print("Training model...")
        model = train_model(model, train_loader, DEVICE, epochs=50)
        torch.save(model.state_dict(), WEIGHT_PATH)
    
    model.eval()
    
    # Verify accuracy
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            _, logits = model(x)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    print(f"Test Accuracy: {100*correct/total:.2f}%")
    
    # Extract features
    print("\n" + "="*70)
    print("Extracting features...")
    print("="*70)
    
    feat_train, logits_train, labels_train = extract_features(model, fit_loader, DEVICE)
    feat_id, logits_id, _ = extract_features(model, test_loader, DEVICE)
    
    # Fitting
    print("\n" + "="*70)
    print(f"Fitting with τ = {TAU}")
    print("="*70)
    
    fitter = UnifiedFitter(num_classes=10, tau=TAU)
    fitter.fit(feat_train, logits_train, labels_train)
    
    # ==================== New: Inspect V vectors ====================
    print("\n" + "="*70)
    print(f"Inspecting V vectors (k={K})")
    print("="*70)
    V_bottom, V_top = fitter.inspect_V_vectors(k=K)
    
    # Generate adversarial samples
    print("\n" + "="*70)
    print("Generating adversarial samples (paired)...")
    print("="*70)
    
    print("Generating FGSM (paired)...")
    fgsm_clean, fgsm_adv, fgsm_logits_clean, fgsm_logits_adv, _ = extract_adversarial_features_paired(
        model, test_loader, DEVICE, fgsm_attack, max_batches=40, eps=8/255
    )
    
    print("Generating PGD-10 (paired)...")
    pgd_clean, pgd_adv, pgd_logits_clean, pgd_logits_adv, _ = extract_adversarial_features_paired(
        model, test_loader, DEVICE, pgd_attack, max_batches=40, 
        eps=8/255, alpha=2/255, steps=10
    )
    
    print("Generating C&W (paired)...")
    cw_clean, cw_adv, cw_logits_clean, cw_logits_adv, _ = extract_adversarial_features_paired(
        model, test_loader, DEVICE, cw_attack, max_batches=40,
        c=1.0, kappa=0, steps=50, lr=0.01
    )
    
    adv_paired_data = {
        'FGSM': (fgsm_clean, fgsm_adv),
        'PGD-10': (pgd_clean, pgd_adv),
        'C&W': (cw_clean, cw_adv),
    }
    
    # ==================== Evaluate each method and output variance ====================
    print("\n" + "="*70)
    print("Evaluating methods with variance output")
    print("="*70)
    
    # Evaluate on FGSM attack
    evaluate_all_methods_with_variance(
        fitter, feat_id, logits_id, fgsm_adv, fgsm_logits_adv,
        test_name="FGSM", residual_dims=[K]
    )
    
    # Evaluate on PGD attack
    evaluate_all_methods_with_variance(
        fitter, feat_id, logits_id, pgd_adv, pgd_logits_adv,
        test_name="PGD-10", residual_dims=[K]
    )
    
    # ==================== Experiment F: ρ(u) and γ(u) Analysis ====================
    print("\n" + "="*70)
    print("Experiment F: ρ(u) and γ(u) Analysis with Baselines")
    print("="*70)
    
    rho_gamma_results, summary_data = experiment_F_rho_gamma_with_baselines(
        fitter, adv_paired_data, k=K, save_dir=SAVE_DIR
    )
    
    # ==================== Final Summary ====================
    print("\n" + "="*70)
    print("FINAL SUMMARY: Why ρ_bottom ≈ 0?")
    print("="*70)
    print(f"""
1. V_bottom vectors are the bottom-{K} eigenvectors of H, they are normal unit vectors (norm=1)
   NOT zero vectors!

2. ρ_bottom ≈ 0 indicates that adversarial perturbation direction u is almost orthogonal to V_bottom
   i.e.: u ⊥ span(V_bottom)

3. This is because:
   - Adversarial attacks follow the gradient direction
   - Gradients naturally align with high curvature directions (top eigenvalue directions of H)
   - Therefore u ∈ span(V_top), u ⊥ span(V_bottom)

4. Statistical significance:
   - ρ_top >> k/d: Adversarial perturbations particularly align with top-k directions
   - ρ_bottom ≈ 0 < k/d: Adversarial perturbations actively avoid bottom-k directions
   - ρ_random ≈ k/d: Random directions serve as a reasonable baseline
""")
    
    # Print data for plotting
    print("\n" + "="*70)
    print("DATA FOR PLOTTING (copy this to your plotting code)")
    print("="*70)
    print(f"""
data = {{
    'FGSM': {{
        'rho_top': ({summary_data['FGSM']['rho_top'][0]:.4f}, {summary_data['FGSM']['rho_top'][1]:.4f}),
        'rho_bottom': ({summary_data['FGSM']['rho_bottom'][0]:.6f}, {summary_data['FGSM']['rho_bottom'][1]:.6f}),
        'rho_random': ({summary_data['FGSM']['rho_random'][0]:.4f}, {summary_data['FGSM']['rho_random'][1]:.4f}),
    }},
    'PGD-10': {{
        'rho_top': ({summary_data['PGD-10']['rho_top'][0]:.4f}, {summary_data['PGD-10']['rho_top'][1]:.4f}),
        'rho_bottom': ({summary_data['PGD-10']['rho_bottom'][0]:.6f}, {summary_data['PGD-10']['rho_bottom'][1]:.6f}),
        'rho_random': ({summary_data['PGD-10']['rho_random'][0]:.4f}, {summary_data['PGD-10']['rho_random'][1]:.4f}),
    }},
    'C&W': {{
        'rho_top': ({summary_data['C&W']['rho_top'][0]:.4f}, {summary_data['C&W']['rho_top'][1]:.4f}),
        'rho_bottom': ({summary_data['C&W']['rho_bottom'][0]:.6f}, {summary_data['C&W']['rho_bottom'][1]:.6f}),
        'rho_random': ({summary_data['C&W']['rho_random'][0]:.4f}, {summary_data['C&W']['rho_random'][1]:.4f}),
    }},
}}
""")


if __name__ == "__main__":
    main()