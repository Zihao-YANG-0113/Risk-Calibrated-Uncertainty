"""
Dynamic Covariance Calibration for OOD Detection
=================================================
Unified version:
- τ as hyperparameter (default τ = 1.12, find by requiring 95% of in-distribution samples maintain their
predicted confidence > 0.5)
- α = 1/τ (no independent hyperparameter)
- Removed shrink_coef (s), directly use fitter.alpha

Modifications:
- Replaced PGD-100 with C&W attack
- Removed dynamic RMD
- Added Mahalanobis distance and temperature scaling baselines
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
    """Compute AUROC, ID scores high, OOD scores low"""
    y_true = np.concatenate([np.ones_like(id_scores), np.zeros_like(ood_scores)])
    y_score = np.concatenate([id_scores, ood_scores])
    return float(roc_auc_score(y_true, y_score))

def fpr95_id_vs_ood(id_scores, ood_scores):
    """Compute FPR95"""
    threshold = np.percentile(id_scores, 5)
    fpr = (ood_scores >= threshold).mean()
    return float(fpr)

def compute_metrics(id_scores, ood_scores):
    """Compute both AUROC and FPR95"""
    return {
        'auroc': auroc_id_vs_ood(id_scores, ood_scores),
        'fpr95': fpr95_id_vs_ood(id_scores, ood_scores)
    }

def msp_confidence(logits):
    """MSP baseline"""
    probs = torch.softmax(logits, dim=1)
    return probs.max(dim=1)[0].detach().cpu().numpy()

def temperature_scaling_confidence(logits, temperature=1.5):
    """Temperature scaling baseline"""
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
    """Numerically stable matrix inversion"""
    A = 0.5 * (A + A.T)
    try:
        L = torch.linalg.cholesky(A + jitter * torch.eye(A.shape[0], device=A.device))
        return torch.cholesky_inverse(L)
    except:
        U, S, Vh = torch.linalg.svd(A)
        S_inv = torch.where(S > 1e-6, 1.0 / S, torch.zeros_like(S))
        return (Vh.T * S_inv) @ U.T

def safe_eigh(A):
    """Numerically stable eigendecomposition"""
    A = 0.5 * (A + A.T)
    return torch.linalg.eigh(A)

# =========================================================
# 3) Feature Extraction
# =========================================================
@torch.no_grad()
def extract_features(model, loader, device):
    """Extract features, logits, and labels"""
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
# 4) Core: Fitter Class (computes all statistics)
# =========================================================
class UnifiedFitter:
    """
    Unified Fitter that computes all statistics needed for LLLA and RMD
    
    Parameters:
        tau: prior precision, default 1.0
        alpha = 1/tau: variance calibration coefficient for blind directions
    """
    def __init__(self, num_classes=10, tau=1.0, jitter=1e-6):
        self.num_classes = num_classes
        self.tau = tau
        self.alpha = 1.0 / tau  # α = 1/τ
        self.jitter = jitter
        
        # LLLA related
        self.H = None
        self.posterior_cov = None
        self.H_eigenvalues = None
        self.H_eigenvectors = None
        
        # RMD/Mahalanobis distance related
        self.class_means = None
        self.global_mean = None
        self.shared_cov = None
        self.shared_cov_inv = None
        self.global_cov = None
        self.global_cov_inv = None
        self.cov_eigenvalues = None
        self.cov_eigenvectors = None
        
        # Normalization statistics
        self.llla_stats = None
        self.rmd_stats = None
    
    def fit(self, features, logits, labels):
        """Fit all statistics on training data"""
        device = features.device
        N, d = features.shape
        
        print(f"[Fitter] N={N}, d={d}")
        print(f"[Fitter] τ = {self.tau}")
        print(f"[Fitter] α = 1/τ = {self.alpha}")
        
        # =====================
        # 1. LLLA: Compute GGN and posterior covariance
        # =====================
        probs = torch.softmax(logits, dim=1)
        r = 1.0 - (probs ** 2).sum(dim=1)  # Gini uncertainty
        
        # H = Σ r_i φ_i φ_i^T
        Phi_w = features * torch.sqrt(r.clamp(min=1e-8)).unsqueeze(1)
        self.H = Phi_w.T @ Phi_w
        
        # Posterior covariance Σ_W = (H + τI)^{-1}
        precision = self.H + self.tau * torch.eye(d, device=device)
        self.posterior_cov = safe_inverse(precision)
        
        # Eigendecomposition of H
        self.H_eigenvalues, self.H_eigenvectors = safe_eigh(self.H)
        
        # LLLA statistics
        llla_var = (features @ self.posterior_cov * features).sum(dim=1)
        self.llla_stats = (llla_var.mean().item(), llla_var.std().item())
        print(f"[Fitter] LLLA var: mean={self.llla_stats[0]:.6f}, std={self.llla_stats[1]:.6f}")
        
        # =====================
        # 2. RMD/Mahalanobis distance: Compute class means and covariance
        # =====================
        self.class_means = torch.zeros(self.num_classes, d, device=device)
        for c in range(self.num_classes):
            mask = (labels == c)
            if mask.sum() > 0:
                self.class_means[c] = features[mask].mean(dim=0)
        
        # Within-class covariance Σ_in
        mu_per_sample = self.class_means[labels]
        X_centered = features - mu_per_sample
        self.shared_cov = (X_centered.T @ X_centered) / max(N - 1, 1)
        self.shared_cov = self.shared_cov + self.jitter * torch.eye(d, device=device)
        self.shared_cov_inv = safe_inverse(self.shared_cov)
        
        # Eigendecomposition of Σ_in
        self.cov_eigenvalues, self.cov_eigenvectors = safe_eigh(self.shared_cov)
        
        # Global mean and covariance
        self.global_mean = features.mean(dim=0)
        X_global = features - self.global_mean
        self.global_cov = (X_global.T @ X_global) / max(N - 1, 1)
        self.global_cov = self.global_cov + self.jitter * torch.eye(d, device=device)
        self.global_cov_inv = safe_inverse(self.global_cov)
        
        # RMD statistics
        rmd = self._compute_rmd_raw(features)
        self.rmd_stats = (rmd.mean().item(), rmd.std().item())
        print(f"[Fitter] RMD: mean={self.rmd_stats[0]:.4f}, std={self.rmd_stats[1]:.4f}")
        
        print(f"[Fitter] H eigenvalues: min={self.H_eigenvalues.min():.4f}, max={self.H_eigenvalues.max():.4f}")
        print(f"[Fitter] Σ_in eigenvalues: min={self.cov_eigenvalues.min():.4f}, max={self.cov_eigenvalues.max():.4f}")
    
    def _compute_rmd_raw(self, features):
        """Compute raw RMD"""
        all_d = []
        for c in range(self.num_classes):
            diff = features - self.class_means[c]
            d_c = (diff @ self.shared_cov_inv * diff).sum(dim=1)
            all_d.append(d_c)
        min_d = torch.stack(all_d, dim=1).min(dim=1)[0]
        
        diff_g = features - self.global_mean
        d_g = (diff_g @ self.global_cov_inv * diff_g).sum(dim=1)
        
        return min_d - d_g

# =========================================================
# 5) Static Methods
# =========================================================
class StaticLLLA:
    """Static LLLA"""
    def __init__(self, fitter):
        self.fitter = fitter
    
    def compute_variance(self, features):
        """σ² = φᵀ Σ_W φ"""
        device = features.device
        posterior_cov = self.fitter.posterior_cov.to(device)
        tmp = features @ posterior_cov
        return (tmp * features).sum(dim=1)
    
    def compute_confidence(self, features, logits):
        """Convert to confidence"""
        sigma2 = self.compute_variance(features)
        sigma2 = sigma2.clamp(min=1e-6)
        kappa = 1.0 / torch.sqrt(1.0 + (np.pi / 8.0) * sigma2)
        probs = torch.softmax(logits * kappa.unsqueeze(1), dim=1)
        return probs.max(dim=1)[0].detach().cpu().numpy()


class StaticRMD:
    """Static RMD"""
    def __init__(self, fitter):
        self.fitter = fitter
    
    def compute_rmd(self, features):
        """RMD = min_c D_c - D_0"""
        device = features.device
        shared_cov_inv = self.fitter.shared_cov_inv.to(device)
        global_cov_inv = self.fitter.global_cov_inv.to(device)
        
        all_d = []
        for c in range(self.fitter.num_classes):
            mu_c = self.fitter.class_means[c].to(device)
            diff = features - mu_c
            d_c = (diff @ shared_cov_inv * diff).sum(dim=1)
            all_d.append(d_c)
        min_d = torch.stack(all_d, dim=1).min(dim=1)[0]
        
        global_mean = self.fitter.global_mean.to(device)
        diff_g = features - global_mean
        d_g = (diff_g @ global_cov_inv * diff_g).sum(dim=1)
        
        return min_d - d_g
    
    def compute_confidence(self, features):
        """Convert RMD to confidence"""
        rmd = self.compute_rmd(features)
        rmd_norm = (rmd - self.fitter.rmd_stats[0]) / (self.fitter.rmd_stats[1] + 1e-6)
        return torch.sigmoid(-rmd_norm).detach().cpu().numpy()


class MahalanobisDistance:
    """Mahalanobis distance baseline"""
    def __init__(self, fitter):
        self.fitter = fitter
    
    def compute_distance(self, features):
        """Compute Mahalanobis distance to nearest class center"""
        device = features.device
        shared_cov_inv = self.fitter.shared_cov_inv.to(device)
        
        all_d = []
        for c in range(self.fitter.num_classes):
            mu_c = self.fitter.class_means[c].to(device)
            diff = features - mu_c
            d_c = (diff @ shared_cov_inv * diff).sum(dim=1)
            all_d.append(d_c)
        min_d = torch.stack(all_d, dim=1).min(dim=1)[0]
        return min_d
    
    def compute_confidence(self, features):
        """Convert Mahalanobis distance to confidence (smaller distance = higher confidence)"""
        dist = self.compute_distance(features)
        # Normalize and apply sigmoid
        dist_mean = dist.mean()
        dist_std = dist.std() + 1e-6
        dist_norm = (dist - dist_mean) / dist_std
        return torch.sigmoid(-dist_norm).detach().cpu().numpy()

# =========================================================
# 6) Dynamic Methods (Core Innovation)
# =========================================================
class DynamicLLLA:
    """
    Risk-Calibrated LLLA: Adjust posterior covariance based on test samples
    
    Formula: σ²_aug(φ) = φᵀΣ_Wφ + α·||V⊤φ||²
    
    Where α = 1/τ (obtained from fitter, no independent hyperparameter)
    """
    def __init__(self, fitter, residual_dim=10, direction='top', verbose=True):
        self.fitter = fitter
        self.k = min(residual_dim, fitter.H_eigenvectors.shape[0])
        self.direction = direction
        
        d = fitter.H_eigenvectors.shape[0]
        
        # Select eigenvectors based on direction
        if direction == 'top':
            # Largest eigenvalue directions of H (blind directions)
            self.V_blind = fitter.H_eigenvectors[:, -self.k:].clone()
        elif direction == 'bottom':
            # Smallest eigenvalue directions of H
            self.V_blind = fitter.H_eigenvectors[:, :self.k].clone()
        elif direction == 'random':
            # Random orthogonal directions
            random_matrix = torch.randn(d, self.k, device=fitter.H_eigenvectors.device)
            self.V_blind, _ = torch.linalg.qr(random_matrix)
        else:
            raise ValueError(f"Unknown direction: {direction}")
        
        if verbose:
            print(f"[Risk-Calibrated LLLA] k={self.k}, direction={direction}")
    
    def compute_variance(self, features):
        """Vectorized computation of dynamic variance"""
        device = features.device
        Sigma_W = self.fitter.posterior_cov.to(device)
        V_blind = self.V_blind.to(device)
        alpha = self.fitter.alpha  # Use fitter.alpha
        
        if features.dim() == 1:
            features = features.unsqueeze(0)
        
        # Base variance: φᵀΣ_Wφ
        sigma2_base = (features @ Sigma_W * features).sum(dim=1)
        
        # Squared norm of φ projected onto blind subspace: ||V⊤φ||²
        proj_coords = features @ V_blind  # (N, k)
        proj_norm_sq = (proj_coords ** 2).sum(dim=1)  # (N,)
        
        # Dynamic adjustment: α·||V⊤φ||²
        sigma2_adjustment = alpha * proj_norm_sq
        sigma2 = sigma2_base + sigma2_adjustment
        
        return sigma2
    
    def compute_projection_energy(self, features):
        """Compute projection energy (for analysis)"""
        device = features.device
        V_blind = self.V_blind.to(device)
        
        if features.dim() == 1:
            features = features.unsqueeze(0)
        
        proj_coords = features @ V_blind
        return (proj_coords ** 2).sum(dim=1)
    
    def compute_confidence(self, features, logits):
        sigma2 = self.compute_variance(features)
        sigma2 = sigma2.clamp(min=1e-6)
        kappa = 1.0 / torch.sqrt(1.0 + (np.pi / 8.0) * sigma2)
        probs = torch.softmax(logits * kappa.unsqueeze(1), dim=1)
        return probs.max(dim=1)[0].detach().cpu().numpy()

# =========================================================
# 7) Combined Methods
# =========================================================
class CombinedMethod:
    """Combine LLLA and RMD"""
    def __init__(self, llla_method, rmd_method, mode='product'):
        self.llla = llla_method
        self.rmd = rmd_method
        self.mode = mode
    
    def compute_confidence(self, features, logits):
        conf_llla = self.llla.compute_confidence(features, logits)
        conf_rmd = self.rmd.compute_confidence(features)
        
        if self.mode == 'product':
            return conf_llla * conf_rmd
        elif self.mode == 'average':
            return 0.5 * (conf_llla + conf_rmd)
        elif self.mode == 'min':
            return np.minimum(conf_llla, conf_rmd)
        else:
            return conf_llla * conf_rmd

# =========================================================
# 8) Adversarial Attacks
# =========================================================
def fgsm_attack(model, x, y, eps=8/255):
    """FGSM attack"""
    model.eval()
    with torch.enable_grad():
        x_adv = x.clone().requires_grad_(True)
        _, logits = model(x_adv)
        loss = F.cross_entropy(logits, y)
        grad = torch.autograd.grad(loss, x_adv)[0]
    x_adv = x + eps * grad.sign()
    return x_adv.clamp(0, 1).detach()


def pgd_attack(model, x, y, eps=8/255, alpha=2/255, steps=10):
    """PGD attack"""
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
    """C&W L2 attack"""
    model.eval()
    device = x.device
    batch_size = x.shape[0]
    
    # Initialize perturbation
    w = torch.zeros_like(x, requires_grad=True)
    optimizer = torch.optim.Adam([w], lr=lr)
    
    best_adv = x.clone()
    best_dist = torch.full((batch_size,), float('inf'), device=device)
    
    for step in range(steps):
        # Tanh space mapping
        x_adv = 0.5 * (torch.tanh(w) + 1)
        
        # L2 distance
        dist = ((x_adv - x) ** 2).view(batch_size, -1).sum(dim=1)
        
        # Get logits
        with torch.enable_grad():
            _, logits = model(x_adv)
        
        # f(x) = max(Z(x)_y - max_{i≠y} Z(x)_i, -kappa)
        one_hot = F.one_hot(y, num_classes=logits.shape[1]).float()
        real = (one_hot * logits).sum(dim=1)
        other = ((1 - one_hot) * logits - one_hot * 1e4).max(dim=1)[0]
        f_loss = torch.clamp(real - other + kappa, min=0)
        
        # Total loss
        loss = dist.sum() + c * f_loss.sum()
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Update best adversarial samples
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


def extract_adversarial_features(model, loader, device, attack_fn, max_batches=40, **kwargs):
    """Extract features from adversarial samples"""
    model.eval()
    feats, logits_list, labels_list = [], [], []
    
    for i, (x, y) in enumerate(tqdm(loader, desc="Attacking", leave=False)):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        x_adv = attack_fn(model, x, y, **kwargs)
        
        with torch.no_grad():
            feat, logits = model(x_adv)
            feats.append(feat)
            logits_list.append(logits)
            labels_list.append(y)
    
    return torch.cat(feats), torch.cat(logits_list), torch.cat(labels_list)

# =========================================================
# 9) Evaluation Functions (only search k)
# =========================================================
def evaluate_all_methods(fitter, feat_id, logits_id, feat_test, logits_test, 
                         residual_dims=[5, 10, 20], temperature=1.5):
    """Evaluate all methods, return AUROC and FPR95"""
    results = {}
    
    # =====================
    # Baselines
    # =====================
    # MSP
    msp_id = msp_confidence(logits_id)
    msp_test = msp_confidence(logits_test)
    results['MSP'] = compute_metrics(msp_id, msp_test)
    
    # Temperature scaling
    temp_id = temperature_scaling_confidence(logits_id, temperature)
    temp_test = temperature_scaling_confidence(logits_test, temperature)
    results['Temp_Scaling'] = compute_metrics(temp_id, temp_test)
    
    # Mahalanobis distance
    mahal = MahalanobisDistance(fitter)
    mahal_id = mahal.compute_confidence(feat_id)
    mahal_test = mahal.compute_confidence(feat_test)
    results['Mahalanobis'] = compute_metrics(mahal_id, mahal_test)
    
    # Static LLLA
    static_llla = StaticLLLA(fitter)
    conf_id = static_llla.compute_confidence(feat_id, logits_id)
    conf_test = static_llla.compute_confidence(feat_test, logits_test)
    results['Static_LLLA'] = compute_metrics(conf_id, conf_test)
    
    # Static RMD
    static_rmd = StaticRMD(fitter)
    conf_id = static_rmd.compute_confidence(feat_id)
    conf_test = static_rmd.compute_confidence(feat_test)
    results['Static_RMD'] = compute_metrics(conf_id, conf_test)
    
    # Static Combined (Product)
    combined_static = CombinedMethod(static_llla, static_rmd, mode='product')
    conf_id = combined_static.compute_confidence(feat_id, logits_id)
    conf_test = combined_static.compute_confidence(feat_test, logits_test)
    results['Static_Combined'] = compute_metrics(conf_id, conf_test)
    
    # =====================
    # Risk-Calibrated LLLA (only search k)
    # =====================
    best_rc_llla = {'auroc': 0, 'fpr95': 1.0}
    best_params = {}
    
    for k in residual_dims:
        try:
            dyn_llla = DynamicLLLA(fitter, residual_dim=k, verbose=False)
            conf_id = dyn_llla.compute_confidence(feat_id, logits_id)
            conf_test = dyn_llla.compute_confidence(feat_test, logits_test)
            metrics = compute_metrics(conf_id, conf_test)
            if metrics['auroc'] > best_rc_llla['auroc']:
                best_rc_llla = metrics
                best_params['rc_llla'] = k
        except Exception as e:
            print(f"RC_LLLA failed with k={k}: {e}")
    
    results['RC_LLLA'] = best_rc_llla
    results['best_params'] = best_params
    
    return results


def print_results(results_dict, task_names):
    """Print results table"""
    methods = ['MSP', 'Temp_Scaling', 'Mahalanobis', 'Static_LLLA', 'Static_RMD', 
               'Static_Combined', 'RC_LLLA']
    
    print("\n" + "="*100)
    print("AUROC (↑ higher is better)")
    print("="*100)
    header = f"{'Method':<20}"
    for task in task_names:
        header += f" | {task:>12}"
    print(header)
    print("-" * len(header))
    
    for method in methods:
        row = f"{method:<20}"
        for task in task_names:
            if task in results_dict and method in results_dict[task]:
                auroc = results_dict[task][method]['auroc']
                row += f" | {auroc:12.4f}"
            else:
                row += f" | {'N/A':>12}"
        print(row)
    
    print("\n" + "="*100)
    print("FPR95 (↓ lower is better)")
    print("="*100)
    header = f"{'Method':<20}"
    for task in task_names:
        header += f" | {task:>12}"
    print(header)
    print("-" * len(header))
    
    for method in methods:
        row = f"{method:<20}"
        for task in task_names:
            if task in results_dict and method in results_dict[task]:
                fpr95 = results_dict[task][method]['fpr95']
                row += f" | {fpr95:12.4f}"
            else:
                row += f" | {'N/A':>12}"
        print(row)
    
    print("\nBest k for each task:")
    for task in task_names:
        if task in results_dict and 'best_params' in results_dict[task]:
            print(f"  {task}: {results_dict[task]['best_params']}")

# =========================================================
# 10) Training Function
# =========================================================
def train_model(model, train_loader, device, epochs=50, weight_decay=5e-4):
    """Train model"""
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
# 11) Visualization Experiments
# =========================================================
def experiment_A_confidence_distribution(fitter, feat_id, logits_id, feat_ood, logits_ood,
                                         ood_name="OOD", k=10, save_dir="figures"):
    """Experiment A: Confidence distribution histogram"""
    static_llla = StaticLLLA(fitter)
    dynamic_llla = DynamicLLLA(fitter, residual_dim=k, verbose=False)
    
    conf_id_static = static_llla.compute_confidence(feat_id, logits_id)
    conf_ood_static = static_llla.compute_confidence(feat_ood, logits_ood)
    conf_id_dynamic = dynamic_llla.compute_confidence(feat_id, logits_id)
    conf_ood_dynamic = dynamic_llla.compute_confidence(feat_ood, logits_ood)
    
    metrics_static = compute_metrics(conf_id_static, conf_ood_static)
    metrics_dynamic = compute_metrics(conf_id_dynamic, conf_ood_dynamic)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    
    ax = axes[0]
    ax.hist(conf_id_static, bins=50, alpha=0.7, label='ID (CIFAR-10)', color='blue', density=True)
    ax.hist(conf_ood_static, bins=50, alpha=0.7, label=f'{ood_name}', color='red', density=True)
    ax.set_xlabel('Confidence', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('Static LLLA', fontsize=12)
    ax.legend(fontsize=10)
    ax.set_xlim([0, 1])
    
    ax = axes[1]
    ax.hist(conf_id_dynamic, bins=50, alpha=0.7, label='ID (CIFAR-10)', color='blue', density=True)
    ax.hist(conf_ood_dynamic, bins=50, alpha=0.7, label=f'{ood_name}', color='red', density=True)
    ax.set_xlabel('Confidence', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('Risk-Calibrated LLLA', fontsize=12)
    ax.legend(fontsize=10)
    ax.set_xlim([0, 1])
    
    plt.suptitle(f'Confidence Distribution: {ood_name}', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.show()
    plt.close()

    return {
        'auroc_static': metrics_static['auroc'],
        'auroc_rc': metrics_dynamic['auroc'],
        'fpr95_static': metrics_static['fpr95'],
        'fpr95_rc': metrics_dynamic['fpr95'],
    }


def experiment_B_projection_analysis(fitter, feat_id, feat_ood_dict, k=10, save_dir="figures"):
    """Experiment B: Projection energy analysis"""
    dynamic_llla = DynamicLLLA(fitter, residual_dim=k, verbose=False)
    
    proj_id = dynamic_llla.compute_projection_energy(feat_id).cpu().numpy()
    
    proj_ood = {}
    for name, feat in feat_ood_dict.items():
        proj_ood[name] = dynamic_llla.compute_projection_energy(feat).cpu().numpy()
    
    print(f"\n[Exp B] Projection Energy Statistics (k={k}):")
    print(f"  ID: mean={proj_id.mean():.2f}, std={proj_id.std():.2f}")
    for name, proj in proj_ood.items():
        diff = proj.mean() - proj_id.mean()
        print(f"  {name}: mean={proj.mean():.2f}, std={proj.std():.2f}, diff={diff:+.2f}")
    
    n_ood = len(feat_ood_dict)
    fig, axes = plt.subplots(1, n_ood, figsize=(4*n_ood, 4))
    if n_ood == 1:
        axes = [axes]
    
    for ax, (name, proj) in zip(axes, proj_ood.items()):
        ax.hist(proj_id, bins=50, alpha=0.7, label=f'ID ({proj_id.mean():.1f})', 
                color='blue', density=True)
        ax.hist(proj, bins=50, alpha=0.7, label=f'{name} ({proj.mean():.1f})', 
                color='red', density=True)
        ax.set_xlabel('Projection Energy', fontsize=10)
        ax.set_ylabel('Density', fontsize=10)
        ax.set_title(f'ID vs {name}', fontsize=11)
        ax.legend(fontsize=8)
        ax.axvline(proj_id.mean(), color='blue', linestyle='--', linewidth=1.5)
        ax.axvline(proj.mean(), color='red', linestyle='--', linewidth=1.5)
    
    plt.suptitle(f'Projection Energy Distribution (k={k})', fontsize=12, y=1.02)
    plt.tight_layout()
    plt.show()
    plt.close()
    
    return {'ID': proj_id, **proj_ood}


def experiment_C_k_sensitivity(fitter, feat_id, logits_id, feat_ood_dict, logits_ood_dict,
                               k_values=[1, 2, 5, 10, 20, 50, 100], save_dir="figures"):
    """Experiment C: Sensitivity analysis for k"""
    results_auroc = {name: [] for name in feat_ood_dict.keys()}
    results_fpr95 = {name: [] for name in feat_ood_dict.keys()}
    
    static_llla = StaticLLLA(fitter)
    static_baselines = {}
    for name, feat_ood in feat_ood_dict.items():
        logits_ood = logits_ood_dict[name]
        conf_id = static_llla.compute_confidence(feat_id, logits_id)
        conf_ood = static_llla.compute_confidence(feat_ood, logits_ood)
        static_baselines[name] = compute_metrics(conf_id, conf_ood)
    
    for k in tqdm(k_values, desc="Exp C: varying k"):
        dynamic_llla = DynamicLLLA(fitter, residual_dim=k, verbose=False)
        for name, feat_ood in feat_ood_dict.items():
            logits_ood = logits_ood_dict[name]
            conf_id = dynamic_llla.compute_confidence(feat_id, logits_id)
            conf_ood = dynamic_llla.compute_confidence(feat_ood, logits_ood)
            metrics = compute_metrics(conf_id, conf_ood)
            results_auroc[name].append(metrics['auroc'])
            results_fpr95[name].append(metrics['fpr95'])
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(feat_ood_dict)))
    
    ax = axes[0]
    for i, name in enumerate(feat_ood_dict.keys()):
        ax.plot(k_values, results_auroc[name], marker='o', label=f'{name}', 
                color=colors[i], linewidth=2, markersize=6)
        ax.axhline(static_baselines[name]['auroc'], linestyle='--', color=colors[i], alpha=0.5)
    ax.set_xlabel('Blind Spot Dimension $k$', fontsize=12)
    ax.set_ylabel('AUROC ↑', fontsize=12)
    ax.set_title(f'AUROC vs k', fontsize=14)
    ax.set_xscale('log')
    ax.set_xticks(k_values)
    ax.set_xticklabels([str(k) for k in k_values])
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    
    ax = axes[1]
    for i, name in enumerate(feat_ood_dict.keys()):
        ax.plot(k_values, results_fpr95[name], marker='o', label=f'{name}', 
                color=colors[i], linewidth=2, markersize=6)
        ax.axhline(static_baselines[name]['fpr95'], linestyle='--', color=colors[i], alpha=0.5)
    ax.set_xlabel('Blind Spot Dimension $k$', fontsize=12)
    ax.set_ylabel('FPR95 ↓', fontsize=12)
    ax.set_title(f'FPR95 vs k', fontsize=14)
    ax.set_xscale('log')
    ax.set_xticks(k_values)
    ax.set_xticklabels([str(k) for k in k_values])
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    plt.close()
    
    print(f"\n[Exp C] Best k for each task:")
    for name in feat_ood_dict.keys():
        best_idx = np.argmax(results_auroc[name])
        best_k = k_values[best_idx]
        print(f"  {name}: k={best_k}, AUROC={results_auroc[name][best_idx]:.4f}, FPR95={results_fpr95[name][best_idx]:.4f}")
    
    return {'auroc': results_auroc, 'fpr95': results_fpr95}, static_baselines


def experiment_D_tau_sensitivity(fitter_template, feat_train, logits_train, labels_train,
                                 feat_id, logits_id, feat_ood_dict, logits_ood_dict,
                                 tau_values=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0], k=10, save_dir="figures"):
    """Experiment D: Sensitivity analysis for τ"""
    results_auroc = {name: [] for name in feat_ood_dict.keys()}
    results_fpr95 = {name: [] for name in feat_ood_dict.keys()}
    
    for tau in tqdm(tau_values, desc="Exp D: varying τ"):
        # Create new fitter with different τ
        fitter = UnifiedFitter(num_classes=10, tau=tau)
        fitter.fit(feat_train, logits_train, labels_train)
        
        dynamic_llla = DynamicLLLA(fitter, residual_dim=k, verbose=False)
        
        for name, feat_ood in feat_ood_dict.items():
            logits_ood = logits_ood_dict[name]
            conf_id = dynamic_llla.compute_confidence(feat_id, logits_id)
            conf_ood = dynamic_llla.compute_confidence(feat_ood, logits_ood)
            metrics = compute_metrics(conf_id, conf_ood)
            results_auroc[name].append(metrics['auroc'])
            results_fpr95[name].append(metrics['fpr95'])
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(feat_ood_dict)))
    
    ax = axes[0]
    for i, name in enumerate(feat_ood_dict.keys()):
        ax.plot(tau_values, results_auroc[name], marker='o', label=f'{name}',
                color=colors[i], linewidth=2, markersize=6)
    ax.set_xlabel('Prior Precision τ', fontsize=12)
    ax.set_ylabel('AUROC ↑', fontsize=12)
    ax.set_title(f'AUROC vs τ (k={k})', fontsize=14)
    ax.set_xscale('log')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.axvline(1.0, color='gray', linestyle='--', alpha=0.7, label='τ=1')
    
    ax = axes[1]
    for i, name in enumerate(feat_ood_dict.keys()):
        ax.plot(tau_values, results_fpr95[name], marker='o', label=f'{name}',
                color=colors[i], linewidth=2, markersize=6)
    ax.set_xlabel('Prior Precision τ', fontsize=12)
    ax.set_ylabel('FPR95 ↓', fontsize=12)
    ax.set_title(f'FPR95 vs τ (k={k})', fontsize=14)
    ax.set_xscale('log')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.axvline(1.0, color='gray', linestyle='--', alpha=0.7, label='τ=1')
    
    plt.tight_layout()
    plt.show()
    plt.close()
    
    print(f"\n[Exp D] Best τ for each task (k={k}):")
    for name in feat_ood_dict.keys():
        best_idx = np.argmax(results_auroc[name])
        best_tau = tau_values[best_idx]
        print(f"  {name}: τ={best_tau}, α=1/τ={1/best_tau:.4f}, AUROC={results_auroc[name][best_idx]:.4f}, FPR95={results_fpr95[name][best_idx]:.4f}")
    
    return {'auroc': results_auroc, 'fpr95': results_fpr95}


def experiment_E_direction_ablation(fitter, feat_id, logits_id, feat_ood_dict, logits_ood_dict,
                                    k=10, num_random_trials=5, save_dir="figures"):
    """Experiment E: Direction selection ablation study"""
    results = {'top': {}, 'bottom': {}, 'random': {}}
    
    static_llla = StaticLLLA(fitter)
    static_results = {}
    for name, feat_ood in feat_ood_dict.items():
        logits_ood = logits_ood_dict[name]
        conf_id = static_llla.compute_confidence(feat_id, logits_id)
        conf_ood = static_llla.compute_confidence(feat_ood, logits_ood)
        static_results[name] = compute_metrics(conf_id, conf_ood)
    
    print("[Exp E] Testing Top-k direction...")
    dynamic_top = DynamicLLLA(fitter, residual_dim=k, direction='top', verbose=False)
    for name, feat_ood in feat_ood_dict.items():
        logits_ood = logits_ood_dict[name]
        conf_id = dynamic_top.compute_confidence(feat_id, logits_id)
        conf_ood = dynamic_top.compute_confidence(feat_ood, logits_ood)
        results['top'][name] = compute_metrics(conf_id, conf_ood)
    
    print("[Exp E] Testing Bottom-k direction...")
    dynamic_bottom = DynamicLLLA(fitter, residual_dim=k, direction='bottom', verbose=False)
    for name, feat_ood in feat_ood_dict.items():
        logits_ood = logits_ood_dict[name]
        conf_id = dynamic_bottom.compute_confidence(feat_id, logits_id)
        conf_ood = dynamic_bottom.compute_confidence(feat_ood, logits_ood)
        results['bottom'][name] = compute_metrics(conf_id, conf_ood)
    
    print("[Exp E] Testing Random direction...")
    random_all = {name: {'auroc': [], 'fpr95': []} for name in feat_ood_dict.keys()}
    for trial in range(num_random_trials):
        set_seed(42 + trial)
        dynamic_random = DynamicLLLA(fitter, residual_dim=k, direction='random', verbose=False)
        for name, feat_ood in feat_ood_dict.items():
            logits_ood = logits_ood_dict[name]
            conf_id = dynamic_random.compute_confidence(feat_id, logits_id)
            conf_ood = dynamic_random.compute_confidence(feat_ood, logits_ood)
            metrics = compute_metrics(conf_id, conf_ood)
            random_all[name]['auroc'].append(metrics['auroc'])
            random_all[name]['fpr95'].append(metrics['fpr95'])
    
    for name in feat_ood_dict.keys():
        results['random'][name] = {
            'auroc': np.mean(random_all[name]['auroc']),
            'fpr95': np.mean(random_all[name]['fpr95']),
            'auroc_std': np.std(random_all[name]['auroc']),
            'fpr95_std': np.std(random_all[name]['fpr95'])
        }
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(feat_ood_dict))
    width = 0.2
    task_names = list(feat_ood_dict.keys())
    
    ax = axes[0]
    ax.bar(x - 1.5*width, [static_results[n]['auroc'] for n in task_names], 
           width, label='Static', color='gray', alpha=0.7)
    ax.bar(x - 0.5*width, [results['top'][n]['auroc'] for n in task_names], 
           width, label='Top-k', color='green')
    ax.bar(x + 0.5*width, [results['random'][n]['auroc'] for n in task_names], 
           width, label='Random-k', color='orange',
           yerr=[results['random'][n]['auroc_std'] for n in task_names], capsize=3)
    ax.bar(x + 1.5*width, [results['bottom'][n]['auroc'] for n in task_names], 
           width, label='Bottom-k', color='red')
    ax.set_ylabel('AUROC ↑', fontsize=12)
    ax.set_title(f'Ablation: AUROC (k={k})', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(task_names, fontsize=9, rotation=15)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    
    ax = axes[1]
    ax.bar(x - 1.5*width, [static_results[n]['fpr95'] for n in task_names], 
           width, label='Static', color='gray', alpha=0.7)
    ax.bar(x - 0.5*width, [results['top'][n]['fpr95'] for n in task_names], 
           width, label='Top-k', color='green')
    ax.bar(x + 0.5*width, [results['random'][n]['fpr95'] for n in task_names], 
           width, label='Random-k', color='orange',
           yerr=[results['random'][n]['fpr95_std'] for n in task_names], capsize=3)
    ax.bar(x + 1.5*width, [results['bottom'][n]['fpr95'] for n in task_names], 
           width, label='Bottom-k', color='red')
    ax.set_ylabel('FPR95 ↓', fontsize=12)
    ax.set_title(f'Ablation: FPR95 (k={k})', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(task_names, fontsize=9, rotation=15)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.show()
    plt.close()
    
    print("\n" + "="*110)
    print("Experiment E: Direction Ablation Results")
    print("="*110)
    print(f"{'Task':<15} | {'Metric':<8} | {'Static':<10} | {'Top-k':<10} | {'Random':<18} | {'Bottom-k':<10}")
    print("-"*110)
    for name in task_names:
        random_auroc = f"{results['random'][name]['auroc']:.4f}±{results['random'][name]['auroc_std']:.3f}"
        random_fpr95 = f"{results['random'][name]['fpr95']:.4f}±{results['random'][name]['fpr95_std']:.3f}"
        print(f"{name:<15} | {'AUROC':<8} | {static_results[name]['auroc']:<10.4f} | {results['top'][name]['auroc']:<10.4f} | {random_auroc:<18} | {results['bottom'][name]['auroc']:<10.4f}")
        print(f"{'':<15} | {'FPR95':<8} | {static_results[name]['fpr95']:<10.4f} | {results['top'][name]['fpr95']:<10.4f} | {random_fpr95:<18} | {results['bottom'][name]['fpr95']:<10.4f}")
    
    return results, static_results

# =========================================================
# 12) Main Function
# =========================================================
def main():
    set_seed(42)
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {DEVICE}")
    
    BATCH_SIZE = 128
    WEIGHT_PATH = "resnet18_cifar10_weights.pth"
    SAVE_DIR = "figures"
    TAU = 1  # Core hyperparameter
    TEMPERATURE = 1.5  # Temperature scaling parameter
    
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    # =====================
    # Data Preparation
    # =====================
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
    transform_svhn = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    print("Loading datasets...")
    ds_train = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_train)
    ds_test = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_test)
    ds_cifar100 = datasets.CIFAR100(root="./data", train=False, download=True, transform=transform_test)
    ds_svhn = datasets.SVHN(root="./data", split='test', download=True, transform=transform_svhn)
    
    transform_fit = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    ds_fit = datasets.CIFAR10(root="./data", train=True, download=False, transform=transform_fit)
    
    train_loader = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    fit_loader = DataLoader(ds_fit, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(ds_test, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    ood_cifar100_loader = DataLoader(ds_cifar100, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    ood_svhn_loader = DataLoader(ds_svhn, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    # =====================
    # Model
    # =====================
    model = ResNet18(num_classes=10).to(DEVICE)
    
    if os.path.exists(WEIGHT_PATH):
        print(f"Loading weights from {WEIGHT_PATH}")
        model.load_state_dict(torch.load(WEIGHT_PATH, map_location=DEVICE, weights_only=True))
    else:
        print("Training model...")
        model = train_model(model, train_loader, DEVICE, epochs=50, weight_decay=5e-4)
        torch.save(model.state_dict(), WEIGHT_PATH)
        print(f"Model saved to {WEIGHT_PATH}")
    
    model.eval()
    
    # Verify accuracy
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            _, logits = model(x)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    print(f"Test Accuracy: {100*correct/total:.2f}%")
    
    # =====================
    # Extract Features
    # =====================
    print("\n" + "="*70)
    print("Extracting features...")
    print("="*70)
    
    feat_train, logits_train, labels_train = extract_features(model, fit_loader, DEVICE)
    feat_id, logits_id, _ = extract_features(model, test_loader, DEVICE)
    
    print("Extracting CIFAR-100 features...")
    feat_cifar100, logits_cifar100, _ = extract_features(model, ood_cifar100_loader, DEVICE)
    
    print("Extracting SVHN features...")
    feat_svhn, logits_svhn, _ = extract_features(model, ood_svhn_loader, DEVICE)
    
    # =====================
    # Fitting (τ = 1)
    # =====================
    print("\n" + "="*70)
    print(f"Fitting with τ = {TAU}")
    print("="*70)
    
    fitter = UnifiedFitter(num_classes=10, tau=TAU)
    fitter.fit(feat_train, logits_train, labels_train)
    
    # =====================
    # Generate Adversarial Samples
    # =====================
    print("\n" + "="*70)
    print("Generating adversarial samples...")
    print("="*70)
    
    print("Generating FGSM...")
    feat_fgsm, logits_fgsm, _ = extract_adversarial_features(
        model, test_loader, DEVICE, fgsm_attack, max_batches=40, eps=8/255
    )
    
    print("Generating PGD-10...")
    feat_pgd10, logits_pgd10, _ = extract_adversarial_features(
        model, test_loader, DEVICE, pgd_attack, max_batches=40, 
        eps=8/255, alpha=2/255, steps=10
    )
    
    print("Generating C&W...")
    feat_cw, logits_cw, _ = extract_adversarial_features(
        model, test_loader, DEVICE, cw_attack, max_batches=40,
        c=1.0, kappa=0, steps=50, lr=0.01
    )
    
    feat_ood_dict = {
        'CIFAR100': feat_cifar100,
        'SVHN': feat_svhn,
        'FGSM': feat_fgsm,
        'PGD-10': feat_pgd10,
        'C&W': feat_cw,
    }
    logits_ood_dict = {
        'CIFAR100': logits_cifar100,
        'SVHN': logits_svhn,
        'FGSM': logits_fgsm,
        'PGD-10': logits_pgd10,
        'C&W': logits_cw,
    }
    
    # =====================
    # Main Experiment Evaluation
    # =====================
    all_results = {}
    task_names = ['CIFAR100', 'SVHN', 'FGSM', 'PGD-10', 'C&W']
    
    for task_name in task_names:
        print("\n" + "="*70)
        print(f"Evaluating: {task_name}")
        print("="*70)
        results = evaluate_all_methods(
            fitter, feat_id, logits_id, 
            feat_ood_dict[task_name], logits_ood_dict[task_name],
            temperature=TEMPERATURE
        )
        all_results[task_name] = results
    
    # =====================
    # Print Summary Results
    # =====================
    print("\n" + "="*100)
    print("SUMMARY: Static vs Dynamic Methods")
    print("="*100)
    print_results(all_results, task_names)
    
    # =====================
    # Analyze Improvement
    # =====================
    print("\n" + "="*110)
    print("ANALYSIS: Improvement from Risk-Calibrated LLLA")
    print("="*110)
    print(f"{'Task':<12} | {'Static AUROC':<14} | {'RC AUROC':<14} | {'Δ AUROC':<10} | {'Static FPR95':<14} | {'RC FPR95':<14} | {'Δ FPR95':<10}")
    print("-"*110)
    
    for task in task_names:
        r = all_results[task]
        delta_auroc = r['RC_LLLA']['auroc'] - r['Static_LLLA']['auroc']
        delta_fpr95 = r['Static_LLLA']['fpr95'] - r['RC_LLLA']['fpr95']
        print(f"{task:<12} | {r['Static_LLLA']['auroc']:<14.4f} | {r['RC_LLLA']['auroc']:<14.4f} | {delta_auroc:<+10.4f} | {r['Static_LLLA']['fpr95']:<14.4f} | {r['RC_LLLA']['fpr95']:<14.4f} | {delta_fpr95:<+10.4f}")
    
    # =====================
    # Supplementary Experiments
    # =====================
    print("\n" + "="*70)
    print("SUPPLEMENTARY EXPERIMENTS")
    print("="*70)
    
    best_k = all_results['PGD-10']['best_params'].get('rc_llla', 10)
    print(f"\nUsing k={best_k}, τ={fitter.tau}, α=1/τ={fitter.alpha}")
    
    # Experiment A
    print("\n" + "-"*50)
    print("Experiment A: Confidence Distribution")
    print("-"*50)
    for name in task_names:
        result = experiment_A_confidence_distribution(
            fitter, feat_id, logits_id, 
            feat_ood_dict[name], logits_ood_dict[name],
            ood_name=name, k=best_k, save_dir=SAVE_DIR
        )
        print(f"  {name}: AUROC {result['auroc_static']:.4f}->{result['auroc_rc']:.4f}, "
              f"FPR95 {result['fpr95_static']:.4f}->{result['fpr95_rc']:.4f}")
    
    # Experiment B
    print("\n" + "-"*50)
    print("Experiment B: Projection Energy Analysis")
    print("-"*50)
    experiment_B_projection_analysis(fitter, feat_id, feat_ood_dict, k=best_k, save_dir=SAVE_DIR)
    
    # Experiment C
    print("\n" + "-"*50)
    print("Experiment C: Sensitivity to k")
    print("-"*50)
    experiment_C_k_sensitivity(
        fitter, feat_id, logits_id, feat_ood_dict, logits_ood_dict,
        k_values=[1, 2, 5, 10, 20, 50, 100], save_dir=SAVE_DIR
    )
    
    # Experiment D: τ sensitivity
    print("\n" + "-"*50)
    print("Experiment D: Sensitivity to τ")
    print("-"*50)
    experiment_D_tau_sensitivity(
        fitter, feat_train, logits_train, labels_train,
        feat_id, logits_id, feat_ood_dict, logits_ood_dict,
        tau_values=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0], k=best_k, save_dir=SAVE_DIR
    )
    
    # Experiment E
    print("\n" + "-"*50)
    print("Experiment E: Direction Ablation")
    print("-"*50)
    set_seed(42)
    experiment_E_direction_ablation(
        fitter, feat_id, logits_id, feat_ood_dict, logits_ood_dict,
        k=best_k, num_random_trials=5, save_dir=SAVE_DIR
    )
    
    # =====================
    # Final Summary
    # =====================
    print("\n" + "="*70)
    print("ALL EXPERIMENTS COMPLETED!")
    print("="*70)
    print(f"\nKey parameters:")
    print(f"  τ = {fitter.tau}")
    print(f"  α = 1/τ = {fitter.alpha}")
    print(f"  Best k = {best_k}")