"""
LLLA vs RC-LLLA Schematic Diagram
Illustrating the blind spot problem and RC correction effect

Core elements:
1. Blue point cloud: ID data
2. ★: Class center (posterior mean)
3. Red ✕: Adversarial samples (along blind direction)
4. Gray dashed ellipse: LLLA iso-confidence contour (elongated, enclosing adversarial samples)
5. Orange solid ellipse: RC-LLLA iso-confidence contour (contracted, excluding adversarial samples)
6. Arrow: blind direction
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, Ellipse
import numpy as np
import os

def set_style():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
    })


def create_comparison_figure(save_dir="figures"):
    """
    Create LLLA vs RC-LLLA comparison schematic diagram
    """
    set_style()
    os.makedirs(save_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    np.random.seed(42)
    
    # ========== 1. Blue point cloud: ID data ==========
    n_points = 60
    # ID data concentrated at center with certain distribution
    id_data = np.random.randn(n_points, 2) * 0.8
    ax.scatter(id_data[:, 0], id_data[:, 1], 
               c='#3498DB', s=40, alpha=0.6, 
               edgecolors='#2471A3', linewidths=0.5,
               label='ID Data', zorder=3)
    
    # ========== 2. ★: Class center ==========
    center = np.array([0, 0])
    ax.scatter(center[0], center[1], marker='*', s=300, 
               c='#F4D03F', edgecolors='#B7950B', linewidths=1.5,
               label='Class Center', zorder=5)
    
    # ========== 3. Red ✕: Adversarial samples (along blind direction) ==========
    # Adversarial samples are along the blind direction, far from center
    adv_samples = np.array([
        [3.2, 0.3],
        [3.8, -0.2],
    ])
    ax.scatter(adv_samples[:, 0], adv_samples[:, 1], 
               marker='X', s=150, c='#E74C3C', 
               edgecolors='#922B21', linewidths=1.5,
               label='Adversarial', zorder=5)
    
    # ========== 4. LLLA iso-confidence contour (gray dashed, elongated) ==========
    # Ellipse elongated along blind direction (horizontal)
    ellipse_llla = Ellipse(
        xy=center, 
        width=8.5,   # Major axis (blind direction)
        height=2.8,  # Minor axis (sensitive direction)
        angle=5,     # Slight tilt
        facecolor='none',
        edgecolor='#7F8C8D',
        linestyle='--',
        linewidth=2.5,
        label='LLLA',
        zorder=2
    )
    ax.add_patch(ellipse_llla)
    
    # ========== 5. RC-LLLA iso-confidence contour (orange solid, contracted) ==========
    # Ellipse contracted along blind direction
    ellipse_rc = Ellipse(
        xy=center, 
        width=5.0,   # Contracted major axis
        height=2.5,  # Minor axis basically unchanged
        angle=5,
        facecolor='none',
        edgecolor='#E67E22',
        linestyle='-',
        linewidth=2.5,
        label='RC-LLLA',
        zorder=2
    )
    ax.add_patch(ellipse_rc)
    
    # ========== 6. Blind direction arrow (horizontal direction) ==========
    ax.annotate(
        '', 
        xy=(4.5, 0), 
        xytext=(2.0, 0),
        arrowprops=dict(
            arrowstyle='-|>',
            color='#8E44AD',
            lw=2,
            mutation_scale=15
        ),
        zorder=4
    )
    ax.text(3.25, -0.5, r'Blind Direction $(\gamma(u) \rightarrow 0)$', 
            fontsize=10, color='#8E44AD', ha='center', va='top',
            fontweight='bold')
    
    # ========== 7. Annotations ==========
    # LLLA annotation
    ax.annotate(
        'LLLA', 
        xy=(-3.5, 0.8), 
        xytext=(-3.0, 2.2),
        fontsize=11, 
        color='#7F8C8D',
        fontweight='bold',
        ha='center',
        arrowprops=dict(arrowstyle='->', color='#7F8C8D', lw=1.5),
        zorder=6
    )
    
    # RC-LLLA annotation
    ax.annotate(
        'RC-LLLA', 
        xy=(2.0, 0.9), 
        xytext=(1.0, 2.2),
        fontsize=11, 
        color='#E67E22',
        fontweight='bold',
        ha='center',
        arrowprops=dict(arrowstyle='->', color='#E67E22', lw=1.5),
        zorder=6
    )
    
    # Adversarial samples annotation
    ax.text(3.5, 0.9, 'Adversarial', fontsize=9, color='#C0392B',
            fontweight='bold', ha='center', va='bottom')
    
    # ========== Settings ==========
    ax.set_xlim([-4, 6.5])
    ax.set_ylim([-3.5, 3.5])
    ax.set_aspect('equal')
    
    # Axes
    ax.axhline(y=0, color='#BDC3C7', linewidth=0.8, linestyle='-', zorder=1)
    ax.axvline(x=0, color='#BDC3C7', linewidth=0.8, linestyle='-', zorder=1)
    
    ax.set_xlabel('Feature Dimension 1', fontsize=11)
    ax.set_ylabel('Feature Dimension 2', fontsize=11)
    ax.set_title('LLLA vs RC-LLLA: Iso-Confidence Contours in Feature Space', 
                 fontsize=12, fontweight='bold', pad=10)
    
    # Legend
    legend_elements = [
        plt.scatter([], [], c='#3498DB', s=50, alpha=0.7, label='ID Data'),
        plt.scatter([], [], marker='*', c='#F4D03F', s=150, edgecolors='#B7950B', label='Class Center'),
        plt.scatter([], [], marker='X', c='#E74C3C', s=100, label='Adversarial'),
        mpatches.Patch(facecolor='none', edgecolor='#7F8C8D', linestyle='--', linewidth=2, label='LLLA'),
        mpatches.Patch(facecolor='none', edgecolor='#E67E22', linestyle='-', linewidth=2, label='RC-LLLA'),
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=9, framealpha=0.95)
    
    # Description text
    ax.text(0.02, 0.02, 'Ellipses: equal-confidence contours', 
            transform=ax.transAxes, fontsize=9, fontstyle='italic',
            verticalalignment='bottom', horizontalalignment='left',
            color='#566573')
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    fig.savefig(os.path.join(save_dir, 'fig_llla_vs_rcllla.png'), bbox_inches='tight', dpi=300)
    fig.savefig(os.path.join(save_dir, 'fig_llla_vs_rcllla.pdf'), bbox_inches='tight')
    print(f"✓ Saved: fig_llla_vs_rcllla")
    plt.show()
    plt.close()


def create_cleaner_figure(save_dir="figures"):
    """
    Cleaner version, highlighting the core comparison
    """
    set_style()
    os.makedirs(save_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(7, 5.5))
    
    np.random.seed(123)  # Different seed to avoid outliers
    
    # ========== ID data point cloud (elongated along blind direction) ==========
    n_points = 55
    # ID data has wider distribution along blind direction (horizontal)
    # This is exactly what causes H to have large eigenvalues in this direction, leading to posterior shrinkage
    id_data = np.random.randn(n_points, 2)
    id_data[:, 0] *= 1.3  # Horizontal direction (blind direction) elongated
    id_data[:, 1] *= 0.55  # Vertical direction compressed
    # Remove overly extreme points
    mask = (np.abs(id_data[:, 0]) < 3.5) & (np.abs(id_data[:, 1]) < 1.5)
    id_data = id_data[mask]
    ax.scatter(id_data[:, 0], id_data[:, 1], 
               c='#5DADE2', s=35, alpha=0.5, 
               edgecolors='#2E86AB', linewidths=0.3,
               zorder=3)
    
    # ========== Class center ==========
    center = np.array([0, 0])
    ax.scatter(center[0], center[1], marker='*', s=250, 
               c='#F4D03F', edgecolors='#9A7D0A', linewidths=1.2,
               zorder=5)
    
    # ========== Adversarial samples ==========
    adv_samples = np.array([
        [3.0, 0.15],
        [-3.5, -0.1],
    ])
    ax.scatter(adv_samples[:, 0], adv_samples[:, 1], 
               marker='X', s=120, c='#E74C3C', 
               edgecolors='#922B21', linewidths=1.2,
               zorder=5)
    
    # ========== LLLA ellipse (elongated) ==========
    ellipse_llla = Ellipse(
        xy=center, 
        width=8.0,
        height=2.5,
        angle=3,
        facecolor='#AEB6BF',
        alpha=0.15,
        edgecolor='#5D6D7E',
        linestyle='--',
        linewidth=2.2,
        zorder=2
    )
    ax.add_patch(ellipse_llla)
    
    # ========== RC-LLLA ellipse (contracted) ==========
    ellipse_rc = Ellipse(
        xy=center, 
        width=4.5,
        height=2.3,
        angle=3,
        facecolor='#FDEBD0',
        alpha=0.2,
        edgecolor='#E67E22',
        linestyle='-',
        linewidth=2.2,
        zorder=2
    )
    ax.add_patch(ellipse_rc)
    
    # ========== Blind direction arrow ==========
    ax.annotate(
        '', 
        xy=(4.2, 0), 
        xytext=(1.8, 0),
        arrowprops=dict(
            arrowstyle='-|>',
            color='#8E44AD',
            lw=2.5,
            mutation_scale=18
        ),
        zorder=4
    )
    ax.text(3.2, -0.1, r'Blind Direction $(\gamma(u) \rightarrow 0)$', 
            fontsize=10, color='#8E44AD', ha='center', va='top',
            fontweight='bold')
    
    # ========== Annotations (left-right symmetric) ==========
    # LLLA - right side, pointing to gray dashed ellipse
    ax.text(3.5, 1.6, 'LLLA', fontsize=12, color='#5D6D7E', 
            fontweight='bold', ha='center',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                     edgecolor='#5D6D7E', alpha=0.9))
    ax.annotate('', xy=(3.2, 0.8), xytext=(3.5, 1.4),
                arrowprops=dict(arrowstyle='->', color='#5D6D7E', lw=1.2))
    
    # RC-LLLA - left side, pointing to orange solid ellipse
    ax.text(-2.6, 1.2, 'RC-LLLA', fontsize=12, color='#E67E22', 
            fontweight='bold', ha='center',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                     edgecolor='#E67E22', alpha=0.9))
    ax.annotate('', xy=(-2.1, 0.5), xytext=(-2.6, 1.0),
                arrowprops=dict(arrowstyle='->', color='#E67E22', lw=1.2))
    
    # ========== Legend (upper left corner) ==========
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#5DADE2', 
               markersize=8, alpha=0.7, label='ID Data'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor='#F4D03F', 
               markeredgecolor='#9A7D0A', markersize=14, label='Class Center'),
        Line2D([0], [0], marker='X', color='w', markerfacecolor='#E74C3C', 
               markeredgecolor='#922B21', markersize=10, label='Adversarial / Near-OOD'),
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=9, framealpha=0.95)
    
    # Legend description (lower left corner)
    ax.text(0.02, 0.02, 'Ellipses: equal-confidence contours', 
            transform=ax.transAxes, fontsize=9, fontstyle='italic',
            verticalalignment='bottom', horizontalalignment='left',
            color='#566573')
    
    # ========== Settings ==========
    ax.set_xlim([-4.5, 5])
    ax.set_ylim([-2.5, 2.8])
    ax.set_aspect('equal')
    
    ax.axhline(y=0, color='#D5D8DC', linewidth=0.6, linestyle='-', zorder=1)
    ax.axvline(x=0, color='#D5D8DC', linewidth=0.6, linestyle='-', zorder=1)
    
    ax.set_xlabel('Feature Dimension 1', fontsize=11)
    ax.set_ylabel('Feature Dimension 2', fontsize=11)
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', which='both', length=0)
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    
    plt.tight_layout()
    fig.savefig(os.path.join(save_dir, 'fig_llla_vs_rcllla_clean.png'), bbox_inches='tight', dpi=300)
    fig.savefig(os.path.join(save_dir, 'fig_llla_vs_rcllla_clean.pdf'), bbox_inches='tight')
    print(f"✓ Saved: fig_llla_vs_rcllla_clean")
    plt.show()
    plt.close()


if __name__ == "__main__":
    save_dir = "figures"
    os.makedirs(save_dir, exist_ok=True)
    
    create_comparison_figure(save_dir)
    create_cleaner_figure(save_dir)
    
    print("\n✓ All figures saved!")