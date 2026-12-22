import os
os.environ['MPLCONFIGDIR'] = os.path.join(os.path.dirname(os.path.dirname(__file__)), '.matplotlib_cache')
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

GRAPHS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'static', 'graphs')

def ensure_graphs_dir():
    os.makedirs(GRAPHS_DIR, exist_ok=True)

def analyze_blockchain_data(df):
    ensure_graphs_dir()
    
    # Standardize column mapping for fraud flag
    flag_col = 'FLAG' if 'FLAG' in df.columns else 'flag'
    
    total_tx = int(len(df))
    fraud_cases = int((df[flag_col] == 1).sum())
    normal_cases = int((df[flag_col] == 0).sum())
    fraud_rate = round((fraud_cases / total_tx * 100), 2) if total_tx > 0 else 0.0
    
    # Key numeric features for correlation & distribution
    feature_candidates = [
        'val_in', 'val_out', 'sent_tnx', 'received_tnx',
        'avg val sent', 'avg val received',
        'total Ether sent', 'total ether received', 'Sent tnx', 'Received Tnx',
    ]
    
    num_cols = [col for col in feature_candidates if col in df.columns]
    if not num_cols:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        num_cols = [c for c in num_cols if c.upper() != 'FLAG' and c.lower() != 'index']
    num_cols = list(dict.fromkeys(num_cols))

    # Summary statistics
    summary_stats = df[num_cols].describe().round(4).to_dict() if num_cols else {}

    # Heatmap Generation
    plt.figure(figsize=(10, 8))
    sns.set_theme(style="dark")
    plt.rcParams.update({
        'figure.facecolor': '#0a0a0f',
        'axes.facecolor': '#12121a',
        'text.color': '#f3f4f6',
        'axes.labelcolor': '#f3f4f6',
        'xtick.color': '#9ca3af',
        'ytick.color': '#9ca3af'
    })
    
    corr_cols = num_cols[:8]
    if flag_col in df.columns:
        corr_cols.append(flag_col)
        
    corr_df = df[corr_cols].corr()
    mask = np.triu(np.ones_like(corr_df, dtype=bool))
    
    fig, ax = plt.subplots(figsize=(9, 7), facecolor='#0a0a0f')
    ax.set_facecolor('#12121a')
    sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="magma", mask=mask,
                cbar_kws={'label': 'Correlation'}, ax=ax, annot_kws={"size": 9})
    plt.title('Blockchain Feature Correlation Matrix', color='#f3f4f6', fontsize=14, pad=15)
    plt.tight_layout()
    heatmap_path = os.path.join(GRAPHS_DIR, 'correlation_heatmap.png')
    plt.savefig(heatmap_path, dpi=150, bbox_inches='tight', facecolor='#0a0a0f')
    plt.close('all')

    # Fraud Distribution Pie/Bar Chart
    fig, ax = plt.subplots(figsize=(7, 5), facecolor='#0a0a0f')
    ax.set_facecolor('#12121a')
    categories = ['Normal (0)', 'Fraud (1)']
    counts = [normal_cases, fraud_cases]
    colors = ['#10b981', '#ef4444']
    
    bars = ax.bar(categories, counts, color=colors, width=0.5, edgecolor='#374151', linewidth=1.5)
    ax.set_ylabel('Transaction Count', color='#f3f4f6')
    ax.set_title('Ethereum Fraud vs Normal Distribution', color='#f3f4f6', fontsize=14, pad=15)
    ax.grid(axis='y', linestyle='--', alpha=0.3, color='#4b5563')
    
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, yval + (total_tx * 0.01), f'{yval} ({yval/total_tx*100:.1f}%)', 
                ha='center', va='bottom', color='#f3f4f6', fontweight='bold')
                
    plt.tight_layout()
    dist_path = os.path.join(GRAPHS_DIR, 'fraud_distribution.png')
    plt.savefig(dist_path, dpi=150, bbox_inches='tight', facecolor='#0a0a0f')
    plt.close('all')

    # Volume Distribution Plot
    fig, ax = plt.subplots(figsize=(8, 5), facecolor='#0a0a0f')
    ax.set_facecolor('#12121a')
    
    # Pick volume columns if available
    vol_col = next((c for c in ['Sent tnx', 'sent_tnx', 'total Ether sent', 'val_out'] if c in df.columns), None)
    if vol_col:
        sample_df = df.head(100)
        ax.plot(sample_df.index, sample_df[vol_col], color='#3b82f6', label='Transaction Volume', linewidth=2)
        ax.set_xlabel('Sample Index', color='#f3f4f6')
        ax.set_ylabel('Volume / Count', color='#f3f4f6')
        ax.set_title(f'Transaction Volume Trend Sample ({vol_col})', color='#f3f4f6', fontsize=14, pad=15)
        ax.grid(True, linestyle='--', alpha=0.3, color='#4b5563')
        ax.legend(facecolor='#12121a', edgecolor='#374151', labelcolor='#f3f4f6')
    
    plt.tight_layout()
    vol_path = os.path.join(GRAPHS_DIR, 'volume_distribution.png')
    plt.savefig(vol_path, dpi=150, bbox_inches='tight', facecolor='#0a0a0f')
    plt.close('all')

    return {
        'total_transactions': total_tx,
        'fraud_cases': fraud_cases,
        'normal_cases': normal_cases,
        'fraud_rate': fraud_rate,
        'features_found': num_cols,
        'graphs': {
            'correlation_heatmap': '/static/graphs/correlation_heatmap.png',
            'fraud_distribution': '/static/graphs/fraud_distribution.png',
            'volume_distribution': '/static/graphs/volume_distribution.png'
        }
    }
