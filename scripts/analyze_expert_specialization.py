"""
Expert Specialization Analysis
================================
1. 用 C4 URL 字段将样本分为 6 类（code/wiki/news/academic/social/general）
2. 对 DeepSeekMoE 和 GraphMoE-Hebbian 各选一层，跑一遍测试集
3. 统计每个 expert 对每类输入的平均激活率
4. 计算 expert 特异性（激活率跨类方差）
5. Hebbian 专属：用邻接矩阵做 PCA/t-SNE + 聚类，与激活类别对比

Usage:
    python scripts/analyze_expert_specialization.py \
        --layer_idx 22 \
        --n_samples 3000 \
        --out_dir ./expert_analysis
"""

import argparse, os, re, json, gc, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from collections import defaultdict, Counter

from efr_moe import create_moe, GraphMoEHebbian
from distillation_trainer import TeacherLayerExtractor

# ---------------------------------------------------------------------------
# URL → category
# ---------------------------------------------------------------------------
CATEGORY_RULES = [
    ('code',     re.compile(r'github\.com|stackoverflow\.com|gitlab\.com|bitbucket\.com|'
                            r'npmjs\.com|pypi\.org|docs\.python\.org|cppreference|'
                            r'developer\.|devdocs|hackernews|hacker-news|hn\.', re.I)),
    ('wiki',     re.compile(r'wikipedia\.org|wikia\.com|fandom\.com|wikihow\.com|'
                            r'wikidata\.org|wikimedia\.org', re.I)),
    ('news',     re.compile(r'nytimes\.com|cnn\.com|bbc\.(com|co\.uk)|reuters\.com|'
                            r'theguardian\.com|washingtonpost\.com|huffpost\.com|'
                            r'foxnews\.com|apnews\.com|nbcnews\.com|usatoday\.com|'
                            r'wsj\.com|forbes\.com|businessinsider\.com|theatlantic|'
                            r'vox\.com|buzzfeed|dailymail|independent\.co\.uk|'
                            r'telegraph\.co\.uk|latimes\.com|chicagotribune|'
                            r'time\.com|newsweek\.com|politico\.com', re.I)),
    ('academic', re.compile(r'\.edu/|arxiv\.org|researchgate\.net|scholar\.google|'
                            r'pubmed\.ncbi|ncbi\.nlm\.nih\.gov|springer\.com|'
                            r'sciencedirect\.com|nature\.com|science\.org|'
                            r'journals\.|academic\.|proceedings\.|ieeexplore|'
                            r'dl\.acm\.org|semanticscholar', re.I)),
    ('social',   re.compile(r'reddit\.com|twitter\.com|quora\.com|facebook\.com|'
                            r'youtube\.com|instagram\.com|tumblr\.com|medium\.com|'
                            r'linkedin\.com|pinterest\.com', re.I)),
]
CATEGORIES = ['code', 'wiki', 'news', 'academic', 'social', 'general']
CAT2IDX = {c: i for i, c in enumerate(CATEGORIES)}

def url_to_category(url: str) -> str:
    if not url:
        return 'general'
    for cat, pattern in CATEGORY_RULES:
        if pattern.search(url):
            return cat
    return 'general'

# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------
def collect_categorized_data(tokenizer, cache_dir, seq_len, n_per_cat, device):
    """
    Stream C4 validation set, classify by URL, collect up to n_per_cat samples
    per category. Returns:
        input_ids:   (N, seq_len)
        attn_mask:   (N, seq_len)
        labels:      (N,) int  category index
    """
    ds = load_dataset("allenai/c4", "en", split="validation",
                      streaming=True, cache_dir=cache_dir)

    buckets = defaultdict(list)  # cat -> list of (input_ids, attn_mask)
    total_needed = n_per_cat * len(CATEGORIES)

    for item in ds:
        url  = item.get("url", "")
        text = item.get("text", "")
        if not text:
            continue
        cat = url_to_category(url)
        if len(buckets[cat]) >= n_per_cat:
            continue
        tok = tokenizer(text, truncation=True, padding="max_length",
                        max_length=seq_len, return_tensors="pt")
        buckets[cat].append((tok["input_ids"].squeeze(0),
                             tok["attention_mask"].squeeze(0)))
        if all(len(v) >= n_per_cat for v in buckets.values()):
            break

    all_ids, all_mask, all_labels = [], [], []
    for cat, samples in buckets.items():
        idx = CAT2IDX[cat]
        for ids, mask in samples:
            all_ids.append(ids)
            all_mask.append(mask)
            all_labels.append(idx)

    input_ids = torch.stack(all_ids)    # (N, seq_len)
    attn_mask  = torch.stack(all_mask)
    labels     = torch.tensor(all_labels, dtype=torch.long)

    counts = Counter(labels.tolist())
    print("  Category counts:", {CATEGORIES[k]: v for k,v in sorted(counts.items())})
    return input_ids, attn_mask, labels

# ---------------------------------------------------------------------------
# Expert activation collection
# ---------------------------------------------------------------------------
@torch.no_grad()
def collect_expert_activations(teacher, moe_module, layer_name,
                                input_ids, attn_mask, labels,
                                batch_size, device):
    """
    Returns:
        act_matrix: (num_categories, num_experts) float  - mean activation rate
        all_expert_acts: list of (N_tokens, num_experts) bool arrays per sample
    """
    extractor = TeacherLayerExtractor(teacher, layer_name)
    extractor.register_hook()

    n_cats = len(CATEGORIES)
    # will accumulate: per_cat_sum[c][e] = sum of activation rates
    # Expert count = total tokens seen per category
    dataset = torch.utils.data.TensorDataset(input_ids, attn_mask, labels)
    loader  = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)

    num_experts = moe_module.num_experts
    cat_expert_sum   = np.zeros((n_cats, num_experts), dtype=np.float64)
    cat_token_count  = np.zeros(n_cats, dtype=np.int64)

    moe_module.eval()
    for batch_ids, batch_mask, batch_labels in loader:
        batch_ids  = batch_ids.to(device)
        batch_mask = batch_mask.to(device)

        # Forward through teacher to trigger hook
        extractor.inputs.clear()
        extractor.outputs.clear()
        _ = teacher(input_ids=batch_ids, attention_mask=batch_mask)

        # hidden_states: list of (seq_len, d_model) per sample
        for sample_idx, (h, lbl) in enumerate(zip(extractor.inputs, batch_labels)):
            h = h.to(device).float()   # (seq_len, d_model), cast fp16→fp32 for MoE
            cat_idx = lbl.item()

            _, dbg = moe_module(h, return_debug_info=True)
            # expert_mask: (seq_len, num_experts) bool
            mask = dbg['expert_mask'].float().cpu().numpy()  # (T, E)
            cat_expert_sum[cat_idx]  += mask.sum(axis=0)
            cat_token_count[cat_idx] += mask.shape[0]

        extractor.inputs.clear()
        extractor.outputs.clear()

    extractor.remove_hook()

    # Normalize: activation rate = activations / total_tokens
    act_matrix = np.zeros((n_cats, num_experts), dtype=np.float32)
    for c in range(n_cats):
        if cat_token_count[c] > 0:
            act_matrix[c] = cat_expert_sum[c] / cat_token_count[c]

    return act_matrix, cat_token_count

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_heatmap(act_matrix, title, out_path, num_experts):
    """Heatmap: rows=categories, cols=experts (normalized per-row)."""
    fig, ax = plt.subplots(figsize=(min(num_experts * 0.25 + 2, 24), 4))
    # normalize each category row to [0,1] for visual clarity
    norm = act_matrix / (act_matrix.max(axis=1, keepdims=True) + 1e-9)
    sns.heatmap(norm, ax=ax, cmap='YlOrRd',
                xticklabels=10, yticklabels=CATEGORIES,
                cbar_kws={'label': 'Relative activation rate'})
    ax.set_xlabel('Expert ID')
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")

def plot_specialization(act_matrix, title, out_path):
    """
    Per-expert specialization: variance of activation across categories.
    Also show dominant-category assignment.
    """
    num_experts = act_matrix.shape[1]
    # Specialization = std across categories (higher = more specialized)
    spec = act_matrix.std(axis=0)                    # (E,)
    dominant = act_matrix.argmax(axis=0)             # (E,) category index
    cat_colors = plt.cm.tab10.colors

    fig, axes = plt.subplots(2, 1, figsize=(max(num_experts * 0.2, 14), 8))

    # Top: specialization score per expert, colored by dominant category
    ax = axes[0]
    colors = [cat_colors[d % len(cat_colors)] for d in dominant]
    bars = ax.bar(range(num_experts), spec, color=colors, alpha=0.85)
    ax.set_xlabel('Expert ID')
    ax.set_ylabel('Std of activation rate across categories')
    ax.set_title(f'{title} — Expert specialization (higher = more specialized)')
    from matplotlib.patches import Patch
    legend_els = [Patch(color=cat_colors[i], label=CATEGORIES[i]) for i in range(len(CATEGORIES))]
    ax.legend(handles=legend_els, loc='upper right', ncol=3, fontsize=8)
    ax.axhline(spec.mean(), color='red', linestyle='--', lw=1, alpha=0.7, label='mean')

    # Bottom: dominant-category distribution (how many experts per category)
    ax2 = axes[1]
    cat_counts = Counter(dominant.tolist())
    cats_present = sorted(cat_counts.keys())
    ax2.bar([CATEGORIES[c] for c in cats_present],
            [cat_counts[c] for c in cats_present],
            color=[cat_colors[c % len(cat_colors)] for c in cats_present],
            alpha=0.85)
    ax2.set_xlabel('Category')
    ax2.set_ylabel('Number of experts')
    ax2.set_title('Expert count per dominant category')
    for c in cats_present:
        pct = cat_counts[c] / num_experts * 100
        ax2.text(CATEGORIES[c], cat_counts[c] + 0.3, f'{pct:.0f}%', ha='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")

def gcn_structural_embedding(B: np.ndarray, n_hops: int = 4) -> np.ndarray:
    """
    纯结构 GCN 嵌入：所有结点用相同初始向量（单位矩阵行），
    经过 n_hops 次归一化邻接矩阵传播，捕捉 k 跳邻域结构差异。

    步骤：
      1. 对称归一化邻接矩阵：A_norm = D^{-1/2} (B + I) D^{-1/2}
         （加自环保留自身信息）
      2. 初始特征 H^(0) = I_N（单位矩阵，每个结点唯一 one-hot）
      3. 多跳传播（无激活函数，无可学习参数）：
         H^(k) = A_norm @ H^(k-1)
         → 第 k 跳后 H^(k)[i] 是结点 i 的 k 跳加权邻域分布
      4. 拼接所有跳的输出：[H^(1) | H^(2) | ... | H^(n_hops)]
         → 结点 i 的最终特征综合了 1~n_hops 跳的拓扑信息

    结点特征的差异完全由图结构（B）决定，与初始语义无关。
    """
    N = B.shape[0]
    # 加自环
    A = B + np.eye(N, dtype=np.float32)
    # 度矩阵归一化
    deg = A.sum(axis=1, keepdims=True).clip(min=1e-9)
    A_norm = A / np.sqrt(deg) / np.sqrt(deg.T)   # D^{-1/2} A D^{-1/2}

    H = np.eye(N, dtype=np.float32)              # H^(0) = I_N
    hops = []
    for _ in range(n_hops):
        H = A_norm @ H                           # H^(k) = A_norm @ H^(k-1)
        hops.append(H.copy())

    return np.concatenate(hops, axis=1)          # (N, N * n_hops)


def plot_graph_embedding(B_matrix, act_dominant, n_clusters, out_dir, layer_idx):
    """
    Hebbian 专属：
    1. 纯结构 GCN 嵌入（相同初始向量 + 多跳邻域传播）→ PCA → t-SNE
    2. K-Means 聚类（仅依赖图拓扑）
    3. 与激活类别对比（ARI / NMI）
    """
    num_experts = B_matrix.shape[0]
    B = B_matrix.numpy() if hasattr(B_matrix, 'numpy') else np.array(B_matrix)

    # --- 纯结构 GCN 嵌入（4 跳，相同初始化） ---
    H = gcn_structural_embedding(B, n_hops=4)    # (N, N*4)

    # --- PCA 降维（保留主要方差） ---
    n_pca = min(30, num_experts - 1)
    pca = PCA(n_components=n_pca, random_state=42)
    H_pca = pca.fit_transform(H)
    var_exp_total = pca.explained_variance_ratio_.sum() * 100
    var_exp_2 = pca.explained_variance_ratio_[:2].sum() * 100

    # --- t-SNE 2D ---
    tsne = TSNE(n_components=2, perplexity=min(30, num_experts // 3),
                random_state=42, n_iter=1000)
    H_2d = tsne.fit_transform(H_pca)

    # --- K-Means（在 PCA 空间聚类） ---
    km = KMeans(n_clusters=n_clusters, n_init=20, random_state=42)
    cluster_labels = km.fit_predict(H_pca)

    # --- ARI / NMI ---
    ari = adjusted_rand_score(act_dominant, cluster_labels)
    nmi = normalized_mutual_info_score(act_dominant, cluster_labels)

    cat_colors = plt.cm.tab10.colors
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Left: colored by graph cluster
    ax = axes[0]
    for cl in range(n_clusters):
        mask = cluster_labels == cl
        ax.scatter(H_2d[mask, 0], H_2d[mask, 1], s=80,
                   color=cat_colors[cl % len(cat_colors)],
                   alpha=0.85, label=f'Graph cluster {cl} (n={mask.sum()})')
    ax.set_title(f'GCN structural embedding (4-hop, same init) → t-SNE\n'
                 f'Layer {layer_idx}  |  PCA {n_pca}D var={var_exp_total:.1f}%  |  {n_clusters} clusters')
    ax.legend(fontsize=8, loc='best')
    ax.set_xlabel('t-SNE dim 1'); ax.set_ylabel('t-SNE dim 2')

    # Right: colored by activation-dominant category
    ax2 = axes[1]
    for ci, cat in enumerate(CATEGORIES):
        mask = act_dominant == ci
        if mask.sum() > 0:
            ax2.scatter(H_2d[mask, 0], H_2d[mask, 1], s=80,
                        color=cat_colors[ci % len(cat_colors)],
                        alpha=0.85, label=f'{cat} ({mask.sum()})')
    ax2.set_title(f'Same embedding — colored by activation-dominant category\n'
                  f'ARI={ari:.3f}  NMI={nmi:.3f}  (graph structure ↔ text category)')
    ax2.legend(fontsize=8, loc='best')
    ax2.set_xlabel('t-SNE dim 1'); ax2.set_ylabel('t-SNE dim 2')

    plt.tight_layout()
    out_path = os.path.join(out_dir, f'graph_embedding_layer{layer_idx}.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")
    print(f"  Graph cluster vs. activation category:  ARI={ari:.4f}  NMI={nmi:.4f}")
    return ari, nmi

def plot_comparison(act_ds, act_hebb, layer_idx, out_dir):
    """Side-by-side mean specialization score comparison."""
    spec_ds   = act_ds.std(axis=0)
    spec_hebb = act_hebb.std(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(16, 4), sharey=True)
    for ax, spec, title in [
        (axes[0], spec_ds,   'DeepSeekMoE (top-30)'),
        (axes[1], spec_hebb, 'GraphMoE-Hebbian v3'),
    ]:
        ax.bar(range(len(spec)), sorted(spec, reverse=True), color='steelblue', alpha=0.8)
        ax.axhline(spec.mean(), color='red', linestyle='--', lw=1.2,
                   label=f'mean={spec.mean():.4f}')
        ax.set_xlabel('Expert rank (by specialization)')
        ax.set_ylabel('Std across categories')
        ax.set_title(f'{title}\nLayer {layer_idx}')
        ax.legend(fontsize=9)
    plt.suptitle('Expert specialization comparison: DeepSeek vs Hebbian', fontsize=13)
    plt.tight_layout()
    out_path = os.path.join(out_dir, f'specialization_comparison_layer{layer_idx}.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path',   default='./model/deepseek-llm-7b-base')
    parser.add_argument('--cache_dir',    default='./model/datasets')
    parser.add_argument('--layer_idx',    type=int, default=22)
    parser.add_argument('--n_per_cat',    type=int, default=300,
                        help='Samples per category (total = n_per_cat × 6)')
    parser.add_argument('--batch_size',   type=int, default=8)
    parser.add_argument('--seq_len',      type=int, default=128)
    parser.add_argument('--num_experts',  type=int, default=64)
    parser.add_argument('--expert_d_ff',  type=int, default=344)
    parser.add_argument('--num_shared',   type=int, default=2)
    parser.add_argument('--top_k',        type=int, default=6)
    parser.add_argument('--ckpt_deepseek',
        default='./moe_checkpoints_k6/deepseek/deepseek/layers_{layer}_mlp/best_model.pt')
    parser.add_argument('--ckpt_hebbian',
        default='./moe_checkpoints_k6/graph_hebbian/graph_hebbian/layers_{layer}_mlp/best_model.pt')
    parser.add_argument('--out_dir',      default='./expert_analysis')
    parser.add_argument('--device',       default='cuda')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    layer_name = f'layers.{args.layer_idx}.mlp'
    n_cats = len(CATEGORIES)

    # ---- Load teacher ----
    print(f"\n[1/5] Loading teacher model from {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    teacher = AutoModel.from_pretrained(args.model_path, torch_dtype=torch.float16).to(device)
    teacher.eval()
    d_model = teacher.config.hidden_size
    d_ff    = teacher.config.intermediate_size

    # ---- Collect categorized data ----
    print(f"\n[2/5] Streaming C4 validation data ({args.n_per_cat} per category × {n_cats} categories)")
    input_ids, attn_mask, labels = collect_categorized_data(
        tokenizer, args.cache_dir, args.seq_len, args.n_per_cat, device)
    print(f"  Total samples: {len(labels)}")

    results = {}

    for method in ('deepseek', 'hebbian'):
        print(f"\n[3-4/5] Analyzing: {method.upper()}")

        if method == 'deepseek':
            ckpt_path = args.ckpt_deepseek.format(layer=args.layer_idx)
            moe = create_moe('deepseek', d_model=d_model, d_ff=d_ff,
                             num_experts=args.num_experts, expert_d_ff=args.expert_d_ff,
                             max_active_experts=args.top_k + args.num_shared,
                             num_shared_experts=args.num_shared)
        else:
            ckpt_path = args.ckpt_hebbian.format(layer=args.layer_idx)
            moe = create_moe('graph_hebbian', d_model=d_model, d_ff=d_ff,
                             num_experts=args.num_experts, expert_d_ff=args.expert_d_ff,
                             max_active_experts=args.top_k + args.num_shared,
                             num_shared_experts=args.num_shared)

        if not os.path.exists(ckpt_path):
            print(f"  WARNING: checkpoint not found: {ckpt_path}, skipping.")
            continue

        ckpt = torch.load(ckpt_path, map_location='cpu')
        sd = ckpt.get('model_state_dict', ckpt)
        moe.load_state_dict(sd, strict=False)
        del ckpt, sd; gc.collect()
        moe = moe.to(device).eval()

        # Collect activations
        act_matrix, cat_counts = collect_expert_activations(
            teacher, moe, layer_name,
            input_ids, attn_mask, labels,
            args.batch_size, device)

        results[method] = {
            'act_matrix': act_matrix,
            'cat_counts': cat_counts.tolist(),
            'mean_spec':  float(act_matrix.std(axis=0).mean()),
            'dominant':   act_matrix.argmax(axis=0).tolist(),
        }

        # Save raw matrix
        np.save(os.path.join(args.out_dir, f'act_matrix_{method}_L{args.layer_idx}.npy'), act_matrix)

        # Plot heatmap
        plot_heatmap(act_matrix,
                     f'Expert activation rate by category — {method} Layer {args.layer_idx}',
                     os.path.join(args.out_dir, f'heatmap_{method}_L{args.layer_idx}.png'),
                     args.num_experts)

        # Plot specialization
        plot_specialization(act_matrix,
                            f'{method} Layer {args.layer_idx}',
                            os.path.join(args.out_dir, f'specialization_{method}_L{args.layer_idx}.png'))

        # Hebbian-only: graph embedding analysis
        if method == 'hebbian':
            ckpt2 = torch.load(ckpt_path.format(layer=args.layer_idx) if '{layer}' in ckpt_path
                               else ckpt_path, map_location='cpu')
            sd2 = ckpt2.get('model_state_dict', ckpt2)
            B = sd2.get('moe_module.edge_weights',
                        sd2.get('edge_weights', None))
            del ckpt2, sd2; gc.collect()

            if B is not None:
                print("  Running graph embedding (PCA + t-SNE + KMeans)...")
                act_dominant = np.array(results['hebbian']['dominant'])
                ari, nmi = plot_graph_embedding(
                    B.float(), act_dominant, n_clusters=n_cats,
                    out_dir=args.out_dir, layer_idx=args.layer_idx)
                results['hebbian']['graph_ARI'] = ari
                results['hebbian']['graph_NMI'] = nmi
            else:
                print("  edge_weights not found in checkpoint, skipping graph embedding.")

        del moe; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---- Side-by-side comparison ----
    if 'deepseek' in results and 'hebbian' in results:
        print("\n[5/5] Generating comparison plot...")
        plot_comparison(results['deepseek']['act_matrix'],
                        results['hebbian']['act_matrix'],
                        args.layer_idx, args.out_dir)

    # ---- Print summary ----
    print("\n" + "=" * 60)
    print("EXPERT SPECIALIZATION SUMMARY")
    print("=" * 60)
    for method, r in results.items():
        spec = np.array(r['act_matrix']).std(axis=0)
        dom  = Counter(r['dominant'])
        print(f"\n  {method.upper()} (Layer {args.layer_idx})")
        print(f"    Mean specialization (std): {spec.mean():.5f}")
        print(f"    Max  specialization (std): {spec.max():.5f}")
        print(f"    Experts per category: " +
              ", ".join(f"{CATEGORIES[k]}={v}" for k,v in sorted(dom.items())))
        if 'graph_ARI' in r:
            print(f"    Graph cluster ARI: {r['graph_ARI']:.4f}  NMI: {r['graph_NMI']:.4f}")

    # Save summary JSON
    summary = {k: {kk: vv for kk, vv in v.items() if kk != 'act_matrix'}
               for k, v in results.items()}
    with open(os.path.join(args.out_dir, f'summary_L{args.layer_idx}.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Summary saved to {args.out_dir}/summary_L{args.layer_idx}.json")

if __name__ == '__main__':
    main()
