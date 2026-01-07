import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import ttest_ind, mannwhitneyu
from transformers import AutoTokenizer, AutoModel
import torch
from define_entity_groups import *
from get_embeddings import get_sequence_embedding, get_sequence_embedding_layer_range


EXTRACTORS = {
    'locations': extract_locations,
    'ships': extract_ships,
    'commodities': extract_commodities,
    'enslaved_patients': extract_enslaved_patients,
    'leaving_agents': extract_leaving_agents,
    'moving_instruments': extract_moving_instruments,
    'given_patients': extract_given_patients,
    'enslaving_agents': extract_enslavers,
    'agents': extract_agents,
    'patients': extract_patients,
    'time': extract_time,
    'dates': extract_dates
}

SRL_EXTRACTORS = {
    'enslaved_patients': extract_enslaved_patients,
    'leaving_agents': extract_leaving_agents,
    'moving_instruments': extract_moving_instruments,
    'given_patients': extract_given_patients,
    'enslaving_agents': extract_enslavers,
    'agents': extract_agents,
    'patients': extract_patients,
    'time': extract_time
}

ENT_EXTRACTORS = {
    'locations': extract_locations,
    'ships': extract_ships,
    'commodities': extract_commodities,
    'dates': extract_dates
}

EVT_EXTRACTORS = {
    'translocation': extract_translocations
}

def set_all_seeds(seed=42):
    """Set seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # For deterministic behavior (can be slower)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_pairwise_similarities(sim_matrix):
    """
    Extract pairwise similarities from a similarity matrix.
    Excludes diagonal (self-similarity).
    """
    upper_tri_indices = np.triu_indices_from(sim_matrix, k=1)
    return sim_matrix[upper_tri_indices]
def compute_snr_similarities(category_embeddings, random_embeddings):
    """
    Compute signal-to-noise ratio normalized similarities.

    SNR formula: (similarity - random_mean) / random_std

    Args:
        category_embeddings: (n_category, embedding_dim) - raw embeddings for category
        random_embeddings: (n_random, embedding_dim) - raw embeddings for random samples

    Returns:
        dict with normalized similarities and statistics
    """
    # Compute raw similarity matrices
    category_sim_matrix = cosine_similarity(category_embeddings)
    random_sim_matrix = cosine_similarity(random_embeddings)

    # Extract pairwise similarities
    category_sims_raw = get_pairwise_similarities(category_sim_matrix)
    random_sims_raw = get_pairwise_similarities(random_sim_matrix)

    # Compute random baseline statistics
    random_mean = random_sims_raw.mean()
    random_std = random_sims_raw.std()

    # Normalize category similarities using SNR
    category_sims_snr = (category_sims_raw - random_mean) / random_std

    # Random similarities normalized (should center around 0 with std ~1)
    random_sims_snr = (random_sims_raw - random_mean) / random_std

    results = {
        'category_sims_raw': category_sims_raw,
        'random_sims_raw': random_sims_raw,
        'category_sims_snr': category_sims_snr,
        'random_sims_snr': random_sims_snr,
        'random_mean': random_mean,
        'random_std': random_std,
        'category_mean_raw': category_sims_raw.mean(),
        'category_std_raw': category_sims_raw.std(),
        'category_mean_snr': category_sims_snr.mean(),
        'category_std_snr': category_sims_snr.std(),
        'random_mean_snr': random_sims_snr.mean(),
        'random_std_snr': random_sims_snr.std()
    }

    return results


def compare_snr_similarities(category_embeddings, random_embeddings, outfile,
                             category_name="Category", plot=True):
    """
    Compare category similarities to random baseline using SNR normalization.

    Args:
        category_embeddings: (n_category, embedding_dim) - embeddings for category items
        random_embeddings: (n_random, embedding_dim) - embeddings for random samples
        category_name: name of the category for plotting
        plot: whether to create visualizations

    Returns:
        dict with statistics and similarity arrays
    """
    # Compute SNR-normalized similarities
    results = compute_snr_similarities(category_embeddings, random_embeddings)



    # Statistical tests on SNR-normalized values
    t_stat, t_pval = ttest_ind(results['category_sims_snr'], results['random_sims_snr'])
    u_stat, u_pval = mannwhitneyu(results['category_sims_snr'], results['random_sims_snr'],
                                  alternative='greater')

    results['t_statistic'] = t_stat
    results['t_pvalue'] = t_pval
    results['u_statistic'] = u_stat
    results['u_pvalue'] = u_pval

    # Print results
    print(f"\n{'=' * 70}")
    print(f"SNR-Normalized Similarity Comparison: {category_name} vs Random")
    print(f"{'=' * 70}")

    print(f"\nRandom Baseline:")
    print(f"  Mean similarity:   {results['random_mean']:.4f}")
    print(f"  Std similarity:    {results['random_std']:.4f}")

    print(f"\n{category_name} entities (RAW):")
    print(f"  Mean similarity:   {results['category_mean_raw']:.4f} ± {results['category_std_raw']:.4f}")
    print(f"  N comparisons:     {len(results['category_sims_raw'])}")

    print(f"\n{category_name} entities (SNR-normalized):")
    print(f"  Mean SNR:          {results['category_mean_snr']:.4f} ± {results['category_std_snr']:.4f}")
    print(
        f"  Interpretation:    {category_name} similarities are {results['category_mean_snr']:.2f} std devs above random")

    print(f"\nRandom tokens (SNR-normalized, sanity check):")
    print(f"  Mean SNR:          {results['random_mean_snr']:.4f} ± {results['random_std_snr']:.4f}")
    print(f"  (Should be ~0 ± 1)")

    print(f"\nStatistical Tests (on SNR values):")
    print(f"  T-test:            t={t_stat:.4f}, p={t_pval:.4e}")
    print(f"  Mann-Whitney U:    U={u_stat:.1f}, p={u_pval:.4e}")

    # Interpret based on SNR value and effect size
    effect_size = results['category_mean_snr']
    abs_effect = abs(effect_size)

    # Determine if difference is meaningful (using Cohen's d guidelines)
    # Small: 0.2, Medium: 0.5, Large: 0.8
    if abs_effect < 0.2:
        magnitude = "negligible"
    elif abs_effect < 0.5:
        magnitude = "small"
    elif abs_effect < 0.8:
        magnitude = "medium"
    else:
        magnitude = "large"

    if t_pval < 0.001:
        if effect_size > 0:
            print(f"\n  → {category_name} entities are statistically significantly MORE similar (p < 0.001)")
        else:
            print(f"\n  → {category_name} entities are statistically significantly LESS similar (p < 0.001)")
        print(
            f"     Effect size: {effect_size:.2f} standard deviations {'above' if effect_size > 0 else 'below'} random ({magnitude} effect)")
    elif t_pval < 0.05:
        if effect_size > 0:
            print(f"\n  → {category_name} entities are statistically significantly MORE similar (p < 0.05)")
        else:
            print(f"\n  → {category_name} entities are statistically significantly LESS similar (p < 0.05)")
        print(
            f"     Effect size: {effect_size:.2f} standard deviations {'above' if effect_size > 0 else 'below'} random ({magnitude} effect)")
    else:
        print(f"\n  → No significant difference (p = {t_pval:.4f})")
        print(f"     Effect size: {effect_size:.2f} standard deviations ({magnitude})")

    if abs_effect < 0.2 and t_pval < 0.05:
        print(f"\n  ⚠️  Note: Statistically significant but effect size is {magnitude}.")
        print(f"      This may not be practically meaningful.")

    # Visualization
    if plot:
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # Left: SNR-normalized similarities histogram
        ax1 = axes[0]
        ax1.hist(results['random_sims_snr'], bins=50, alpha=0.6, label='Random',
                 color='gray', density=True)
        ax1.hist(results['category_sims_snr'], bins=50, alpha=0.6, label=category_name,
                 color='coral', density=True)
        ax1.axvline(0, color='gray', linestyle='--', linewidth=2,
                    label=f'Random Mean: {results["random_mean_snr"]:.3f}')
        ax1.axvline(results['category_mean_snr'], color='coral', linestyle='--', linewidth=2,
                    label=f'{category_name} Mean: {results["category_mean_snr"]:.2f}σ')
        ax1.set_xlabel('SNR (standard deviations from random)', fontsize=11)
        ax1.set_ylabel('Density', fontsize=11)
        ax1.set_title('SNR-Normalized Similarities', fontsize=13, fontweight='bold')
        ax1.legend()
        ax1.grid(alpha=0.3)

        # Right: Combined box plot showing both raw and SNR
        ax2 = axes[1]
        bp = ax2.boxplot([results['random_sims_snr'], results['category_sims_snr']],
                         labels=['Random', category_name],
                         patch_artist=True,
                         medianprops=dict(color='red', linewidth=2),
                         showmeans=True,
                         meanprops=dict(marker='D', markerfacecolor='orange', markersize=8))
        bp['boxes'][0].set_facecolor('lightgray')
        bp['boxes'][1].set_facecolor('lightcoral')
        ax2.set_ylabel('SNR (std devs from random)', fontsize=11)
        ax2.set_title('SNR-Normalized Comparison', fontsize=13, fontweight='bold')
        ax2.axhline(0, color='red', linestyle=':', alpha=0.5, label='Random baseline')

        # Add text annotation with raw similarity info and sample sizes
        n_category = len(category_embeddings)
        n_random = len(random_embeddings)
        text_str = (f'Sample Sizes:\n'
                   f'Random: {n_random} samples\n'
                   f'{category_name}: {n_category} samples\n\n'
                   f'Raw Similarities:\n'
                   f'Random: {results["random_mean"]:.4f} ± {results["random_std"]:.4f}\n'
                   f'{category_name}: {results["category_mean_raw"]:.4f} ± {results["category_std_raw"]:.4f}')
        ax2.text(0.02, 0.98, text_str, transform=ax2.transAxes,
                fontsize=9, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        ax2.legend()
        ax2.grid(alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(f'{outfile}/{category_name.lower()}_snr_comparison.png', dpi=300, bbox_inches='tight')
        print(f"\nPlot saved in {outfile} as '{category_name.lower()}_snr_comparison.png'")
        plt.show()

    return results


def get_random_embeddings(model_name, layertype='last'):

    random.seed(42)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()

    sample = get_random_strings()
    all_embeddings = []

    if layertype=='last':
        for string_instance in sample:
            all_embeddings.append(get_sequence_embedding(string_instance, model, tokenizer))

    if layertype=='2-4':
        for string_instance in sample:
            all_embeddings.append(get_sequence_embedding_layer_range(string_instance, model, tokenizer, 2, 4))

    if layertype=='all':
        for string_instance in sample:
            all_embeddings.append(get_sequence_embedding_layer_range(string_instance, model, tokenizer, 0, 12))

    return np.stack(all_embeddings)

    #return all_embeddings


def get_category_embeddings(model_name, category, layertype='last'):

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()

    extract_function = EXTRACTORS[category]

    sample = extract_function()

    all_embeddings = []

    if layertype=='last':
        for string_instance in sample:
            all_embeddings.append(get_sequence_embedding(string_instance, model, tokenizer))

    if layertype=='2-4':
        for string_instance in sample:
            all_embeddings.append(get_sequence_embedding_layer_range(string_instance, model, tokenizer, 2, 4))

    if layertype=='all':
        for string_instance in sample:
            all_embeddings.append(get_sequence_embedding_layer_range(string_instance, model, tokenizer, 0, 12))

    return np.stack(all_embeddings)

    #return all_embeddings



if __name__ == "__main__":
    set_all_seeds(42)

    random_embeddings = get_random_embeddings('globertisev02')
    category_embeddings = get_category_embeddings('globertisev02', 'translocation')
    compare_snr_similarities(category_embeddings, random_embeddings, category_name="translocation")

