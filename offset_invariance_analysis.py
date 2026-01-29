#!/usr/bin/env python3
"""
Offset Invariance Analysis Script
Analyzes attention offset distributions across all heads and query positions
to understand scattering vs. diffusion in ID vs. OOD settings.
"""

import sys
import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
import itertools
import pandas as pd
from collections import defaultdict
import pickle
import argparse

# Add tqdm for progress bars
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = "."
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
    sys.path.insert(0, os.path.join(PROJECT_ROOT, "generators"))

from generators import *

# Set up matplotlib for non-interactive
plt.switch_backend('Agg')

def load_model_instance(model_name, weights_path=None, state_dict_path=None, device="cuda"):
    print(f"Loading Model: {model_name} on {device}")
    config = AutoConfig.from_pretrained(model_name)
    config.output_attentions = True

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        config=config,
        torch_dtype=torch.bfloat16,
        device_map=device
    )

    if weights_path and os.path.exists(weights_path):
        print(f"Loading base weights from {weights_path}")
        state_dict = torch.load(weights_path, map_location="cpu")
        model.load_state_dict(state_dict, strict=False)

    if state_dict_path and os.path.exists(state_dict_path):
        print(f"Loading finetuned weights from {state_dict_path}")
        ft_state_dict = torch.load(state_dict_path, map_location="cpu")
        model.load_state_dict(ft_state_dict, strict=False)

    model.eval()
    return model

def get_generator(gen_name, length_range, seed):
    params = {
        "seed": seed,
        "length": length_range,
    }

    if gen_name == "LongAddition" or gen_name == "LongAdditionGenerator":
        params.update({
            "use_instruction": True,
            "use_few_shot": True,
            "num_of_nums": (2, 2),
            "apply_chat_template": True,
            "generate_attn_labels": False
        })
    elif gen_name == "StringReversal" or gen_name == "StringReversalGenerator":
        params.update({
            "apply_chat_template": True
        })

    gen_class = globals().get(gen_name)
    if not gen_class:
        gen_class = globals().get(f"{gen_name}Generator")

    if not gen_class:
        raise ValueError(f"Generator {gen_name} not found.")

    return gen_class(tokenizer=tokenizer, **params)

def compute_offset_distribution(attn_matrix):
    seq_len = attn_matrix.shape[0]
    offsets = []
    for i in range(seq_len):
        for j in range(seq_len):
            if i != j:  # Exclude self-attention
                offset = j - i
                weight = attn_matrix[i, j].item()
                offsets.append((i, offset, weight))  # Include query position
    return offsets

def compute_entropy(weights):
    weights = np.array(weights)
    weights = weights[weights > 0]  # Remove zeros
    if len(weights) == 0:
        return 0
    weights = weights / weights.sum()
    return -np.sum(weights * np.log(weights + 1e-9))

def main(args):
    # Set devices
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_devices

    DEVICE_1 = "cuda:0"
    DEVICE_2 = "cuda:1"

    print(f"Using Devices: {DEVICE_1} and {DEVICE_2}")

    # Global variables
    MODEL_NAME = args.model_name
    BASE_WEIGHTS_PATH = args.base_weights
    FINETUNED_CHECKPOINT_PATH = args.finetuned_weights
    GENERATOR_NAME = args.generator_name
    OUTPUT_DIR = args.output_dir

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Initialize Tokenizer
    global tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load Original Model
    print("--- Loading Original Model ---")
    original_model = load_model_instance(MODEL_NAME, weights_path=BASE_WEIGHTS_PATH, device=DEVICE_1)

    # Load Finetuned Model
    print("\n--- Loading Finetuned Model ---")
    finetuned_model = load_model_instance(MODEL_NAME, weights_path=BASE_WEIGHTS_PATH, state_dict_path=FINETUNED_CHECKPOINT_PATH, device=DEVICE_2)

    # Define sample collection parameters
    ID_LENGTHS = list(range(1, 11))  # 1 to 10
    OOD_BUCKETS = list(range(20, 501, 50))  # 20, 40, ..., 200
    NUM_ID_SAMPLES = 50  # Total samples for ID, distributed across lengths
    NUM_OOD_SAMPLES_PER_BUCKET = 1

    # Storage for results
    offset_data = defaultdict(list)  # key: (layer, head, query_position), value: list of dicts

    print("Collecting samples for offset invariance analysis...")


    # Collect ID samples
    id_samples = []
    for length in tqdm(ID_LENGTHS, desc="Collecting ID samples (by length)"):
        gen = get_generator(GENERATOR_NAME, (length, length), seed=42)
        samples = list(itertools.islice(gen.generate_samples(), NUM_ID_SAMPLES // len(ID_LENGTHS)))
        for sample in samples:
            dataset = gen.generate_dataset([sample])
            input_ids = dataset[0]['input_ids'].unsqueeze(0)
            id_samples.append((length, input_ids))

    print(f"Collected {len(id_samples)} ID samples")

    # Collect OOD samples
    ood_samples = []
    for bucket_start in tqdm(OOD_BUCKETS, desc="Collecting OOD samples (by bucket)"):
        bucket_end = bucket_start + 19  # e.g., 20-39, 40-59, etc.
        gen = get_generator(GENERATOR_NAME, (bucket_start, bucket_end), seed=999)
        samples = list(itertools.islice(gen.generate_samples(), NUM_OOD_SAMPLES_PER_BUCKET))
        for sample in samples:
            dataset = gen.generate_dataset([sample])
            input_ids = dataset[0]['input_ids'].unsqueeze(0)
            length = input_ids.shape[1]
            ood_samples.append((length, input_ids))

    print(f"Collected {len(ood_samples)} OOD samples")

    # Process all samples
    num_layers = original_model.config.num_hidden_layers
    num_heads = original_model.config.num_attention_heads


    for model_name, model in [("original", original_model), ("finetuned", finetuned_model)]:
        print(f"Processing {model_name} model...")

        for sample_type, samples in [("ID", id_samples), ("OOD", ood_samples)]:
            desc = f"{model_name} - {sample_type} samples"
            for sample_idx, (length, input_ids) in enumerate(tqdm(samples, desc=desc)):
                # if sample_idx % 50 == 0:
                #     print(f"  Processing {sample_type} sample {sample_idx}/{len(samples)} (length {length})")

                with torch.no_grad():
                    outputs = model(input_ids.to(model.device))

                for layer_idx in range(num_layers):
                    attn_layer = outputs.attentions[layer_idx][0].float().cpu()

                    for head_idx in range(num_heads):
                        attn_head = attn_layer[head_idx]
                        offsets = compute_offset_distribution(attn_head)

                        for query_pos, offset, weight in offsets:
                            offset_data[(layer_idx, head_idx, query_pos)].append({
                                'model': model_name,
                                'sample_type': sample_type,
                                'length': length,
                                'offset': offset,
                                'weight': weight
                            })

                del outputs
                torch.cuda.empty_cache()

    print("Computing drift and entropy metrics...")

    # Compute metrics for each head and query position
    head_metrics = []

    for (layer_idx, head_idx, query_pos), data in offset_data.items():
        df = pd.DataFrame(data)

        # Compute offset distributions
        id_data = df[df['sample_type'] == 'ID']
        ood_data = df[df['sample_type'] == 'OOD']

        # Group by offset and compute mean weights
        id_offset_means = id_data.groupby('offset')['weight'].mean()
        ood_offset_means = ood_data.groupby('offset')['weight'].mean()

        # Compute drift (difference in offset distributions)
        common_offsets = set(id_offset_means.index) & set(ood_offset_means.index)
        drift = sum(abs(id_offset_means.loc[offset] - ood_offset_means.loc[offset]) for offset in common_offsets)

        # Compute entropy delta
        id_entropy = compute_entropy(id_data['weight'])
        ood_entropy = compute_entropy(ood_data['weight'])
        entropy_delta = ood_entropy - id_entropy

        head_metrics.append({
            'layer': layer_idx,
            'head': head_idx,
            'query_position': query_pos,
            'drift': drift,
            'entropy_delta': entropy_delta,
            'id_entropy': id_entropy,
            'ood_entropy': ood_entropy
        })

    metrics_df = pd.DataFrame(head_metrics)

    # Save data
    print("Saving data...")
    metrics_df.to_csv(os.path.join(OUTPUT_DIR, 'offset_invariance_metrics.csv'), index=False)

    # Save raw offset data (this will be large)
    with open(os.path.join(OUTPUT_DIR, 'offset_data.pkl'), 'wb') as f:
        pickle.dump(dict(offset_data), f)

    print("Generating visualizations...")

    # Plot drift vs entropy delta
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Scatter plot of drift vs entropy delta
    scatter = axes[0].scatter(metrics_df['drift'], metrics_df['entropy_delta'],
                             c=metrics_df['layer'], cmap='viridis', alpha=0.7, s=1)
    axes[0].set_xlabel('Offset Distribution Drift')
    axes[0].set_ylabel('Entropy Delta (OOD - ID)')
    axes[0].set_title('Drift vs Entropy Delta Across All Heads and Query Positions')
    axes[0].grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=axes[0], label='Layer')

    # Heatmap of entropy delta by layer and head (averaged over query positions)
    entropy_pivot = metrics_df.groupby(['layer', 'head'])['entropy_delta'].mean().unstack()
    sns.heatmap(entropy_pivot, ax=axes[1], cmap='coolwarm', center=0)
    axes[1].set_title('Mean Entropy Delta by Layer and Head')
    axes[1].set_xlabel('Head')
    axes[1].set_ylabel('Layer')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'drift_entropy_scatter.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Plot drift by layer and head (averaged)
    fig, ax = plt.subplots(figsize=(12, 8))
    drift_pivot = metrics_df.groupby(['layer', 'head'])['drift'].mean().unstack()
    sns.heatmap(drift_pivot, ax=ax, cmap='Reds')
    ax.set_title('Mean Offset Distribution Drift by Layer and Head')
    ax.set_xlabel('Head')
    ax.set_ylabel('Layer')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'drift_heatmap.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Plot distribution of drift and entropy delta
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    axes[0].hist(metrics_df['drift'], bins=50, alpha=0.7, color='blue', edgecolor='black')
    axes[0].set_xlabel('Drift')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Distribution of Drift Values')
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(metrics_df['entropy_delta'], bins=50, alpha=0.7, color='red', edgecolor='black')
    axes[1].set_xlabel('Entropy Delta')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Distribution of Entropy Delta Values')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'distributions.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Summary statistics
    with open(os.path.join(OUTPUT_DIR, 'summary_stats.txt'), 'w') as f:
        f.write("Summary Statistics:\n")
        f.write("-" * 50 + "\n")
        f.write(f"{'Metric':<20} {'Mean':<10} {'Std':<10} {'Min':<10} {'Max':<10}\n")
        f.write("-" * 50 + "\n")
        for col in ['drift', 'entropy_delta', 'id_entropy', 'ood_entropy']:
            f.write(f"{col:<20} {metrics_df[col].mean():<10.4f} {metrics_df[col].std():<10.4f} {metrics_df[col].min():<10.4f} {metrics_df[col].max():<10.4f}\n")

        f.write("\nTop 10 by Drift:\n")
        top_drift = metrics_df.nlargest(10, 'drift')
        f.write(top_drift[['layer', 'head', 'query_position', 'drift', 'entropy_delta']].to_string(index=False))

        f.write("\n\nTop 10 by Entropy Delta:\n")
        top_entropy = metrics_df.nlargest(10, 'entropy_delta')
        f.write(top_entropy[['layer', 'head', 'query_position', 'drift', 'entropy_delta']].to_string(index=False))

    print(f"Analysis complete! Results saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Offset Invariance Analysis')
    parser.add_argument('--model_name', default='meta-llama/Llama-3.2-1B-Instruct', help='Base model name')
    parser.add_argument('--base_weights', default='/nlp/projekty/aver/xspiege1/algorithmic_reasoning/evaluate/checkpoints/llama_instruct_string_reversal_finetuned_OOD_early.weights', help='Path to base weights')
    parser.add_argument('--finetuned_weights', default='/nlp/projekty/aver/xspiege1/algorithmic_reasoning/algo_keyquery_63_64_finetuning_results_20260126_213244/hydra_logs/finetuning/llama_instruct_string_reversal_finetuned_OOD_early_range600_1000/model_StringReversalGenerator_finetuned.pt', help='Path to finetuned weights')
    parser.add_argument('--generator_name', default='StringReversalGenerator', help='Generator name')
    parser.add_argument('--gpu_devices', default='3,4', help='GPU devices to use')
    parser.add_argument('--output_dir', default='./offset_invariance_results', help='Output directory')

    args = parser.parse_args()
    main(args)