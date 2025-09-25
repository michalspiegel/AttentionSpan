import datasets
from transformers import AutoTokenizer
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
import argparse

def analyze_squad_lengths(model_name, split="train"):
    """
    Analyzes the distribution of context lengths in the SQuAD dataset.
    """
    print(f"Loading tokenizer for {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    print(f"Loading SQuAD dataset ({split} split)...")
    # Load the full dataset, not streaming, to get all lengths
    squad_dataset = datasets.load_dataset("squad", split=split)

    context_lengths = []
    print("Tokenizing contexts and calculating lengths...")
    for example in tqdm(squad_dataset):
        context = example['context']
        tokenized_context = tokenizer.encode(context)
        context_lengths.append(len(tokenized_context))

    lengths_array = np.array(context_lengths)

    # --- Analysis ---
    print("\n--- SQuAD Context Length Statistics ---")
    print(f"Split: {split}")
    print(f"Number of samples: {len(lengths_array)}")
    print(f"Min length: {lengths_array.min()}")
    print(f"Max length: {lengths_array.max()}")
    print(f"Mean length: {lengths_array.mean():.2f}")
    print(f"Median length: {np.median(lengths_array)}")
    
    percentiles_to_calc = [5, 10, 15, 30, 40, 50, 75, 80, 90, 95, 99]
    percentile_values = np.percentile(lengths_array, percentiles_to_calc)
    
    for p, v in zip(percentiles_to_calc, percentile_values):
        print(f"{p}th percentile: {v:.0f}")

    # --- Visualization ---
    plt.figure(figsize=(12, 7))
    plt.hist(lengths_array, bins=100, alpha=0.75, color='skyblue', edgecolor='black')
    plt.title(f'Distribution of SQuAD Context Lengths ({split} split)', fontsize=16)
    plt.xlabel('Context Length (number of tokens)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.grid(True, which="both", ls="--", c='gray', alpha=0.5)
    
    # Add vertical lines for key percentiles
    p80_val = np.percentile(lengths_array, 80)
    p95_val = np.percentile(lengths_array, 95)
    plt.axvline(p80_val, color='orange', linestyle='--', label=f'80th Percentile (~{p80_val:.0f} tokens)')
    plt.axvline(p95_val, color='red', linestyle='--', label=f'95th Percentile (~{p95_val:.0f} tokens)')
    
    plt.legend()
    plot_path = "squad_context_length_distribution.png"
    plt.savefig(plot_path)
    print(f"\nSaved distribution plot to '{plot_path}'")
    plt.close()

    # --- Recommendation for Train/Test Split ---
    print("\n--- Recommendation for Length Extrapolation Split ---")
    print("The vast majority of contexts are relatively short. For example:")
    print(f"- 80% of contexts are shorter than ~{p80_val:.0f} tokens.")
    print(f"- 95% of contexts are shorter than ~{p95_val:.0f} tokens.")
    print("\nTo test for length extrapolation, you could create a custom train/test split:")
    print(f"1.  **Training Set**: Use samples where the context length is LESS than a certain threshold, for example, the 80th percentile (~{p80_val:.0f} tokens).")
    print(f"2.  **Test Set (for extrapolation)**: Use samples where the context length is GREATER than that threshold.")
    print("\nThis would allow you to train the model on shorter sequences and then evaluate its ability to generalize to longer sequences it has not seen during training.")
    print("You would need to modify the data loading logic to filter the dataset based on context length to implement this split.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze SQuAD context length distribution.")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2-0.5B-Instruct", help="Hugging Face model name for the tokenizer.")
    parser.add_argument("--split", type=str, default="train", help="Dataset split to analyze ('train' or 'validation').")
    
    args = parser.parse_args()
    analyze_squad_lengths(args.model_name, args.split)
