import datasets
from transformers import AutoTokenizer
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
import argparse
import re

def clean_html(html_string):
    """A simple function to remove HTML tags from a string."""
    if not html_string:
        return ""
    return re.sub(r'<[^>]+>', '', html_string)

def analyze_nq_lengths(model_name, split="validation"):
    """
    Analyzes the distribution of context lengths in the Natural Questions dataset.
    """
    print(f"Loading tokenizer for {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    print(f"Loading Natural Questions dataset ({split} split)...")
    # Load the full dataset to get accurate statistics
    nq_dataset = datasets.load_dataset("natural_questions", split=split)

    context_lengths = []
    print("Tokenizing document contexts and calculating lengths...")
    for example in tqdm(nq_dataset):
        # The document HTML is the context
        context = clean_html(example['document']['html'])
        tokenized_context = tokenizer.encode(context)
        context_lengths.append(len(tokenized_context))

    lengths_array = np.array(context_lengths)

    # --- Analysis ---
    print("\n--- Natural Questions Context Length Statistics ---")
    print(f"Split: {split}")
    print(f"Number of samples: {len(lengths_array)}")
    print(f"Min length: {lengths_array.min()}")
    print(f"Max length: {lengths_array.max()}")
    print(f"Mean length: {lengths_array.mean():.2f}")
    print(f"Median length: {np.median(lengths_array)}")
    
    percentiles_to_calc = [50, 75, 80, 90, 95, 99]
    percentile_values = np.percentile(lengths_array, percentiles_to_calc)
    
    for p, v in zip(percentiles_to_calc, percentile_values):
        print(f"{p}th percentile: {v:.0f}")

    # --- Visualization ---
    plt.figure(figsize=(12, 7))
    # Use a log scale for the y-axis to better see the distribution of rare long contexts
    plt.hist(lengths_array, bins=200, alpha=0.75, color='skyblue', edgecolor='black', log=True)
    plt.title(f'Distribution of Natural Questions Context Lengths ({split} split)', fontsize=16)
    plt.xlabel('Context Length (number of tokens)', fontsize=12)
    plt.ylabel('Frequency (log scale)', fontsize=12)
    plt.grid(True, which="both", ls="--", c='gray', alpha=0.5)
    
    p95_val = np.percentile(lengths_array, 95)
    plt.axvline(p95_val, color='red', linestyle='--', label=f'95th Percentile (~{p95_val:.0f} tokens)')
    
    plt.legend()
    plot_path = "nq_context_length_distribution.png"
    plt.savefig(plot_path)
    print(f"\nSaved distribution plot to '{plot_path}'")
    plt.close()

    # --- Comments on the distribution ---
    print("\n--- Notes on Natural Questions Lengths ---")
    print("The context lengths in Natural Questions are often much longer and more varied than in SQuAD.")
    print("The distribution has a very long tail, meaning there are documents that are extremely long.")
    print("Using a log scale on the plot's y-axis helps visualize the frequency of these rarer, longer contexts.")
    print("When setting a `max_length` for training or evaluation, be aware that a significant portion of the context might be truncated for many samples.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze Natural Questions context length distribution.")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2-0.5B-Instruct", help="Hugging Face model name for the tokenizer.")
    parser.add_argument("--split", type=str, default="validation", help="Dataset split to analyze ('train' or 'validation').")
    
    args = parser.parse_args()
    analyze_nq_lengths(args.model_name, args.split)
