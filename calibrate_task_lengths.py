"""
Script to generate samples for multiple tasks at different token counts.

This script initializes data generators for addition, multiplication, value assignment,
and string reversal tasks. It generates one sample per length and determines the
task-specific length parameters that correspond to target token counts:
600, 1000, 1250, 1500, 1750, 2000 tokens.

The results are saved to a CSV file for easy comparison across tasks.
"""

import sys
import os
import pandas as pd
import torch
from typing import Dict, List, Tuple
import json

sys.path.insert(0, ".")
sys.path.insert(0, "generators")

from generators.long_addition import LongAdditionGenerator
from generators.long_multiplication import LongMultiplicationGenerator
from generators.string_reversal import StringReversalGenerator
from generators.value_assignment import ValueAssignmentGenerator

# Import or initialize a tokenizer (assuming you have one available)
try:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B-Instruct")
except Exception as e:
    print(f"Warning: Could not load tokenizer: {e}")
    tokenizer = None


# Target token counts
TARGET_TOKEN_COUNTS = [600, 1000, 1250, 1500, 1750, 2000]

# Task configurations
TASK_CONFIGS = {
    "addition": {
        "generator_class": LongAdditionGenerator,
        "length_range": (1, 1000),
        "length_key": "length",
        "generator_params": {
            "use_instruction": True,
            "use_few_shot": True,
            "num_of_nums": (2, 2),
            "apply_chat_template": True,
            "generate_attn_labels": False,
        }
    },
    "multiplication": {
        "generator_class": LongMultiplicationGenerator,
        "length_range": (1, 200),
        "length_key": "length",
        "generator_params": {
            "use_instruction": True,
            "use_few_shot": True,
            "apply_chat_template": True,
            "generate_attn_labels": False,
        }
    },
    "string_reversal": {
        "generator_class": StringReversalGenerator,
        "length_range": (1, 1000),
        "length_key": "length",
        "generator_params": {
            "use_instruction": True,
            "use_few_shot": True,
            "apply_chat_template": True,
            "generate_attn_labels": False,
        }
    },
    "value_assignment": {
        "generator_class": ValueAssignmentGenerator,
        "length_range": (1, 1000),
        "length_key": "length",
        "generator_params": {
            "use_instruction": True,
            "use_few_shot": True,
            "apply_chat_template": True,
            "generate_attn_labels": False,
            "encoding_length": (100, 100)
        }
    }
}


def binary_search_length(task_name: str, target_tokens: int, tolerance: int = 50) -> int:
    """
    Binary search to find the task-specific length that corresponds to the target token count.
    
    Args:
        task_name: Name of the task (e.g., 'addition', 'multiplication')
        target_tokens: Target number of tokens
        tolerance: Acceptable deviation from target
        
    Returns:
        The length parameter that produces approximately target_tokens tokens
    """
    config = TASK_CONFIGS[task_name]
    generator_class = config["generator_class"]
    length_key = config["length_key"]
    length_range = config["length_range"]
    
    left, right = length_range[0], length_range[1]
    best_length = left
    best_token_count = 0
    
    print(f"  Binary search for {task_name} with target {target_tokens} tokens...")
    
    for _ in range(100):  # Maximum iterations to prevent infinite loops
        mid = (left + right) // 2
        
        try:
            # Create generator with this length
            gen_params = config["generator_params"].copy()
            gen_params[length_key] = (mid, mid)
            
            generator = generator_class(
                seed=42,
                tokenizer=tokenizer,
                **gen_params
            )
            
            # Generate a sample
            text, input_ids, target_ids, attn_labels = generator.generate_sample()
            token_count = len(input_ids)
            
            # Track best fit so far
            if abs(token_count - target_tokens) < abs(best_token_count - target_tokens):
                best_length = mid
                best_token_count = token_count
            
            # Adjust search range
            if token_count < target_tokens:
                left = mid + 1
            else:
                right = mid - 1
                
            print(f"    Length {mid}: {token_count} tokens (target: {target_tokens})")
            
        except Exception as e:
            print(f"    Error at length {mid}: {e}")
            right = mid - 1
        
        if left > right:
            break
    
    print(f"  Best fit: length {best_length} with {best_token_count} tokens")
    return best_length


def generate_sample_for_task(task_name: str, length: int, seed: int = 42) -> Dict:
    """
    Generate a single sample for a task at the specified length.
    
    Args:
        task_name: Name of the task
        length: Task-specific length parameter
        seed: Random seed for reproducibility
        
    Returns:
        Dictionary with sample information
    """
    config = TASK_CONFIGS[task_name]
    generator_class = config["generator_class"]
    length_key = config["length_key"]
    
    gen_params = config["generator_params"].copy()
    gen_params[length_key] = (length, length)
    
    try:
        generator = generator_class(
            seed=seed,
            tokenizer=tokenizer,
            **gen_params
        )
        
        text, input_ids, target_ids, attn_labels = generator.generate_sample()
        
        return {
            "task": task_name,
            "length_param": length,
            "token_count": len(input_ids),
            "text_sample": text[:200],  # First 200 chars for preview
            "success": True,
            "error": None
        }
    except Exception as e:
        return {
            "task": task_name,
            "length_param": length,
            "token_count": None,
            "text_sample": None,
            "success": False,
            "error": str(e)
        }


def main():
    """Main experiment function."""
    print("=" * 80)
    print("Task Length Calibration Experiment")
    print("=" * 80)
    
    if tokenizer is None:
        print("ERROR: Tokenizer not available. Please ensure transformers and model are properly installed.")
        return
    
    results = []
    
    # For each task
    for task_name in TASK_CONFIGS.keys():
        print(f"\n{'=' * 80}")
        print(f"Processing Task: {task_name.upper()}")
        print(f"{'=' * 80}")
        
        task_results = {
            "task": task_name,
            "calibration_results": {}
        }
        
        # For each target token count
        for target_tokens in TARGET_TOKEN_COUNTS:
            print(f"\nFinding length for {target_tokens} tokens...")
            
            # Binary search for the right length
            best_length = binary_search_length(task_name, target_tokens)
            
            # Generate a sample at this length to confirm
            sample_info = generate_sample_for_task(task_name, best_length)
            
            task_results["calibration_results"][target_tokens] = {
                "length_param": best_length,
                "actual_tokens": sample_info["token_count"],
                "sample_preview": sample_info["text_sample"],
                "success": sample_info["success"]
            }
            
            results.append({
                "task": task_name,
                "target_tokens": target_tokens,
                "length_param": best_length,
                "actual_tokens": sample_info["token_count"],
                "sample_preview": sample_info["text_sample"],
            })
            
            print(f"✓ Task: {task_name}, Target: {target_tokens}, Length param: {best_length}, Actual tokens: {sample_info['token_count']}")
    
    # Save results to CSV
    df = pd.DataFrame(results)
    csv_path = "task_length_calibration_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n{'=' * 80}")
    print(f"Results saved to {csv_path}")
    print(f"{'=' * 80}")
    
    # Print summary table
    print("\n" + "=" * 80)
    print("SUMMARY TABLE")
    print("=" * 80)
    print(df.to_string(index=False))
    
    # Print a configuration-friendly format
    print("\n" + "=" * 80)
    print("LENGTH PARAMETERS FOR EACH TASK (can be used in configs)")
    print("=" * 80)
    
    for task_name in TASK_CONFIGS.keys():
        task_data = df[df["task"] == task_name]
        print(f"\n{task_name.upper()}:")
        for _, row in task_data.iterrows():
            print(f"  {row['target_tokens']:4d} tokens → length_param={row['length_param']:3d} (actual: {row['actual_tokens']:4d} tokens)")
    
    # Save the configuration as JSON for easy reuse
    config_dict = {}
    for task_name in TASK_CONFIGS.keys():
        task_data = df[df["task"] == task_name]
        config_dict[task_name] = {
            int(row['target_tokens']): int(row['length_param'])
            for _, row in task_data.iterrows()
        }
    
    json_path = "task_length_calibration_config.json"
    with open(json_path, 'w') as f:
        json.dump(config_dict, f, indent=2)
    print(f"\nConfiguration saved to {json_path}")


if __name__ == "__main__":
    main()
