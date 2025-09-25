import torch
import transformer_lens
from transformer_lens.hook_points import HookPoint
from jaxtyping import Float
import argparse
import sys
import itertools
from collections import defaultdict
from functools import partial
import numpy as np
import tqdm
import random

# Add paths to import generators
sys.path.insert(0, "..")
sys.path.insert(0, "../generators")

from generators.long_addition import LongAdditionGenerator

# --- Model and Data Loading ---

def load_model(model_weights_path, device):
    """Loads the HookedTransformer model and moves it to the specified device."""
    print("Loading model...")
    config = transformer_lens.loading.get_pretrained_model_config("meta-llama/Llama-3.2-1B-Instruct")
    model = transformer_lens.HookedTransformer(config)
    model.load_and_process_state_dict(torch.load(model_weights_path, map_location=device, weights_only=True))
    model.eval() # Set to evaluation mode
    return model

def get_data_generator(tokenizer, num_of_nums, length, seed=0):
    """Returns a data generator for the long addition task."""
    return LongAdditionGenerator(
        tokenizer=tokenizer,
        seed=seed,
        use_few_shot=True,
        use_instruction=True,
        apply_chat_template=True,
        num_of_nums=num_of_nums,
        length=length
    )

# --- Core Logic ---

def compute_accuracy(logits, target):
    """Computes accuracy, ignoring padding tokens."""
    ignore_index = -100
    target = target.long()
    predictions = torch.argmax(logits, dim=-1)
    correct = (predictions == target) & (target != ignore_index)
    accuracy = correct.sum().item() / (target != ignore_index).sum().item()
    return accuracy

def keep_only_specified_heads_hook(
    z: Float[torch.Tensor, "batch pos head_index d_head"],
    hook: HookPoint,
    heads_to_keep: dict[int, list[int]]
) -> Float[torch.Tensor, "batch pos head_index d_head"]:
    """
    Ablates all heads EXCEPT the ones specified in `heads_to_keep`.
    This is done by creating a mask for the heads to keep and applying it.
    """
    layer = int(hook.name.split(".")[1])
    
    # Create a boolean mask of shape [n_heads]
    mask = torch.zeros(z.shape[2], dtype=torch.bool, device=z.device)
    if layer in heads_to_keep:
        heads_in_this_layer = heads_to_keep[layer]
        mask[heads_in_this_layer] = True
        
    # Expand mask to match the shape of z for broadcasting
    # Shape: [1, 1, n_heads, 1]
    mask = mask.view(1, 1, -1, 1)
    
    # Apply the mask. Heads not in the keep set will be zeroed out.
    z = z * mask
    return z

def find_minimal_head_set_by_random_removal(model, eval_inputs, eval_targets, performance_threshold, device):
    """
    Performs a randomized iterative pruning to find a smaller set of heads
    that retains model performance above a given threshold.
    """
    # 1. Get baseline performance with all heads
    model.reset_hooks()
    with torch.no_grad():
        baseline_logits = model(eval_inputs)
    baseline_accuracy = compute_accuracy(baseline_logits, eval_targets)
    print(f"Baseline Accuracy (all heads): {baseline_accuracy:.2%}")
    
    target_accuracy = baseline_accuracy * performance_threshold
    print(f"Target Accuracy to maintain: {target_accuracy:.2%}")

    # 2. Setup for the search - start with all heads
    all_heads = [(l, h) for l in range(model.cfg.n_layers) for h in range(model.cfg.n_heads)]
    current_head_set = set(all_heads)
    
    # Create a shuffled list of heads to try removing
    heads_to_try_removing = list(all_heads)
    random.shuffle(heads_to_try_removing)

    hook_name = "hook_z"
    is_z_hook = lambda name: name.endswith(hook_name)

    pbar = tqdm.tqdm(total=len(heads_to_try_removing), desc="Pruning heads randomly")
    
    for head_to_remove in heads_to_try_removing:
        # If the head is not in the current set, it has already been removed (less likely in this setup but good practice).
        if head_to_remove not in current_head_set:
            pbar.update(1)
            continue

        # Create a temporary set without the candidate head
        temp_set = current_head_set - {head_to_remove}
        
        # Prepare the hook to keep all heads in the temporary set
        heads_to_keep_dict = defaultdict(list)
        for l, h in temp_set:
            heads_to_keep_dict[l].append(h)
        
        ablation_hook = partial(keep_only_specified_heads_hook, heads_to_keep=heads_to_keep_dict)
        
        # Evaluate with this temporary set
        with torch.no_grad():
            ablated_logits = model.run_with_hooks(
                eval_inputs,
                fwd_hooks=[(is_z_hook, ablation_hook)]
            )
        
        acc = compute_accuracy(ablated_logits, eval_targets)

        # 3. Decide whether to permanently remove the head
        if acc >= target_accuracy:
            # If performance is maintained, remove the head permanently
            current_head_set.remove(head_to_remove)
            pbar.set_description(f"Removed {head_to_remove}. Set size: {len(current_head_set)}. Acc: {acc:.2%}")
        else:
            # Otherwise, keep it
            pbar.set_description(f"Kept {head_to_remove}. Set size: {len(current_head_set)}. Acc: {acc:.2%}")
        
        pbar.update(1)

    pbar.close()
    
    # Final evaluation with the pruned set
    final_heads_dict = defaultdict(list)
    for l, h in current_head_set:
        final_heads_dict[l].append(h)
    final_hook = partial(keep_only_specified_heads_hook, heads_to_keep=final_heads_dict)
    with torch.no_grad():
        final_logits = model.run_with_hooks(eval_inputs, fwd_hooks=[(is_z_hook, final_hook)])
    final_accuracy = compute_accuracy(final_logits, eval_targets)

    print(f"\nSearch complete. Final accuracy with {len(current_head_set)} heads is {final_accuracy:.2%}")
    print(f"Minimal sufficient set of heads ({len(current_head_set)} total):")
    # Sort for readability
    sorted_minimal_set = sorted(list(current_head_set))
    print(sorted_minimal_set)
    
    return sorted_minimal_set

# --- Main Execution ---

def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 1. Load Model
    model = load_model(args.model_weights, device)

    # 2. Prepare a fixed evaluation dataset
    print(f"Preparing evaluation dataset with {args.eval_batch_size} samples...")
    eval_data_gen = get_data_generator(model.tokenizer, (2, 2), (args.length, args.length), seed=42)
    eval_samples = list(itertools.islice(eval_data_gen.generate_samples(), args.eval_batch_size))
    eval_inputs = torch.stack([s[1] for s in eval_samples]).to(device)
    eval_targets = torch.stack([s[2] for s in eval_samples]).to(device)
    print("Dataset ready.")

    # 3. Run the search
    find_minimal_head_set_by_random_removal(model, eval_inputs, eval_targets, args.performance_threshold, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find a minimal set of attention heads for a task via randomized removal.")
    parser.add_argument("--model_weights", type=str, required=True, help="Path to the finetuned model weights.")
    parser.add_argument("--length", type=int, default=10, help="Fixed sequence length for the addition task.")
    parser.add_argument("--eval_batch_size", type=int, default=64, help="Batch size for the evaluation dataset.")
    parser.add_argument("--performance_threshold", type=float, default=1, help="Accuracy threshold to reach (as a fraction of baseline).")
    
    args = parser.parse_args()
    main(args)
