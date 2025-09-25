import torch
import torch.nn as nn
import transformer_lens
import transformer_lens.utils as utils
from transformer_lens.hook_points import HookPoint
from transformer_lens import HookedTransformer
import einops
from fancy_einsum import einsum
import tqdm.auto as tqdm
import plotly.express as px
import numpy as np
from jaxtyping import Float
from functools import partial
import sys
import itertools
import random
from collections import defaultdict
import pandas as pd
import argparse

# Add paths to import generators
sys.path.insert(0, "..")
sys.path.insert(0, "../generators")

from generators.long_addition import LongAdditionGenerator

# --- Model and Data ---

def load_model(model_weights_path):
    """Loads the HookedTransformer model."""
    config = transformer_lens.loading.get_pretrained_model_config("meta-llama/Llama-3.2-1B-Instruct")
    model = transformer_lens.HookedTransformer(config)
    model.load_and_process_state_dict(torch.load(model_weights_path, weights_only=True))
    return model

def get_data_generator(tokenizer, use_few_shot, use_instruction, apply_chat_template, num_of_nums, length, seed=0):
    """Returns a data generator for the long addition task."""
    return LongAdditionGenerator(
        tokenizer=tokenizer,
        seed=seed,
        use_few_shot=use_few_shot,
        use_instruction=use_instruction,
        apply_chat_template=apply_chat_template,
        num_of_nums=num_of_nums,
        length=length
    )

# --- Core Logic ---

def compute_scores(logits, input, target, tokenizer=None, output=True):
    """Computes cross-entropy loss, accuracy, and optionally decodes high-accuracy predictions."""
    ignore_index = -100
    # Ensure target is long type
    target = target.long()
    loss = torch.nn.functional.cross_entropy(
        logits.view(-1, logits.size(-1)),
        target.view(-1),
        ignore_index=ignore_index
    )
    predictions = torch.argmax(logits, dim=-1)
    correct = (predictions == target) & (target != ignore_index)
    accuracy = correct.sum().item() / (target != ignore_index).sum().item()
    if output:
        print(f"Loss: {loss.item():.4f}, Accuracy: {accuracy:.2%}")
        # If a tokenizer is provided, decode and print the first sample
        if tokenizer:
            # Get the first sample from the batch
            target_sample = target[0]
            pred_sample = predictions[0]
            
            # Find the tokens that are part of the answer
            answer_mask = target_sample != ignore_index
            # Ensure there's something to decode
            if answer_mask.any():
                answer_tokens_target = target_sample[answer_mask]
                answer_tokens_pred = pred_sample[answer_mask]

                # Find where the answer starts to define the context
                answer_start_index = torch.where(answer_mask)[0][0]
                answer_len = len(answer_tokens_target)  
                # Define context as 2x the answer length before the answer starts
                context_len = 2 * answer_len + 4
                context_start_index = max(0, answer_start_index - context_len)
                print(target_sample.shape, answer_start_index, answer_len, context_start_index)
                # Get the tokens for the problem part of the prompt
                problem_tokens = input[0][context_start_index:answer_start_index]

                # Decode all parts
                decoded_problem = tokenizer.decode(problem_tokens)
                decoded_target_answer = tokenizer.decode(answer_tokens_target)
                decoded_pred_answer = tokenizer.decode(answer_tokens_pred)

                print("--- Sample Decoded ---")
                print(f"{decoded_problem[:answer_len]}")
                print(f"{decoded_problem[answer_len:-15]}")
                print(f"Target:\n{decoded_target_answer}'")
                print(f"Prediction:\n{decoded_pred_answer}'")
                print("----------------------")

    return loss, accuracy



def zero_ablate_multiple_heads_hook(
    z: Float[torch.Tensor, "batch pos head_index d_head"],
    hook: HookPoint,
    heads_to_ablate: dict[int, list[int]]
) -> Float[torch.Tensor, "batch pos head_index d_head"]:
    """Zeros out the output of specified attention heads."""
    layer = int(hook.name.split(".")[1])
    if layer in heads_to_ablate:
        heads_in_this_layer = heads_to_ablate[layer]
        z[:, :, heads_in_this_layer, :] = 0.0
    return z

def find_important_heads(model, data_generator, num_samples, num_trials, n_random_heads_to_ablate, device):
    """Runs an ablation study to find important heads."""
    print("--- Starting Ablation Study to Find Important Heads ---")
    
    samples = list(itertools.islice(data_generator.generate_samples(), num_samples))
    input_ids_list = [s[1] for s in samples]
    target_ids_list = [s[2] for s in samples]

    all_heads = [(l, h) for l in range(model.cfg.n_layers) for h in range(model.cfg.n_heads)]
    head_sampling_pool = all_heads
    
    head_importance_scores = defaultdict(float)

    for idx in range(len(samples)):
        print(f"\n--- Processing Sample {idx+1}/{len(samples)} ---")
        input_sample = input_ids_list[idx].to(device)
        target_sample = target_ids_list[idx].to(device)

        model.reset_hooks()
        baseline_logits = model(input_sample)
        _, baseline_acc = compute_scores(baseline_logits, input_sample, target_sample, output=False)
        print(f"Baseline Accuracy: {baseline_acc:.2%}")

        hook_name = "hook_z"
        is_z_hook = lambda name: name.endswith(hook_name)

        for _ in tqdm.tqdm(range(num_trials), desc="Ablation Trials"):
            randomly_ablated_heads = random.sample(head_sampling_pool, n_random_heads_to_ablate)
            
            current_heads_to_ablate = defaultdict(list)
            for layer, head in randomly_ablated_heads:
                current_heads_to_ablate[layer].append(head)

            ablation_hook = partial(zero_ablate_multiple_heads_hook, heads_to_ablate=current_heads_to_ablate)
            
            ablated_logits = model.run_with_hooks(
                input_sample,
                return_type="logits",
                fwd_hooks=[(is_z_hook, ablation_hook)]
            )
            
            _, acc = compute_scores(ablated_logits, input_sample, target_sample, output=False)
            accuracy_drop = baseline_acc - acc

            for head in randomly_ablated_heads:
                head_importance_scores[head] += accuracy_drop
            
            del ablated_logits
            torch.cuda.empty_cache()

    num_samples_per_head = (num_trials * n_random_heads_to_ablate) / len(head_sampling_pool)
    average_head_importance = {head: score / (num_samples_per_head * len(samples)) for head, score in head_importance_scores.items()}
    
    sorted_important_heads = sorted(average_head_importance.items(), key=lambda item: item[1], reverse=True)
    
    # Filter out heads with 0 importance
    sorted_important_heads = [(head, score) for head, score in sorted_important_heads if score > 0]

    print("\n--- Top 20 Most Significant Heads (with non-zero importance) ---")
    for head, avg_drop in sorted_important_heads[:20]:
        print(f"Layer {head[0]}, Head {head[1]}: Average Accuracy Drop = {avg_drop:.4f}")
        
    return sorted_important_heads

# --- Intervention Network ---
"""
class AttentionIntervention(nn.Module):
    def __init__(self, seq_len):
        super().__init__()
        self.seq_len = seq_len

        self.mlp = nn.Sequential(
            nn.Linear(seq_len*seq_len, 5), 
            nn.ReLU(),
            nn.Linear(5, seq_len*seq_len)
        )
        # Initialize the final layer's weights and bias to zero.
        with torch.no_grad():
            # Default nn.Linear init std is ~sqrt(1/fan_in). For fan_in=128, std~0.08.
            # We use a much smaller std to keep the initial adjustment minimal.
            small_init_std = 1e-10
            self.mlp[-1].weight.normal_(mean=0.0, std=small_init_std)
            self.mlp[-1].bias.normal_(mean=0.0, std=small_init_std)


    def forward(self, attention_scores):
        # attention_scores: [batch, seq_len, seq_len]
        batch_size = attention_scores.shape[0]
        
        # 1. Flatten the input matrix
        flat_scores = attention_scores.view(batch_size, -1)
        
        # 2. Process through the MLP
        flat_adjustment = self.mlp(flat_scores)
        
        # 3. Reshape the output adjustment
        adjustment = flat_adjustment.view(batch_size, self.seq_len, self.seq_len)
        
        # The intervention is a simple additive adjustment.
        return attention_scores + adjustment
"""

class AttentionIntervention(nn.Module):
    def __init__(self, seq_len):
        super().__init__()
        
        # Create a learnable bias matrix of size (seq_len, seq_len)
        self.attention_bias = nn.Parameter(torch.empty(seq_len, seq_len))
        
        # Initialize the bias to very small random values.
        with torch.no_grad():
            small_init_std = 1e-5 
            self.attention_bias.normal_(mean=0.0, std=small_init_std)

    def forward(self, attention_scores):
        # attention_scores: [batch, seq_len, seq_len]
        # Add the learnable bias. It will be broadcast across the batch dimension.
        return attention_scores + self.attention_bias


class MultiHeadIntervention(nn.Module):
    """Container for multiple AttentionIntervention networks."""
    def __init__(self, heads_to_intervene: list[tuple[int, int]], seq_len: int):
        super().__init__()
        self.heads_to_intervene = heads_to_intervene
        self.interventions = nn.ModuleDict()
        for layer, head in heads_to_intervene:
            self.interventions[f"L{layer}H{head}"] = AttentionIntervention(seq_len)

    def get_intervention_hook(self):
        def intervention_hook(
            attn_scores: Float[torch.Tensor, "batch n_heads seq_len seq_len"],
            hook: HookPoint
        ) -> Float[torch.Tensor, "batch n_heads seq_len seq_len"]:
            layer = int(hook.name.split(".")[1])
            # Clone the tensor to avoid in-place modification errors
            modified_attn_scores = attn_scores.clone()
            
            for head_idx in range(attn_scores.shape[1]):
                if (layer, head_idx) in self.heads_to_intervene:
                    intervention_net = self.interventions[f"L{layer}H{head_idx}"]
                    # Apply intervention on the cloned tensor
                    modified_attn_scores[:, head_idx, :, :] = intervention_net(attn_scores[:, head_idx, :, :])
            return modified_attn_scores
        
        return intervention_hook

    def get_fwd_hooks(self):
        is_attn_scores_hook = lambda name: name.endswith("hook_pattern")
        return [(is_attn_scores_hook, self.get_intervention_hook())]

# --- Main Execution ---

def main(args):
    # Check for available GPUs for DataParallel
    if not torch.cuda.is_available() or torch.cuda.device_count() <= 1:
        print("Multi-GPU training requires at least 2 GPUs. Falling back to single device.")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        device_ids = None
        use_data_parallel = False
    else:
        # Use all available GPUs
        device_ids = list(range(torch.cuda.device_count()))
        device = f"cuda:{device_ids[0]}" # Primary device
        use_data_parallel = True
        print(f"Using {len(device_ids)} GPUs for DataParallel: {device_ids}")

    # 1. Load Model
    model = load_model(args.model_weights)
    # The base model does not need to be parallelized, it just needs to be on the primary device
    model.to(device)
    
    """    
    # 2. Find Important Heads
    ablation_data_gen = get_data_generator(
        model.tokenizer, True, True, True, (2, 2), (1, 4)
    )
    
    sorted_heads = find_important_heads(
        model, ablation_data_gen, args.ablation_samples, args.ablation_trials, 400  , device
    )
    important_heads = [head for head, score in sorted_heads[:args.n_heads_to_intervene]]
    print(f"\nIdentified Top {len(important_heads)} Heads for Intervention: {important_heads}")
    """
    important_heads = [(0, 0), (0, 1), (0, 3), (0, 5), (0, 6), (0, 8), (0, 9), (0, 10), (0, 11), (0, 14), (0, 22), (0, 23), (0, 24), (0, 26), (0, 28), (0, 29), (1, 8), (1, 16), (1, 17), (1, 18), (1, 19), (1, 20), (1, 22), (1, 23), (1, 24), (1, 25), (2, 0), (2, 3), (2, 5), (2, 6), (2, 10), (2, 11), (2, 16), (2, 20), (2, 24), (2, 26), (2, 27), (2, 28), (2, 30), (2, 31), (3, 0), (3, 4), (3, 7), (3, 8), (3, 11), (3, 13), (3, 17), (3, 18), (3, 19), (3, 22), (3, 24), (3, 27), (3, 28), (3, 31), (4, 0), (4, 1), (4, 3), (4, 4), (4, 6), (4, 7), (4, 8), (4, 12), (4, 13), (4, 16), (4, 22), (4, 24), (4, 26), (4, 27), (4, 30), (5, 2), (5, 3), (5, 5), (5, 7), (5, 9), (5, 10), (5, 11), (5, 12), (5, 14), (5, 15), (5, 18), (5, 20), (5, 22), (5, 23), (5, 24), (5, 26), (5, 28), (5, 29), (5, 31), (6, 0), (6, 1), (6, 2), (6, 3), (6, 9), (6, 11), (6, 12), (6, 13), (6, 15), (6, 16), (6, 18), (6, 20), (6, 21), (6, 23), (6, 26), (7, 2), (7, 3), (7, 5), (7, 6), (7, 7), (7, 14), (7, 15), (7, 16), (7, 17), (7, 20), (7, 21), (7, 22), (7, 25), (7, 26), (7, 28), (7, 30), (8, 0), (8, 1), (8, 2), (8, 5), (8, 6), (8, 8), (8, 15), (8, 17), (8, 18), (8, 22), (8, 26), (8, 29), (9, 5), (9, 7), (9, 8), (9, 12), (9, 21), (9, 23), (9, 25), (9, 26), (9, 27), (9, 28), (9, 30), (10, 1), (10, 9), (10, 11), (10, 12), (10, 14), (10, 17), (10, 19), (10, 21), (10, 23), (10, 24), (10, 25), (10, 28), (11, 2), (11, 4), (11, 5), (11, 6), (11, 10), (11, 11), (11, 13), (11, 14), (11, 15), (11, 19), (11, 29), (11, 30), (12, 0), (12, 1), (12, 3), (12, 6), (12, 10), (12, 13), (12, 19), (12, 22), (12, 27), (12, 28), (13, 4), (13, 5), (13, 6), (13, 8), (13, 16), (13, 21), (13, 24), (13, 27), (14, 0), (14, 10), (14, 11), (14, 20), (14, 24), (14, 31), (15, 10)]
    all_heads = [(l, h) for l in range(model.cfg.n_layers) for h in range(model.cfg.n_heads)]
    important_heads_set = set(important_heads)
    PERMANENTLY_ABLATE_HEADS = [h for h in all_heads if h not in important_heads_set]
    print(f"\nIdentified Top {len(important_heads)} Heads for Intervention: {important_heads}")
    important_heads = all_heads
    PERMANENTLY_ABLATE_HEADS = []
    # 3. Setup for OOD Training
    ood_data_generator = get_data_generator(
        model.tokenizer, True, True, True, (2, 2), (args.ood_length, args.ood_length), seed=42
    )
    sample_text, sample_input_ids, _, _ = next(ood_data_generator.generate_samples())
    seq_len = sample_input_ids.shape[0]
    print(f"Tokenized sequence length for OOD data: {seq_len}")

    # 4. Instantiate and Train Intervention Model
    intervention_model = MultiHeadIntervention(heads_to_intervene=important_heads, seq_len=seq_len)
    
    # Wrap the intervention model for Data Parallelism if multiple GPUs are available
    if use_data_parallel:
        print(f"Wrapping intervention model in nn.DataParallel for GPUs: {device_ids}")
        intervention_model = nn.DataParallel(intervention_model, device_ids=device_ids)
    
    intervention_model.to(device)
    
    for param in model.parameters():
        param.requires_grad = False

    optimizer = torch.optim.Adam(intervention_model.parameters(), lr=args.lr)
    
    print("\n--- Starting Intervention Training on OOD Data ---")
    
    # Evaluate performance before intervention
    ood_samples = list(itertools.islice(ood_data_generator.generate_samples(), args.batch_size))
    ood_input_ids = torch.cat([s[1].unsqueeze(0) for s in ood_samples], dim=0).to(device)
    ood_target_ids = torch.cat([s[2].unsqueeze(0) for s in ood_samples], dim=0).to(device)
    
    print("\nPerformance on OOD data BEFORE intervention:")
    with torch.no_grad():
        base_logits = model(ood_input_ids)
        compute_scores(base_logits, ood_input_ids, ood_target_ids)

    # Add a baseline for ablating the "unimportant" heads
    print("\nPerformance on OOD data with only important heads:")
    heads_to_ablate_dict = defaultdict(list)
    for layer, head in PERMANENTLY_ABLATE_HEADS:
        heads_to_ablate_dict[layer].append(head)
    
    ablation_hook = partial(zero_ablate_multiple_heads_hook, heads_to_ablate=heads_to_ablate_dict)
    is_z_hook = lambda name: name.endswith("hook_z")
    
    with torch.no_grad():
        ablated_logits = model.run_with_hooks(
            ood_input_ids,
            fwd_hooks=[(is_z_hook, ablation_hook)]
        )
        compute_scores(ablated_logits, ood_input_ids, ood_target_ids)

    # Get hooks, accessing the underlying model if it's wrapped in DataParallel
    if use_data_parallel:
        fwd_hooks = intervention_model.module.get_fwd_hooks()
    else:
        fwd_hooks = intervention_model.get_fwd_hooks()

    print("\n--- Starting Intervention Training ---")
    training_data_generator = ood_data_generator.generate_samples()

    for i in tqdm.tqdm(range(args.training_steps), desc="Training Steps"):
        optimizer.zero_grad()
        
        # Get a fresh batch of OOD data for each step
        try:
            batch_samples = [next(training_data_generator) for _ in range(args.batch_size)]
        except StopIteration:
            print("Data generator exhausted. This shouldn't happen with an infinite generator.")
            break
            
        input_batch = torch.cat([s[1].unsqueeze(0) for s in batch_samples], dim=0).to(device)
        target_batch = torch.cat([s[2].unsqueeze(0) for s in batch_samples], dim=0).to(device)

        intervened_logits = model.run_with_hooks(input_batch, fwd_hooks=fwd_hooks)
        
        loss, acc = compute_scores(intervened_logits, input_batch, target_batch, tokenizer=model.tokenizer, output=False)
        if i % 10 == 0:
            print(f"Step {i}: Loss = {loss.item():.4f}, Accuracy = {acc:.2%}", flush=True)
            compute_scores(intervened_logits, input_batch, target_batch, tokenizer=model.tokenizer)

        loss.backward()
        optimizer.step()

    print("\n--- Training Finished ---")
    print("Performance on OOD data AFTER intervention:")
    with torch.no_grad():
        final_logits = model.run_with_hooks(ood_input_ids, fwd_hooks=fwd_hooks)
        compute_scores(final_logits, input_batch, ood_target_ids, tokenizer=model.tokenizer)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train an attention intervention network.")
    parser.add_argument("--model_weights", type=str, default="checkpoints/llama_instruct_addition_finetuned_hooked.weights", help="Path to the finetuned model weights.")
    parser.add_argument("--ablation_samples", type=int, default=5, help="Number of samples for the head ablation study.")
    parser.add_argument("--ablation_trials", type=int, default=200, help="Number of trials per sample for the head ablation study.")
    parser.add_argument("--n_heads_to_intervene", type=int, default=200, help="Number of top heads to intervene on.")
    parser.add_argument("--ood_length", type=int, default=600, help="Fixed sequence length for OOD training.")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for intervention training.")
    parser.add_argument("--training_steps", type=int, default=10000, help="Total number of training steps.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for the optimizer.")
    
    args = parser.parse_args()
    main(args)
