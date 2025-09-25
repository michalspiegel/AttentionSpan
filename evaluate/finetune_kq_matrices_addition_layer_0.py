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
import matplotlib.pyplot as plt
import seaborn as sns
import wandb
import torch.nn.functional as F
from typing import List, Tuple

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
        print(f"Loss: {loss.item():.4f}, Accuracy: {accuracy:.2%}", flush=True)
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

def parse_dim_mask(dim_mask_str: str) -> List[Tuple[int, int]]:
    """Parses a string like '0-10,20-35' into a list of tuples [(0, 10), (20, 35)]."""
    if not dim_mask_str:
        return None
    ranges = []
    for part in dim_mask_str.split(','):
        start, end = part.split('-')
        ranges.append((int(start), int(end)))
    return ranges

def pad_batch(samples, pad_value_input, pad_value_target, device):
    """Pads a batch of samples to the same length."""
    input_ids_list = [s[1] for s in samples]
    target_ids_list = [s[2] for s in samples]

    padded_input_ids = torch.nn.utils.rnn.pad_sequence(
        input_ids_list, batch_first=True, padding_value=pad_value_input
    ).to(device)
    
    padded_target_ids = torch.nn.utils.rnn.pad_sequence(
        target_ids_list, batch_first=True, padding_value=pad_value_target
    ).to(device)

    return padded_input_ids, padded_target_ids

def evaluate_interpolation_and_extrapolation(model, args, device):
    """
    Evaluates the model's performance on a range of sequence lengths to test
    interpolation and extrapolation.
    """
    print("\n--- Starting Interpolation and Extrapolation Evaluation ---")
    model.eval()

    interpolation_lengths = np.unique(np.linspace(10, args.ood_length, num=20, dtype=int))
    extrapolation_base = round(args.ood_length / 10) * 10
    extrapolation_lengths = np.array([
        extrapolation_base + 10, extrapolation_base + 20, extrapolation_base + 30, extrapolation_base + 50
    ])
    all_lengths_to_test = np.unique(np.concatenate([interpolation_lengths, extrapolation_lengths]))
    
    results = []

    with torch.no_grad():
        for length in tqdm.tqdm(all_lengths_to_test, desc="Evaluating Lengths"):
            eval_generator = get_data_generator(
                model.tokenizer, True, True, True, (2, 2), (length, length), seed=np.random.randint(10000)
            )
            
            try:
                eval_samples = list(itertools.islice(eval_generator.generate_samples(), args.batch_size))
                if not eval_samples:
                    continue
                input_ids, target_ids = pad_batch(eval_samples, pad_value_input=0, pad_value_target=-100, device=device)
            except Exception as e:
                print(f"Error generating data for length {length}: {e}")
                continue

            logits = model(input_ids)
            _, accuracy = compute_scores(logits, input_ids, target_ids, tokenizer=model.tokenizer, output=False)
            
            results.append({"length": length, "accuracy": accuracy})

    if not results:
        print("No evaluation results to save.")
        return

    results_df = pd.DataFrame(results)
    csv_path = "finetune_kq_interpolation_extrapolation_results.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"\nSaved evaluation results to '{csv_path}'")

    plt.figure(figsize=(12, 7))
    sns.lineplot(data=results_df, x="length", y="accuracy", marker="o")
    plt.title("Model Performance by Sequence Length (Finetuned KQ)")
    plt.xlabel("Sequence Length")
    plt.ylabel("Accuracy")
    plt.grid(True, which="both", ls="--")
    plt.axvline(x=args.ood_length, color='r', linestyle='--', label=f'OOD Training Length ({args.ood_length})')
    plt.legend()
    
    plot_path = "finetune_kq_interpolation_extrapolation_plot.png"
    plt.savefig(plot_path)
    print(f"Saved performance plot to '{plot_path}'")
    plt.close()

    if wandb.run:
        wandb.log({"interpolation_extrapolation_results": wandb.Table(dataframe=results_df)})
        wandb.log({"interpolation_extrapolation_plot": wandb.Image(plot_path)})

def main(args):
    if args.wandb_project:
        wandb.login()
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_name,
            config=args
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    model = load_model(args.model_weights)
    model.to(device)


    # Freeze all parameters first
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze only W_Q and W_K matrices in the first layer

    model.blocks[0].attn._W_K.requires_grad = True
    model.blocks[0].attn.W_Q.requires_grad = True

    dims_to_train_mask_Q = parse_dim_mask(args.dims_to_train_mask_Q)
    dims_to_train_mask_K = parse_dim_mask(args.dims_to_train_mask_K)

    # Create gradient masks if specified
    mask_Q, mask_K = None, None
    if dims_to_train_mask_Q:
        # Assuming W_Q shape is consistent across layers
        mask_Q = torch.zeros_like(model.blocks[0].attn.W_Q, requires_grad=False, device=device)
        for start, end in dims_to_train_mask_Q:
            mask_Q[:, :, start:end] = 1.
    
    if dims_to_train_mask_K:
        # Assuming W_K shape is consistent across layers
        mask_K = torch.zeros_like(model.blocks[0].attn._W_K, requires_grad=False, device=device)
        for start, end in dims_to_train_mask_K:
            mask_K[:, :, start:end] = 1.

    # Filter parameters that require gradients
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=args.lr)
    
    ood_data_generator = get_data_generator(
        model.tokenizer, True, True, True, (2, 2), (args.ood_length_start, args.ood_length), seed=42
    )
    
    print("\n--- Starting Finetuning on OOD Data ---")
    
    ood_samples = list(itertools.islice(ood_data_generator.generate_samples(), args.batch_size))
    ood_input_ids, ood_target_ids = pad_batch(ood_samples, pad_value_input=0, pad_value_target=-100, device=device)

    print("\nPerformance on OOD data BEFORE finetuning:")
    with torch.no_grad():
        original_logits = model(ood_input_ids)
        _, acc_before = compute_scores(original_logits, ood_input_ids, ood_target_ids, tokenizer=model.tokenizer)
        if wandb.run:
            wandb.log({"ood_accuracy_before": acc_before})

    print("\n--- Starting Finetuning ---")
    training_data_generator = ood_data_generator.generate_samples()
    model.train()

    for i in tqdm.tqdm(range(args.training_steps), desc="Training Steps"):
        optimizer.zero_grad()
        try:
            batch_samples = [next(training_data_generator) for _ in range(args.batch_size)]
        except StopIteration:
            print("Data generator exhausted.")
            break
        
        input_batch, target_batch = pad_batch(batch_samples, pad_value_input=0, pad_value_target=-100, device=device)
        logits = model(input_batch)
        loss, acc = compute_scores(logits, input_batch, target_batch, tokenizer=model.tokenizer, output=False)
        loss.backward()
        # Apply gradient masking manually
        if mask_Q is not None and model.blocks[0].attn.W_Q.grad is not None:
            model.blocks[0].attn.W_Q.grad *= mask_Q
        if mask_K is not None and model.blocks[0].attn._W_K.grad is not None:
            model.blocks[0].attn._W_K.grad *= mask_K
        
        if i % 10 == 0:
            loss, acc = compute_scores(logits, input_batch, target_batch, tokenizer=model.tokenizer)
            grad_norm = np.sqrt(sum([torch.norm(p.grad.detach().to(torch.float32).cpu())**2 for p in trainable_params]))
            if wandb.run:
                wandb.log({"train/loss": loss.item(), "train/acc": acc, "train/grad_norm": grad_norm})
            
        
        if acc > 0.99:
            print("Stopping early due to high accuracy.")
            break

                # Verification step (run once)
        if i == 0:
            print("\n--- Verifying Gradients ---")
            for idx, layer in enumerate(model.blocks):
                # Check W_Q gradients
                if layer.attn.W_Q.grad is not None:
                    if idx == 0:
                        # For layer 0, check if gradients outside the mask are zero
                        grad_clone = layer.attn.W_Q.grad.clone()
                        if mask_Q is not None:
                            grad_clone[mask_Q == 1] = 0
                        if not torch.all(grad_clone == 0):
                            print(f"WARNING: Layer {idx} W_Q has non-zero gradients outside the masked area.")
                        if torch.all(layer.attn.W_Q.grad[mask_Q == 1] == 0):
                            print(f"WARNING: Layer {idx} W_Q has all-zero gradients inside the masked area.")
                        else:
                            print(f"OK: Layer {idx} W_Q has non-zero gradients in the masked area as expected.")
                    else:
                        print(f"ERROR: Layer {idx} W_Q has gradients, but should not.")
                elif idx == 0:
                    print("ERROR: Layer 0 W_Q has no gradients.")
                # Check W_K gradients
                if layer.attn._W_K.grad is not None:
                    if idx == 0:
                        # For layer 0, check if gradients outside the mask are zero
                        grad_clone = layer.attn._W_K.grad.clone()
                        if mask_K is not None:
                            grad_clone[mask_K == 1] = 0
                        if not torch.all(grad_clone == 0):
                            print(f"WARNING: Layer {idx} W_K has non-zero gradients outside the masked area.")
                        if torch.all(layer.attn._W_K.grad[mask_K == 1] == 0):
                            print(f"WARNING: Layer {idx} W_K has all-zero gradients inside the masked area.")
                        else:
                            print(f"OK: Layer {idx} W_K has non-zero gradients in the masked area as expected.")
                    else:
                        print(f"ERROR: Layer {idx} W_K has gradients, but should not.")
                elif idx == 0:
                    print("ERROR: Layer 0 W_K has no gradients.")
            print("--- Gradient Verification Finished ---\n")

        optimizer.step()

    print("\n--- Finetuning Finished ---")
    model.eval()
    print("Performance on OOD data AFTER finetuning:")
    with torch.no_grad():
        finetuned_logits = model(ood_input_ids)
        _, acc_after = compute_scores(finetuned_logits, ood_input_ids, ood_target_ids, tokenizer=model.tokenizer)
        if wandb.run:
            wandb.log({"ood_accuracy_after": acc_after})

    if args.wandb_name:
        import os
        checkpoints_dir = "finetuned_checkpoints"
        if not os.path.exists(checkpoints_dir):
            os.makedirs(checkpoints_dir)
        
        save_path = os.path.join(checkpoints_dir, f"finetuned_kq_{args.wandb_name}.pt")
        torch.save(model.state_dict(), save_path)
        print(f"Saved finetuned model weights to {save_path}")

    evaluate_interpolation_and_extrapolation(model, args, device)

    if wandb.run:
        wandb.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Finetune KQ matrices for the Long Addition task.")
    parser.add_argument("--model_weights", type=str, default="checkpoints/llama_instruct_addition_finetuned_hooked.weights", help="Path to the initial model weights.")
    parser.add_argument("--ood_length", type=int, default=150, help="Fixed sequence length for OOD training.")
    parser.add_argument("--ood_length_start", type=int, default=50, help="Start of sequence length range for OOD training.")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for finetuning.")
    parser.add_argument("--training_steps", type=int, default=30000, help="Total number of training steps.")
    parser.add_argument("--lr", type=float, default=1e-6, help="Learning rate for the optimizer.")
    parser.add_argument("--dims_to_train_mask_Q", type=str, default="63-64", help="Comma-separated list of dimension ranges to train for W_Q (e.g., '0-10,20-30').")
    parser.add_argument("--dims_to_train_mask_K", type=str, default="63-64", help="Comma-separated list of dimension ranges to train for W_K (e.g., '0-10,20-30').")
    parser.add_argument("--wandb_project", type=str, default="algorithmic_reasoning", help="Wandb project name.")
    parser.add_argument("--wandb_entity", type=str, default="transformersclub", help="Wandb entity name.")
    parser.add_argument("--wandb_name", type=str, default="finetune_kq_addition_llama_layer0", help="Wandb run name.")
    
    args = parser.parse_args()
    main(args)
