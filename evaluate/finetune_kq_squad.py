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
from datasets import load_dataset
from torch.utils.data import DataLoader, IterableDataset

# Add paths to import generators
sys.path.insert(0, "..")
sys.path.insert(0, "../generators")

# --- Model and Data ---

def load_model(model_name, model_weights_path, device):
    """Loads the HookedTransformer model."""
    if model_weights_path:
        print(f"Loading model from weights: {model_weights_path}")
        config = transformer_lens.loading.get_pretrained_model_config(model_name, device=device)
        model = transformer_lens.HookedTransformer(config)
        model.load_and_process_state_dict(torch.load(model_weights_path, map_location=device, weights_only=True))
    else:
        print(f"Loading pretrained model: {model_name}")
        model = transformer_lens.HookedTransformer.from_pretrained(model_name, device=device)
    return model

class SquadDataset(IterableDataset):
    """An iterable dataset for SQuAD."""
    def __init__(self, tokenizer, split='train', max_length=512):
        self.dataset = load_dataset("squad", split=split, streaming=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __iter__(self):
        for example in self.dataset:
            context = example['context']
            question = example['question']
            answer = example['answers']['text'][0]

            # Use chat template for formatting
            chat = [
                {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}"},
                {"role": "assistant", "content": answer}
            ]
            
            try:
                # This will be the full prompt with context, question, and answer
                full_prompt = self.tokenizer.apply_chat_template(chat, tokenize=False)
                full_tokens = self.tokenizer.encode(full_prompt)

                # This will be the prompt for inference (context and question only)
                inference_chat = [chat[0]]
                inference_prompt = self.tokenizer.apply_chat_template(inference_chat, tokenize=False, add_generation_prompt=True)
                inference_tokens = self.tokenizer.encode(inference_prompt)
                
                # The target is the full sequence, but we'll ignore the context/question part in the loss
                input_ids = torch.tensor(full_tokens, dtype=torch.long)
                
                # Create target IDs where the input prompt is masked
                target_ids = input_ids.clone()
                # Mask out the context and question part
                target_ids[:len(inference_tokens)] = -100

                # Truncate if necessary
                if len(input_ids) > self.max_length:
                    input_ids = input_ids[:self.max_length]
                    target_ids = target_ids[:self.max_length]

                yield "squad_sample", input_ids, target_ids
            except Exception as e:
                # Skip examples that cause errors
                # print(f"Skipping a sample due to error: {e}")
                continue

def get_data_loader(tokenizer, split, batch_size, max_length):
    """Returns a DataLoader for the SQuAD dataset."""
    dataset = SquadDataset(tokenizer, split=split, max_length=max_length)
    return DataLoader(dataset, batch_size=batch_size, collate_fn=lambda x: x)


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
    
    # Check if there are any valid targets to calculate accuracy
    valid_targets = (target != ignore_index).sum().item()
    if valid_targets == 0:
        accuracy = 0.0 # Or handle as a special case
    else:
        accuracy = correct.sum().item() / valid_targets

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
                
                # Get the tokens for the problem part of the prompt
                problem_tokens = input[0][:answer_start_index]

                # Decode all parts
                decoded_problem = tokenizer.decode(problem_tokens)
                decoded_target_answer = tokenizer.decode(answer_tokens_target)
                decoded_pred_answer = tokenizer.decode(answer_tokens_pred)

                print("--- Sample Decoded ---")
                print(f"Prompt:\n{decoded_problem}")
                print(f"Target: {decoded_target_answer}")
                print(f"Prediction: {decoded_pred_answer}")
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

def evaluate_on_squad(model, args, device):
    """
    Evaluates the model's performance on the SQuAD validation set.
    """
    print("\n--- Starting SQuAD Validation Evaluation ---")
    model.eval()
    
    val_loader = get_data_loader(model.tokenizer, 'validation', args.batch_size, args.max_length)
    val_iterator = iter(val_loader)

    total_loss = 0
    total_acc = 0
    num_batches = 0
    
    with torch.no_grad():
        for i in tqdm.tqdm(range(args.eval_steps), desc="Evaluating on SQuAD validation"):
            try:
                batch_samples = next(val_iterator)
            except StopIteration:
                print("Validation data exhausted.")
                break
            
            if not batch_samples:
                continue

            input_ids, target_ids = pad_batch(batch_samples, pad_value_input=model.tokenizer.pad_token_id, pad_value_target=-100, device=device)
            
            logits = model(input_ids)
            loss, accuracy = compute_scores(logits, input_ids, target_ids, tokenizer=model.tokenizer, output=(i % 10 == 0))
            
            total_loss += loss.item()
            total_acc += accuracy
            num_batches += 1

    if num_batches > 0:
        avg_loss = total_loss / num_batches
        avg_acc = total_acc / num_batches
        print(f"\n--- SQuAD Validation Results ---")
        print(f"Average Loss: {avg_loss:.4f}")
        print(f"Average Accuracy: {avg_acc:.2%}")
        print("---------------------------------")
        if wandb.run:
            wandb.log({"val/avg_loss": avg_loss, "val/avg_acc": avg_acc})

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
    
    model = load_model(args.model_name, args.model_weights, device)
    model.to(device)

    if model.tokenizer.pad_token is None:
        model.tokenizer.pad_token = model.tokenizer.eos_token

    # Filter parameters that require gradients
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        print("Error: No parameters to train. Check layer indices and model structure.")
        return
        
    optimizer = torch.optim.Adam(trainable_params, lr=args.lr)
    
    train_loader = get_data_loader(model.tokenizer, 'train', args.batch_size, args.max_length)
    training_data_generator = iter(train_loader)
    
    print("\n--- Starting Finetuning on SQuAD ---")
    
    model.train()
    for i in tqdm.tqdm(range(args.training_steps), desc="Training Steps"):
        optimizer.zero_grad()
        try:
            batch_samples = next(training_data_generator)
        except StopIteration:
            print("Training data generator exhausted. Re-initializing.")
            training_data_generator = iter(get_data_loader(model.tokenizer, 'train', args.batch_size, args.max_length))
            batch_samples = next(training_data_generator)
        
        if not batch_samples:
            continue

        input_batch, target_batch = pad_batch(batch_samples, pad_value_input=model.tokenizer.pad_token_id, pad_value_target=-100, device=device)
        
        logits = model(input_batch)
        loss, acc = compute_scores(logits, input_batch, target_batch, tokenizer=model.tokenizer, output=False)
        loss.backward()
        
        optimizer.step()

        if i % 10 == 0:
            loss, acc = compute_scores(logits, input_batch, target_batch, tokenizer=model.tokenizer)
            grad_norm = np.sqrt(sum([torch.norm(p.grad.detach().to(torch.float32).cpu())**2 for p in trainable_params if p.grad is not None]))
            if wandb.run:
                wandb.log({"train/loss": loss.item(), "train/acc": acc, "train/grad_norm": grad_norm})
        
        if i % 1000 == 0:
            if args.wandb_name:
                import os
                checkpoints_dir = "finetuned_checkpoints"
                if not os.path.exists(checkpoints_dir):
                    os.makedirs(checkpoints_dir)
                
                save_path = os.path.join(checkpoints_dir, f"finetuned_kq_{args.wandb_name}.pt")
                torch.save(model.state_dict(), save_path)
                print(f"Saved finetuned model weights to {save_path}")

            
    print("\n--- Finetuning Finished ---")
    
    if args.wandb_name:
        import os
        checkpoints_dir = "finetuned_checkpoints"
        if not os.path.exists(checkpoints_dir):
            os.makedirs(checkpoints_dir)
        
        save_path = os.path.join(checkpoints_dir, f"finetuned_kq_{args.wandb_name}.pt")
        torch.save(model.state_dict(), save_path)
        print(f"Saved finetuned model weights to {save_path}")

    evaluate_on_squad(model, args, device)

    if wandb.run:
        wandb.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Finetune KQ matrices for SQuAD Question Answering.")
    parser.add_argument("--model_name", type=str, default="meta-llama/Llama-3.2-1B-Instruct", help="Hugging Face model name.")
    parser.add_argument("--model_weights", type=str, default=None, help="Path to local model weights. If None, loads from Hugging Face Hub.")
    parser.add_argument("--max_length", type=int, default=512, help="Maximum sequence length for training and evaluation.")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for finetuning.")
    parser.add_argument("--training_steps", type=int, default=40000, help="Total number of training steps.")
    parser.add_argument("--eval_steps", type=int, default=100, help="Number of steps for evaluation on the validation set.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for the optimizer.")
    parser.add_argument("--wandb_project", type=str, default="algorithmic_reasoning", help="Wandb project name.")
    parser.add_argument("--wandb_entity", type=str, default="transformersclub", help="Wandb entity name.")
    parser.add_argument("--wandb_name", type=str, default="finetune_kq_squad_qwen_0.5B_layer0", help="Wandb run name.")
    
    args = parser.parse_args()
    main(args)
