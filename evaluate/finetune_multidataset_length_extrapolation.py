import torch
import torch.nn as nn
import transformer_lens
from transformer_lens import HookedTransformer
import tqdm.auto as tqdm
import numpy as np
import argparse
import wandb
from datasets import load_dataset, get_dataset_config_names
from torch.utils.data import DataLoader, Dataset
import os
import re
from typing import List, Tuple, Dict, Any
import random
import json

# --- Dataset Handling Factory ---

def get_dataset_handler(dataset_name: str, tokenizer, short_length_max: int, long_length_min: int, long_length_max: int):
    """Factory to get the appropriate dataset handler."""
    if dataset_name == "gsm8k":
        return GSM8KHandler(tokenizer, short_length_max, long_length_min, long_length_max)
    elif dataset_name == "math_qa":
        return MathQAHandler(tokenizer, short_length_max, long_length_min, long_length_max)
    elif dataset_name == "tab_fact":
        return TabFactHandler(tokenizer, short_length_max, long_length_min, long_length_max)
    elif dataset_name == "tat_qa":
        return TATQAHandler(tokenizer, short_length_max, long_length_min, long_length_max)
    elif dataset_name == "narrativeqa":
        return NarrativeQAHandler(tokenizer, short_length_max, long_length_min, long_length_max)
    elif dataset_name == "openai_humaneval":
        return HumanEvalHandler(tokenizer, short_length_max, long_length_min, long_length_max)
    elif dataset_name == "scan":
        return SCANHandler(tokenizer, short_length_max, long_length_min, long_length_max)
    elif dataset_name == "winograd_wsc":
        return WinogradHandler(tokenizer, short_length_max, long_length_min, long_length_max)
    elif dataset_name in ["reclor", "metaeval/reclor"]:
        return ReClorHandler(tokenizer, short_length_max, long_length_min, long_length_max)
    else:
        raise NotImplementedError(f"Dataset '{dataset_name}' is not supported yet. Please implement a handler.")

class BaseDatasetHandler:
    """Abstract base class for dataset handling."""
    def __init__(self, tokenizer, short_length_max: int, long_length_min: int, long_length_max: int):
        self.tokenizer = tokenizer
        self.short_length_max = short_length_max
        self.long_length_min = long_length_min
        self.long_length_max = long_length_max

    def get_text_from_example(self, example: Dict[str, Any]) -> str:
        """Returns the text content used for measuring length."""
        raise NotImplementedError

    def format_chat_prompt(self, example: Dict[str, Any]) -> List[Dict[str, str]]:
        """Formats a dataset example into a chat prompt for the model."""
        raise NotImplementedError

    def load_and_split_dataset(self, long_eval_max_count=None):
        """
        Loads the dataset, calculates length distribution, and splits into short/long sets
        based on fixed token length thresholds.
        """
        print(f"Loading '{self.dataset_name}' dataset to perform length-based split...")
        try:
            configs = get_dataset_config_names(self.dataset_name, trust_remote_code=True)
            config_name = configs[0] if configs and configs[0] != 'default' else None
            dataset = load_dataset(self.dataset_name, name=config_name, split="train", trust_remote_code=True)
        except Exception:
            dataset = load_dataset(self.dataset_name, split="train", trust_remote_code=True)

        print(f"Calculating token lengths for all examples in {self.dataset_name}...")
        lengths = []
        short_samples = []
        long_samples = []
        long_lengths = []

        for example in tqdm.tqdm(dataset, desc=f"Tokenizing and Filtering {self.dataset_name}"):
            try:
                text_to_measure = self.get_text_from_example(example)
                if text_to_measure is None: continue
                tokenized_length = len(self.tokenizer.encode(text_to_measure))
                lengths.append(tokenized_length)

                if tokenized_length <= self.short_length_max:
                    short_samples.append(example)
                elif self.long_length_min <= tokenized_length <= self.long_length_max:
                    long_samples.append(example)
                    long_lengths.append(tokenized_length)
            except Exception:
                continue # Skip examples that cause errors

        if not lengths:
            raise ValueError("Could not process any samples from the dataset. Please check the handler implementation.")

        # Print distribution stats
        print("\n--- Dataset Length Distribution ---")
        print(f"Total valid samples processed: {len(lengths)}")
        print(f"Min length: {np.min(lengths)}")
        print(f"25th percentile: {np.percentile(lengths, 25)}")
        print(f"Median length: {np.median(lengths)}")
        print(f"75th percentile: {np.percentile(lengths, 75)}")
        print(f"90th percentile: {np.percentile(lengths, 90)}")
        print(f"95th percentile: {np.percentile(lengths, 95)}")
        print(f"Max length: {np.max(lengths)}")
        print("-----------------------------------\n")

        print(f"Created 'short' dataset with {len(short_samples)} samples (lengths <= {self.short_length_max})")
        print(f"Created 'long' dataset with {len(long_samples)} samples (lengths between {self.long_length_min} and {self.long_length_max})")

        # Limit long_samples to the N longest if requested
        if long_eval_max_count is not None and len(long_samples) > long_eval_max_count:
            # Sort long_samples by their length (descending)
            sorted_long = sorted(zip(long_samples, long_lengths), key=lambda x: -x[1])
            long_samples = [x[0] for x in sorted_long[:long_eval_max_count]]
            print(f"Limited 'long' dataset to the {long_eval_max_count} longest samples.")
        
        return short_samples, long_samples

class GSM8KHandler(BaseDatasetHandler):
    """Handler for the gsm8k dataset."""
    dataset_name = "gsm8k"

    def get_text_from_example(self, example: Dict[str, Any]) -> str:
        return example['question']

    def format_chat_prompt(self, example: Dict[str, Any]) -> List[Dict[str, str]]:
        question = example['question']
        answer = example['answer']
        return [
            {"role": "user", "content": f"Please solve the following math problem:\n{question}"},
            {"role": "assistant", "content": answer}
        ]

class MathQAHandler(BaseDatasetHandler):
    """Handler for the math_qa dataset."""
    dataset_name = "math_qa"

    def __init__(self, tokenizer, short_length_max: int, long_length_min: int, long_length_max: int):
        super().__init__(tokenizer, short_length_max, long_length_min, long_length_max)

    def get_text_from_example(self, example: Dict[str, Any]) -> str:
        return example['Problem']

    def format_chat_prompt(self, example: Dict[str, Any]) -> List[Dict[str, str]]:
        problem = example['Problem']
        # The rationale provides the step-by-step solution, which is a good target for generation.
        solution = example['Rationale']
        return [
            {"role": "user", "content": f"Please solve the following math problem step-by-step:\n{problem}"},
            {"role": "assistant", "content": solution}
        ]

class TabFactHandler(BaseDatasetHandler):
    """Handler for the tab_fact dataset."""
    dataset_name = "tab_fact"

    def __init__(self, tokenizer, short_length_max: int, long_length_min: int, long_length_max: int):
        super().__init__(tokenizer, short_length_max, long_length_min, long_length_max)

    def get_text_from_example(self, example: Dict[str, Any]) -> str:
        # Combine statement and table text for length measurement
        return example['statement'] + " " + example['table_text']

    def format_chat_prompt(self, example: Dict[str, Any]) -> List[Dict[str, str]]:
        statement = example['statement']
        table_text = example['table_text']
        # Label is 1 for "entailed" and 0 for "refuted"
        answer = "True" if example['label'] == 1 else "False"
        return [
            {"role": "user", "content": f"Based on the following table, is the statement true or false?\n\nTable:\n{table_text}\n\nStatement: {statement}"},
            {"role": "assistant", "content": answer}
        ]

class TATQAHandler(BaseDatasetHandler):
    """Handler for the next-tat/TAT-QA dataset."""
    dataset_name = "next-tat/TAT-QA"

    def __init__(self, tokenizer, short_length_max: int, long_length_min: int, long_length_max: int):
        super().__init__(tokenizer, short_length_max, long_length_min, long_length_max)

    def _linearize_table(self, table_data: Dict) -> str:
        # The new dataset has 'table_header' and 'table_content'
        header = " | ".join(table_data['table_header'])
        rows = [" | ".join(row) for row in table_data['table_content']]
        return header + "\n" + "\n".join(rows)

    def get_text_from_example(self, example: Dict[str, Any]) -> str:
        # A single question is picked from the list of questions for each example.
        question_text = example['questions'][0]['question']
        paragraphs = " ".join(p['text'] for p in example['paragraphs'])
        table_str = self._linearize_table(example['table'])
        return f"{paragraphs} {table_str} {question_text}"

    def format_chat_prompt(self, example: Dict[str, Any]) -> List[Dict[str, str]]:
        # For simplicity, we use the first question in the list.
        question_data = example['questions'][0]
        question = question_data['question']
        
        # Answer can be a list, a string, or a number. We convert it to a string.
        raw_answer = question_data['answer']
        if isinstance(raw_answer, list):
            answer = ", ".join(map(str, raw_answer))
        else:
            answer = str(raw_answer)

        paragraphs = "\n".join(p['text'] for p in example['paragraphs'])
        table_str = self._linearize_table(example['table'])

        return [
            {"role": "user", "content": f"Answer the question based on the text and table provided.\n\nText:\n{paragraphs}\n\nTable:\n{table_str}\n\nQuestion: {question}"},
            {"role": "assistant", "content": answer}
        ]

class NarrativeQAHandler(BaseDatasetHandler):
    """Handler for the narrativeqa dataset."""
    dataset_name = "narrativeqa"

    def __init__(self, tokenizer, short_length_max: int, long_length_min: int, long_length_max: int):
        super().__init__(tokenizer, short_length_max, long_length_min, long_length_max)

    def get_text_from_example(self, example: Dict[str, Any]) -> str:
        # The document summary is the main context.
        return example['document']['summary']['text']

    def format_chat_prompt(self, example: Dict[str, Any]) -> List[Dict[str, str]]:
        context = example['document']['summary']['text']
        question = example['question']['text']
        # Use the first answer as the target.
        answer = example['answers'][0]['text']
        print(context, flush=True)
        print(question, flush=True)
        return [
            {"role": "user", "content": f"Based on the following story, answer the question.\n\nStory:\n{context}\n\nQuestion: {question}"},
            {"role": "assistant", "content": answer}
        ]

class HumanEvalHandler(BaseDatasetHandler):
    """Handler for the openai_humaneval dataset."""
    dataset_name = "openai_humaneval"

    def __init__(self, tokenizer, short_length_max: int, long_length_min: int, long_length_max: int):
        super().__init__(tokenizer, short_length_max, long_length_min, long_length_max)

    def get_text_from_example(self, example: Dict[str, Any]) -> str:
        return example['prompt']

    def format_chat_prompt(self, example: Dict[str, Any]) -> List[Dict[str, str]]:
        prompt = example['prompt']
        solution = example['canonical_solution']
        return [
            {"role": "user", "content": f"Complete the following Python function:\n```python\n{prompt}\n```"},
            {"role": "assistant", "content": solution}
        ]

class SCANHandler(BaseDatasetHandler):
    """Handler for the scan dataset."""
    dataset_name = "scan"

    def __init__(self, tokenizer, short_length_max: int, long_length_min: int, long_length_max: int):
        super().__init__(tokenizer, short_length_max, long_length_min, long_length_max)
        # SCAN requires a specific config name, e.g., 'simple'
        self.config_name = 'simple' 

    def get_text_from_example(self, example: Dict[str, Any]) -> str:
        return example['commands']

    def format_chat_prompt(self, example: Dict[str, str]) -> List[Dict[str, str]]:
        commands = example['commands']
        actions = example['actions']
        return [
            {"role": "user", "content": f"Translate the following command to a sequence of actions: {commands}"},
            {"role": "assistant", "content": actions}
        ]
    
    def load_and_split_dataset(self):
        # Override to specify config name
        self.dataset_name = f"scan/{self.config_name}"
        return super().load_and_split_dataset()

class WinogradHandler(BaseDatasetHandler):
    """Handler for the winograd_wsc dataset."""
    dataset_name = "winograd_wsc"
    
    def __init__(self, tokenizer, short_length_max: int, long_length_min: int, long_length_max: int):
        super().__init__(tokenizer, short_length_max, long_length_min, long_length_max)
        # Winograd requires a specific config name, e.g., 'wsc273'
        self.config_name = 'wsc273'

    def get_text_from_example(self, example: Dict[str, Any]) -> str:
        return example['text']

    def format_chat_prompt(self, example: Dict[str, Any]) -> List[Dict[str, str]]:
        text = example['text']
        pronoun = example['pronoun']
        # The label is the correct referent for the pronoun.
        answer = example['options'][example['label']]
        return [
            {"role": "user", "content": f"In the following sentence, what does the pronoun '{pronoun}' refer to?\n\nSentence: {text}"},
            {"role": "assistant", "content": answer}
        ]

    def load_and_split_dataset(self):
        # Override to specify config name
        self.dataset_name = f"winograd_wsc/{self.config_name}"
        return super().load_and_split_dataset()


class ReClorHandler(BaseDatasetHandler):
    """Handler for the metaeval/reclor dataset."""
    dataset_name = "metaeval/reclor"

    def __init__(self, tokenizer, short_length_max: int, long_length_min: int, long_length_max: int):
        super().__init__(tokenizer, short_length_max, long_length_min, long_length_max)

    def get_text_from_example(self, example: Dict[str, Any]) -> str:
        # Combine context and question for length measurement
        return example['context'] + " " + example['question']

    def format_chat_prompt(self, example: Dict[str, Any]) -> List[Dict[str, str]]:
        context = example['context']
        question = example['question']
        answers = example['answers']

        # The 'label' is the index of the correct answer (0-3)
        if 'label' not in example or example['label'] is None:
            return None  # Skip examples without a label

        label = example['label']
        if not (0 <= label < len(answers)):
            return None  # Skip if label is out of bounds

        correct_answer = answers[label]
        options = "\n".join(f"- {ans}" for ans in answers)

        prompt_content = (
            f"Based on the following context, please answer the multiple-choice question.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            f"Options:\n{options}"
        )

        return [
            {"role": "user", "content": prompt_content},
            {"role": "assistant", "content": correct_answer}
        ]

# --- Generic Dataset and Dataloader ---

class GenericDataset(Dataset):
    """A custom Dataset that uses a handler to format samples."""
    def __init__(self, samples, tokenizer, handler, max_length=1024):
        self.samples = samples
        self.tokenizer = tokenizer
        self.handler = handler
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        example = self.samples[idx]
        
        try:
            chat = self.handler.format_chat_prompt(example)
            full_prompt = self.tokenizer.apply_chat_template(chat, tokenize=False)
            full_tokens = self.tokenizer.encode(full_prompt)

            inference_chat = [chat[0]]
            inference_prompt = self.tokenizer.apply_chat_template(inference_chat, tokenize=False, add_generation_prompt=True)
            inference_tokens = self.tokenizer.encode(inference_prompt)
            
            input_ids = torch.tensor(full_tokens, dtype=torch.long)
            target_ids = input_ids.clone()
            target_ids[:len(inference_tokens)] = -100
            if len(input_ids) > self.max_length:
                input_ids = input_ids[:self.max_length]
                target_ids = target_ids[:self.max_length]

            return "sample", input_ids, target_ids
        except Exception as e:
            print(f"Skipping sample due to error: {e}")
            return None

def collate_fn(batch):
    """Custom collate_fn that filters out None values."""
    batch = [b for b in batch if b is not None]
    if not batch:
        return None, None, None
    
    names = [b[0] for b in batch]
    input_ids = [b[1] for b in batch]
    target_ids = [b[2] for b in batch]
    return names, input_ids, target_ids

def pad_batch(input_ids_list, target_ids_list, pad_value_input, pad_value_target, device):
    padded_input_ids = torch.nn.utils.rnn.pad_sequence(
        input_ids_list, batch_first=True, padding_value=pad_value_input
    ).to(device)
    padded_target_ids = torch.nn.utils.rnn.pad_sequence(
        target_ids_list, batch_first=True, padding_value=pad_value_target
    ).to(device)
    return padded_input_ids, padded_target_ids

# --- Model and Training Logic (largely unchanged) ---

def parse_dim_mask(dim_mask_str: str) -> List[Tuple[int, int]]:
    if not dim_mask_str: return None
    ranges = []
    for part in dim_mask_str.split(','):
        start, end = part.split('-')
        ranges.append((int(start), int(end)))
    return ranges

def load_model(model_name, device, model_weights_path=None):
    if model_weights_path and os.path.exists(model_weights_path):
        print(f"Loading model from checkpoint: {model_weights_path}")
        config = transformer_lens.loading.get_pretrained_model_config(model_name, device=device)
        model = transformer_lens.HookedTransformer(config)
        model.load_and_process_state_dict(torch.load(model_weights_path, map_location=device))
    else:
        print(f"Loading base model from Hugging Face: {model_name}")
        model = transformer_lens.HookedTransformer.from_pretrained(model_name, device=device)
    
    if model.tokenizer.pad_token is None:
        model.tokenizer.pad_token = model.tokenizer.eos_token
    return model

def compute_scores(logits, target, tokenizer=None, output=True):
    ignore_index = -100
    target = target.long()
    loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), target.view(-1), ignore_index=ignore_index)
    predictions = torch.argmax(logits, dim=-1)
    correct = (predictions == target) & (target != ignore_index)
    valid_targets = (target != ignore_index).sum().item()
    accuracy = correct.sum().item() / valid_targets if valid_targets > 0 else 0.0

    if output and tokenizer:
        print(f"Loss: {loss.item():.4f}, Accuracy: {accuracy:.2%}", flush=True)
        target_sample = target[0]
        pred_sample = predictions[0]
        answer_mask = target_sample != ignore_index
        if answer_mask.any():
            decoded_target = tokenizer.decode(target_sample[answer_mask])
            decoded_pred = tokenizer.decode(pred_sample[answer_mask])
            print("--- Sample Decoded ---")
            print(f"Target:     '{decoded_target}'")
            print(f"Prediction: '{decoded_pred}'" )
            print("----------------------")
    return loss, accuracy

def train_loop(model, data_loader, steps, optimizer, device, tokenizer, mask_Q=None, mask_K=None, verify_mask_once=False):
    model.train()
    data_iterator = iter(data_loader)
    for i in tqdm.tqdm(range(steps), desc="Training"):
        optimizer.zero_grad()
        try:
            _, input_ids, target_ids = next(data_iterator)
        except StopIteration:
            data_iterator = iter(data_loader)
            _, input_ids, target_ids = next(data_iterator)
        
        if input_ids is None: continue

        input_batch, target_batch = pad_batch(input_ids, target_ids, tokenizer.pad_token_id, -100, device)
        logits = model(input_batch)
        loss, acc = compute_scores(logits, target_batch)
        
        if torch.isnan(loss):
            print("Warning: Loss is NaN. Skipping step.")
            continue

        loss.backward()

        if mask_Q is not None or mask_K is not None:
            for layer in model.blocks:
                if mask_Q is not None and layer.attn.W_Q.grad is not None:
                    layer.attn.W_Q.grad *= mask_Q
                if mask_K is not None and hasattr(layer.attn, 'W_K') and layer.attn.W_K.grad is not None:
                    layer.attn.W_K.grad *= mask_K
        
        if i == 0 and verify_mask_once and (mask_Q is not None or mask_K is not None):
            print("\n--- Verifying Gradient Masks (First Step Only) ---")
            for l_idx, layer in enumerate(model.blocks):
                if mask_Q is not None and layer.attn.W_Q.grad is not None:
                    grad_Q = layer.attn.W_Q.grad
                    assert torch.all(grad_Q[mask_Q == 0] == 0), f"Layer {l_idx}: Gradients outside Q mask are not zero!"
                    assert torch.any(grad_Q[mask_Q == 1] != 0), f"Layer {l_idx}: All gradients inside Q mask are zero!"
                    print(f"Layer {l_idx} W_Q mask: OK")
                if mask_K is not None and hasattr(layer.attn, 'W_K') and layer.attn.W_K.grad is not None:
                    grad_K = layer.attn.W_K.grad
                    assert torch.all(grad_K[mask_K == 0] == 0), f"Layer {l_idx}: Gradients outside K mask are not zero!"
                    assert torch.any(grad_K[mask_K == 1] != 0), f"Layer {l_idx}: All gradients inside K mask are zero!"
                    print(f"Layer {l_idx} W_K mask: OK")
            print("--- Gradient Mask Verification Passed ---\n")

        optimizer.step()

        if i % 10 == 0:
            print(f"Step {i}: Loss={loss.item():.4f}, Acc={acc:.2%}", flush=True)
            if wandb.run: wandb.log({"train/loss": loss.item(), "train/acc": acc})

def evaluate_model(model, data_loader, device, tokenizer, eval_name="Evaluation"):
    model.eval()
    total_loss, total_acc, num_batches = 0, 0, 0
    print(f"\n--- Starting {eval_name} ---")
    with torch.no_grad():
        for i, (_, input_ids, target_ids) in enumerate(tqdm.tqdm(data_loader, desc=eval_name)):
            if input_ids is None: continue
            input_batch, target_batch = pad_batch(input_ids, target_ids, tokenizer.pad_token_id, -100, device)
            logits = model(input_batch)
            loss, accuracy = compute_scores(logits, target_batch, tokenizer, output=(i == 0))
            if not torch.isnan(loss):
                total_loss += loss.item()
                total_acc += accuracy
                num_batches += 1
    if num_batches > 0:
        avg_loss = total_loss / num_batches
        avg_acc = total_acc / num_batches
        print(f"--- {eval_name} Results ---\nLoss: {avg_loss:.4f}, Acc: {avg_acc:.2%}\n--------------------------")
        if wandb.run: wandb.log({f"eval/{eval_name}_loss": avg_loss, f"eval/{eval_name}_acc": avg_acc})
    else:
        print(f"No valid batches found for {eval_name}.")

# --- Main Experiment Logic ---

def main(args):
    if args.wandb_project:
        # Make wandb name more descriptive
        wandb_run_name = f"{args.dataset_name}_{args.wandb_name}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, config=args)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # --- STEP 0: Load base model and get dataset handler ---
    model = load_model(args.model_name, device)
    handler = get_dataset_handler(
        args.dataset_name, model.tokenizer, args.short_length_max, args.long_length_min, args.long_length_max
    )
    short_samples, long_samples = handler.load_and_split_dataset(long_eval_max_count=args.long_eval_max_count)

    if not short_samples or not long_samples:
        print("Could not create non-empty short and long datasets based on the specified length criteria. Exiting.")
        if wandb.run: wandb.finish()
        return

    short_dataset = GenericDataset(short_samples, model.tokenizer, handler, args.max_length)
    long_dataset = GenericDataset(long_samples, model.tokenizer, handler, args.max_length)

    short_loader = DataLoader(short_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    long_loader = DataLoader(long_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    # --- STEP 1: Finetune on short set ---
    model_short_tuned = load_model(args.model_name, device, args.initial_checkpoint)
    
    if not args.initial_checkpoint:
        print("\n--- STEP 1: Finetuning on Short Sequences ---")
        optimizer = torch.optim.Adam(model_short_tuned.parameters(), lr=args.lr)
        train_loop(model_short_tuned, short_loader, args.training_steps_short, optimizer, device, model_short_tuned.tokenizer)
        
        save_dir = "finetuned_checkpoints"
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"{wandb.run.name if wandb.run else 'model'}_short_tuned.pt")
        torch.save(model_short_tuned.state_dict(), save_path)
        print(f"Saved model finetuned on short sequences to '{save_path}'")
    else:
        print("\n--- STEP 1: Skipped (using provided checkpoint) ---")

    # --- STEP 2: Evaluate on long set (baseline) ---
    evaluate_model(model_short_tuned, long_loader, device, model_short_tuned.tokenizer, f"Baseline Eval on {args.dataset_name} Long Set")

    # --- STEP 3: Finetune QK matrices on long set ---
    print("\n--- STEP 3: Finetuning QK Matrices on Long Sequences ---")
    
    for param in model_short_tuned.parameters(): param.requires_grad = False
    for layer in model_short_tuned.blocks:
        layer.attn.W_Q.requires_grad = True
        layer.attn.W_K.requires_grad = True
        
    dims_to_train_mask_Q = parse_dim_mask(args.dims_to_train_mask_Q)
    dims_to_train_mask_K = parse_dim_mask(args.dims_to_train_mask_K)
    mask_Q, mask_K = None, None
    if dims_to_train_mask_Q:
        mask_Q = torch.zeros_like(model_short_tuned.blocks[0].attn.W_Q.data, device=device)
        for start, end in dims_to_train_mask_Q: mask_Q[:, :, start:end] = 1.
    if dims_to_train_mask_K:
        mask_K = torch.zeros_like(model_short_tuned.blocks[0].attn.W_K.data, device=device)
        for start, end in dims_to_train_mask_K: mask_K[:, :, start:end] = 1.

    trainable_params = [p for p in model_short_tuned.parameters() if p.requires_grad]
    optimizer_qk = torch.optim.Adam(trainable_params, lr=args.lr_qk)
    
    train_loop(model_short_tuned, long_loader, args.training_steps_long_qk, optimizer_qk, device, model_short_tuned.tokenizer, mask_Q=mask_Q, mask_K=mask_K, verify_mask_once=True)

    # --- STEP 4: Final evaluation on long set ---
    evaluate_model(model_short_tuned, long_loader, device, model_short_tuned.tokenizer, f"Final Eval on {args.dataset_name} Long Set (after QK tune)")

    if wandb.run:
        wandb.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generic Length Extrapolation Finetuning Experiment.")
    # Dataset and Length Parameters
    parser.add_argument("--dataset_name", type=str, required=True, help="Name of the dataset to use (e.g., 'gsm8k', 'math_qa').")
    parser.add_argument("--short_length_max", type=int, default=80, help="Max token length for the 'short' training dataset.")
    parser.add_argument("--long_length_min", type=int, default=140, help="Min token length for the 'long' evaluation dataset.")
    parser.add_argument("--long_length_max", type=int, default=2000, help="Max token length for the 'long' evaluation dataset.")
    parser.add_argument("--long_eval_max_count", type=int, default=500, help="If set, limit the long set to the N longest sequences for evaluation.")
    
    # Model and Checkpoint Parameters
    parser.add_argument("--model_name", type=str, default="meta-llama/Llama-3.2-1B-Instruct", help="Base model from Hugging Face.")
    parser.add_argument("--initial_checkpoint", type=str, default=None, help="Optional: Path to a model already finetuned on short sequences.")
    
    # Training Parameters
    parser.add_argument("--max_length", type=int, default=2048, help="Max sequence length for padding and truncation.")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for training.")
    parser.add_argument("--training_steps_short", type=int, default=1000, help="Training steps for initial finetuning on short sequences.")
    parser.add_argument("--training_steps_long_qk", type=int, default=300, help="Training steps for QK-only finetuning on long sequences.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for initial finetuning.")
    parser.add_argument("--lr_qk", type=float, default=1e-4, help="Learning rate for QK-only finetuning.")
    
    # Masking Parameters
    parser.add_argument("--dims_to_train_mask_Q", type=str, default="63-64", help="Dimension ranges to train for W_Q (e.g., '63-64').")
    parser.add_argument("--dims_to_train_mask_K", type=str, default="63-64", help="Dimension ranges to train for W_K (e.g., '63-64').")
    
    # Logging
    parser.add_argument("--wandb_project", type=str, default="multidataset_length_extrapolation", help="Wandb project name.")
    parser.add_argument("--wandb_name", type=str, default="extrapolation_run", help="Wandb run name suffix.")
    
    args = parser.parse_args()
    main(args)
