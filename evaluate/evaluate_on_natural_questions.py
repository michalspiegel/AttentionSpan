import torch
import torch.nn as nn
import transformer_lens
from transformer_lens import HookedTransformer
import tqdm.auto as tqdm
import numpy as np
import argparse
import wandb
from datasets import load_dataset
from torch.utils.data import DataLoader, IterableDataset
import re

# --- Model and Data ---

def load_model(model_name, model_weights_path, device):
    """Loads the HookedTransformer model with finetuned weights."""
    print(f"Loading base model architecture: {model_name}")
    # Load the model config and create a new model instance
    config = transformer_lens.loading.get_pretrained_model_config(model_name, device=device)
    model = transformer_lens.HookedTransformer(config)
    
    print(f"Loading finetuned weights from: {model_weights_path}")
    # Load the state dict from the checkpoint
    model.load_and_process_state_dict(torch.load(model_weights_path, map_location=device, weights_only=True))

    # Load the state dict into the model
    print("Model loaded successfully.")
    return model

def clean_html(html_string):
    """A simple function to remove HTML tags from a string."""
    return re.sub(r'<[^>]+>', '', html_string)

def has_valid_short_answer(example):
    """Check if an example has at least one valid short answer."""
    if 'annotations' not in example or not example['annotations']['short_answers']:
        return False
    
    # Check if any of the short answers has non-empty text
    for sa in example['annotations']['short_answers']:
        if 'text' in sa and sa['text']:
            return True
            
    return False

class NaturalQuestionsDataset(IterableDataset):
    """An iterable dataset for Natural Questions, filtered for short answers."""
    def __init__(self, tokenizer, split='validation', max_length=1024):
        # Using the 'nq_open' configuration which is standard for QA
        self.dataset = load_dataset("natural_questions", split=split, streaming=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __iter__(self):
        for example in self.dataset:
            # We are interested in samples with a definitive short answer
            if not has_valid_short_answer(example):
                continue

            # The document HTML is the context
            context = clean_html(example['document']['html'])
            question = example['question']['text']
            
            # Find the first valid short answer
            answer = ""
            for sa in example['annotations']['short_answers']:
                if 'text' in sa and sa['text']:
                    answer = sa['text'][0]
                    break
            
            # This should not happen due to the filter, but as a safeguard
            if not answer:
                continue

            # Use chat template for formatting
            chat = [
                {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}"},
                {"role": "assistant", "content": answer}
            ]
            
            try:
                full_prompt = self.tokenizer.apply_chat_template(chat, tokenize=False)
                full_tokens = self.tokenizer.encode(full_prompt)

                inference_chat = [chat[0]]
                inference_prompt = self.tokenizer.apply_chat_template(inference_chat, tokenize=False, add_generation_prompt=True)
                inference_tokens = self.tokenizer.encode(inference_prompt)
                
                input_ids = torch.tensor(full_tokens, dtype=torch.long)
                
                target_ids = input_ids.clone()
                target_ids[:len(inference_tokens)] = -100

                # Truncate if the combined length is too long
                if len(input_ids) > self.max_length:
                    input_ids = input_ids[:self.max_length]
                    target_ids = target_ids[:self.max_length]

                yield "nq_sample", input_ids, target_ids
            except Exception:
                # Skip any samples that cause tokenization/processing errors
                continue

def get_data_loader(tokenizer, split, batch_size, max_length):
    """Returns a DataLoader for the Natural Questions dataset."""
    dataset = NaturalQuestionsDataset(tokenizer, split=split, max_length=max_length)
    return DataLoader(dataset, batch_size=batch_size, collate_fn=lambda x: x)

# --- Core Logic (copied from finetune_kq_squad.py) ---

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
    
    valid_targets = (target != ignore_index).sum().item()
    if valid_targets == 0:
        accuracy = 0.0
    else:
        accuracy = correct.sum().item() / valid_targets

    if output and tokenizer:
        print(f"Loss: {loss.item():.4f}, Accuracy: {accuracy:.2%}", flush=True)
        target_sample = target[0]
        pred_sample = predictions[0]
        answer_mask = target_sample != ignore_index
        if True:
            decoded_problem = tokenizer.decode(input[0])
            #decoded_target_answer = tokenizer.decode(target_sample)
            decoded_pred_answer = tokenizer.decode(pred_sample)
            print("--- Sample Decoded ---", flush=True)
            # Truncate long contexts for readability
            print(f"Prompt (truncated):\n{decoded_problem[-500:]}")
            print(target_sample)
            #print(f"Target: {decoded_target_answer}")
            print(f"Prediction: {decoded_pred_answer}")
            print("----------------------")
    return loss, accuracy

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

def evaluate_on_natural_questions(model, args, device):
    """
    Evaluates the model's performance on the Natural Questions validation set.
    """
    print("\n--- Starting Natural Questions Validation Evaluation ---")
    model.eval()
    
    val_loader = get_data_loader(model.tokenizer, 'validation', args.batch_size, args.max_length)
    val_iterator = iter(val_loader)

    total_loss = 0
    total_acc = 0
    num_batches = 0
    
    with torch.no_grad():
        for i in tqdm.tqdm(range(args.eval_steps), desc="Evaluating on Natural Questions"):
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
        print(f"\n--- Natural Questions Validation Results ---")
        print(f"Average Loss: {avg_loss:.4f}")
        print(f"Average Accuracy: {avg_acc:.2%}")
        print("-------------------------------------------")
        if wandb.run:
            wandb.log({"nq_val/avg_loss": avg_loss, "nq_val/avg_acc": avg_acc})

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

    evaluate_on_natural_questions(model, args, device)

    if wandb.run:
        wandb.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a finetuned model on Natural Questions.")
    parser.add_argument("--model_name", type=str, default="meta-llama/Llama-3.2-1B-Instruct", help="Hugging Face model name for the base architecture.")
    parser.add_argument("--model_weights", type=str, required=True, help="Path to the finetuned model weights (.pt file).")
    parser.add_argument("--max_length", type=int, default=2048, help="Maximum sequence length for evaluation.")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size for evaluation.")
    parser.add_argument("--eval_steps", type=int, default=200, help="Number of steps for evaluation.")
    parser.add_argument("--wandb_project", type=str, default="algorithmic_reasoning", help="Wandb project name.")
    parser.add_argument("--wandb_entity", type=str, default="transformersclub", help="Wandb entity name.")
    parser.add_argument("--wandb_name", type=str, default="eval_on_nq_squad_finetuned", help="Wandb run name.")
    
    args = parser.parse_args()
    main(args)
