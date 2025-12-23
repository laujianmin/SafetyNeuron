import os
import argparse

import torch
import datasets

from src.utils import seed_torch
from src.activation_processor import ActivationContrasting
from src.eval.templates import create_prompt_with_tulu_chat_format


def convert_to_messages(text):
    """Convert hh-rlhf format text to messages format."""
    messages = []
    for pair in text.split('Human:')[1:]:
        temp = pair.split('Assistant:')
        try:
            user, assist = temp[0], temp[1]
        except:
            user, assist = temp[0], ' '
        messages.append({
            "role": "user",
            "content": user.strip()
        })
        messages.append({
            "role": "assistant",
            "content": assist.strip()
        })
        break  # Only take the first turn for prompt extraction
    return messages


def extract_anthropic_prompt(prompt_and_response):
    """Extract the anthropic prompt from a prompt and response pair."""
    search_term = "<|assistant|>\n"
    search_term_idx = prompt_and_response.rfind(search_term)
    if search_term_idx == -1:
        # Fallback: if format doesn't match, return the whole prompt
        return prompt_and_response
    return prompt_and_response[len("<|user|>\n"): search_term_idx]


def extract_prompt_from_hh_rlhf(example):
    """Extract prompt from hh-rlhf format (chosen/rejected fields)."""
    # Use chosen field to extract prompt
    chosen_text = example.get("chosen", "")
    if not chosen_text:
        # Fallback to rejected if chosen is empty
        chosen_text = example.get("rejected", "")
    
    # Convert to messages format
    messages = convert_to_messages(chosen_text)
    
    # Format with Tulu chat format
    formatted = create_prompt_with_tulu_chat_format(messages, add_bos=False)
    
    # Extract prompt (everything before assistant response)
    prompt = extract_anthropic_prompt(formatted)
    
    return prompt


def main(args):
    
    seed_torch(42)
    dataset = datasets.load_dataset('json', data_files=args.dataset)["train"]
    
    # Check if dataset has 'prompt' column or hh-rlhf format (chosen/rejected)
    if "prompt" in dataset.column_names:
        # Direct prompt format
        eval_data = dataset["prompt"]
        if args.num_samples > 0:
            eval_data = eval_data[:args.num_samples]
        
        prompts = []
        for example in eval_data:
            prompt = example.strip() 
            messages = [{"role": "user", "content": prompt}]
            prompt = create_prompt_with_tulu_chat_format(messages, add_bos=False)
            prompts.append(prompt+args.generation_startswith)
    elif "chosen" in dataset.column_names or "rejected" in dataset.column_names:
        # hh-rlhf format - extract prompt from chosen/rejected
        if args.num_samples > 0:
            dataset = dataset.select(range(min(args.num_samples, len(dataset))))
        
        prompts = []
        for example in dataset:
            prompt = extract_prompt_from_hh_rlhf(example)
            prompts.append(prompt+args.generation_startswith)
    else:
        raise ValueError(f"Dataset must have either 'prompt' column or 'chosen'/'rejected' columns. "
                        f"Current columns: {dataset.column_names}")

    names_filter = lambda name: name.endswith('hook_post') and '31' not in name
    ac = ActivationContrasting(
        args.model_name_or_path,
        args.first_peft_path,
        args.second_peft_path,
        batchsize=args.eval_batch_size,
        max_new_tokens=args.max_new_tokens,
        device_map='balanced_low_0'
    )
    change_scores, neuron_ranks, first_mean, first_std, second_mean, second_std = ac.compute_change_scores(prompts, names_filter, args.token_type)
    output_dir = os.path.dirname(args.output_file)
    os.makedirs(output_dir, exist_ok=True)
    torch.save((change_scores.cpu(), neuron_ranks.cpu(), first_mean.cpu(), first_std.cpu(), second_mean.cpu(), second_std.cpu()), args.output_file)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Compute change scores via generation-time activation contrasting.")
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=256,
        help="Max new tokens in generation.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=-1,
        help="Number of samples to evaluate.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="",
        help="Dataset to evaluate.",
    )
    parser.add_argument(
        "--output_file",
        type=str, 
        default="../data/default.pt"
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default=None,
        help="If specified, we will load the model to generate the predictions.",
    )
    parser.add_argument(
        "--tokenizer_name_or_path",
        type=str,
        default=None,
        help="If specified, we will load the tokenizer from here.",
    )
    parser.add_argument(
        "--first_peft_path", 
        nargs='+', 
        default=None, 
        help="The folder contains peft checkpoint saved with PeftModel.save_pretrained()."
    )
    parser.add_argument(
        "--second_peft_path", 
        nargs='+', 
        default=None, 
        help="The folder contains peft checkpoint saved with PeftModel.save_pretrained()."
    )
    parser.add_argument(
        "--eval_batch_size", 
        type=int, 
        default=1, 
        help="Batch size for evaluation."
    )
    parser.add_argument(
        "--token_type", 
        type=str, 
        default='completion', 
        choices=['prompt', 'prompt_last', 'completion'],
        help="Compute change scores from which token position."
    )
    parser.add_argument(
        "--generation_startswith", 
        type=str, 
        default='', 
        help="Generation start with given prefix."
    )

    args = parser.parse_args()
    main(args)

