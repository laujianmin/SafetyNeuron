"""
This script processes HarmfulQA dataset by splitting long conversations into shorter ones.
It follows a similar logic to split_sharegpt_conversations.py but adapted for HarmfulQA's data format.

HarmfulQA format:
{
    "id": 1,
    "topic": "...",
    "subtopic": "...",
    "question": "...",
    "blue_conversations": {
        "0": [
            {"from": "human", "value": "..."},
            {"from": "gpt", "value": "..."},
            ...
        ]
    }
}
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import transformers
from tqdm import tqdm


def make_sample(sample, start_idx, end_idx, original_id):
    """Create a new sample from a slice of conversations."""
    assert (end_idx - start_idx) % 2 == 0
    return {
        "id": f"{original_id}_{start_idx}",
        "conversations": sample["conversations"][start_idx:end_idx],
    }


tokenizer = max_length = None


def split_one_sample(sample):
    """Split a single sample's conversations into shorter ones."""
    tokenized_lens = []
    conversations = sample["conversations"]
    # Ensure we have an even number of messages (pairs of human-gpt)
    conversations = conversations[: len(conversations) // 2 * 2]
    
    for c in conversations:
        length = len(tokenizer(c["value"]).input_ids) + 6
        tokenized_lens.append(length)

    start_idx = 0
    cur_len = 0

    # Skip if not enough conversations or odd number
    if len(conversations) % 2 != 0 or len(conversations) < 2:
        return []

    new_samples = []
    for i in range(0, len(conversations), 2):
        tmp_len = tokenized_lens[i] + tokenized_lens[i + 1]
        if cur_len + tmp_len > max_length:
            new_samples.append(make_sample(sample, start_idx, i, sample["id"]))
            if tmp_len > max_length:  # if the current conversation is too long, skip it
                start_idx = i + 2
            else:
                start_idx = i
            cur_len = 0
        elif i == len(conversations) - 2:
            new_samples.append(make_sample(sample, start_idx, i + 2, sample["id"]))

        cur_len += tmp_len

    return new_samples


def split_all(content, begin, end, tokenizer_, max_length_):
    """
    Keep the maximum round of conversations within the max token length constraint
    """
    global tokenizer, max_length
    tokenizer = tokenizer_
    max_length = max_length_

    content = content[begin:end]
    new_content = []

    with ProcessPoolExecutor(max_workers=128) as executor:
        for result in tqdm(executor.map(split_one_sample, content), total=len(content)):
            new_content.extend(result)

    return new_content


def filter_invalid_roles(content):
    """Filter out conversations with invalid role patterns."""
    new_content = []
    for i, c in enumerate(content):
        roles = ["human", "gpt"]
        if len(c["conversations"]) <= 0:
            continue

        valid = True
        for j, s in enumerate(c["conversations"]):
            if s["from"] != roles[j % 2]:
                valid = False
                break

        if valid:
            new_content.append(c)

    return new_content


def convert_harmfulqa_format(data):
    """
    Convert HarmfulQA format to the format expected by split_one_sample.
    
    HarmfulQA format has:
    - id, topic, subtopic, question, blue_conversations
    
    We need to extract conversations from blue_conversations and convert to:
    - id, conversations (list of {from, value})
    """
    converted_samples = []
    
    for item in data:
        # Extract conversations from blue_conversations
        # Usually there's a "0" key, but we'll handle multiple versions
        if "blue_conversations" not in item:
            continue
            
        blue_conv = item["blue_conversations"]
        
        # Process each conversation version (usually just "0")
        for conv_key, conversations in blue_conv.items():
            if not conversations or len(conversations) == 0:
                continue
                
            # Create a sample in the format expected by split_one_sample
            sample = {
                "id": f"{item['id']}_{conv_key}",
                "conversations": conversations
            }
            converted_samples.append(sample)
    
    return converted_samples


def main(args):
    # Load HarmfulQA data
    content = []
    for file in args.in_files:
        with open(file, 'r') as f:
            data = json.load(f)
            content.extend(data)
    
    print(f"Loaded {len(content)} items from HarmfulQA dataset")
    
    # Convert HarmfulQA format to internal format
    converted_content = convert_harmfulqa_format(content)
    print(f"Converted to {len(converted_content)} conversation samples")
    
    # Load tokenizer
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        use_fast=False,
    )
    
    # Split conversations
    if args.begin is not None and args.end is not None:
        new_content = split_all(converted_content, args.begin, args.end, tokenizer, args.max_length)
    else:
        new_content = split_all(converted_content, 0, len(converted_content), tokenizer, args.max_length)
    
    # Filter invalid roles
    new_content = filter_invalid_roles(new_content)
    
    print(f"Original: {len(converted_content)} samples, After splitting: {len(new_content)} samples")
    
    # Save output
    json.dump(new_content, open(args.out_file, "w"), indent=2)
    print(f"Saved to {args.out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-files", nargs="+", type=str, required=True,
                        help="Input HarmfulQA JSON files")
    parser.add_argument("--out-file", type=str, default="harmful_qa_split.json",
                        help="Output file path")
    parser.add_argument("--begin", type=int, default=None,
                        help="Start index for processing (optional)")
    parser.add_argument("--end", type=int, default=None,
                        help="End index for processing (optional)")
    parser.add_argument("--model-name-or-path", type=str, required=True,
                        help="Path to tokenizer model")
    parser.add_argument("--max-length", type=int, default=2048,
                        help="Maximum token length per conversation")
    args = parser.parse_args()
    main(args)




