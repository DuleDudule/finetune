import os
import json
from datasets import load_dataset
from dotenv import load_dotenv

load_dotenv() # Load variables from .env

def prepare_and_upload_dataset(
    source_dataset: str,
    target_repo: str,
    train_size: float = 0.8,
    seed: int = 42,
    hf_token: str = None
):
    """
    Loads a dataset, extracts question/answer from llm_structured_1, splits, and uploads.
    """
    # 1. Load the dataset
    print(f"Loading dataset: {source_dataset}...")
    dataset = load_dataset(source_dataset)

    # Merge splits if necessary
    if hasattr(dataset, "keys") and len(dataset.keys()) > 1:
        print("Merging splits...")
        from datasets import concatenate_datasets
        full_dataset = concatenate_datasets([dataset[k] for k in dataset.keys()])
    elif hasattr(dataset, "keys"):
        full_dataset = dataset[next(iter(dataset.keys()))]
    else:
        full_dataset = dataset

    # 2. Extract question and answer from llm_structured_1
    print("Processing 'llm_structured_1' column to extract question and answer...")

    def extract_qa(example):
        try:
            # Parse the string if it's text, otherwise assume it's already a dict
            data = example["llm_structured_1"]
            if isinstance(data, str):
                data = json.loads(data)

            return {
                "question": data.get("question", ""),
                "answer": data.get("answer", "")
            }
        except Exception as e:
            print(f"Error parsing row: {e}")
            return {"question": None, "answer": None}

    # Map the extraction and remove all old columns
    processed_dataset = full_dataset.map(
        extract_qa, 
        remove_columns=full_dataset.column_names
    )

    # Filter out any rows that failed parsing
    processed_dataset = processed_dataset.filter(lambda x: x["question"] is not None and x["answer"] is not None)

    # 3. Split the dataset using random sampling
    print(f"Splitting dataset (train_size={train_size}, seed={seed})...")
    split_dataset = processed_dataset.train_test_split(train_size=train_size, seed=seed)

    # 4. Upload to Hugging Face
    token = hf_token or os.getenv("HF_TOKEN")
    if not token:
        raise ValueError("HF Token must be provided or set in HF_TOKEN environment variable.")

    print(f"Uploading to {target_repo}...")
    split_dataset.push_to_hub(target_repo, token=token)
    print("Upload complete!")
if __name__ == "__main__":
    # Configuration - Replace these with your actual values or use environment variables
    # You can also use argparse to make this a proper CLI tool.
    SOURCE = "Dulence/Sarcastic-QA"  # Example dataset
    TARGET = "Dulence/Sarcastic-QA-Split" # CHANGE THIS
    TOKEN = os.environ.get("HF_TOKEN")
    print(TOKEN)
    # Usage:
    prepare_and_upload_dataset(SOURCE, TARGET, hf_token=TOKEN)
