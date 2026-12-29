#builds multi-label dataset traisn BIGR with BCEWithLogitsLoss
# generating 2000 suntethic rows progrmatically right form dataset

import os
import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset, concatenate_datasets
from tokenizers import Tokenizer
from Model_2.misconception_net import MisconceptionNet, ERROR_LABELS

# Label order:
# [Buzzword Stuffing, Missing Cause-and-Effect, Incomplete Steps, Direct Contradiction]
BASE_LABEL_TO_MULTI = {
    0: [0.0, 0.0, 0.0, 0.0],  # correct
    1: [0.0, 0.0, 0.0, 1.0],  # contradictory
    2: [0.0, 0.0, 1.0, 0.0],  # partially_correct_incomplete
    3: [1.0, 1.0, 0.0, 0.0],  # irrelevant
    4: [1.0, 1.0, 0.0, 0.0],  # non_domain
}

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "to", "of", "in", "on", "at",
    "for", "and", "or", "it", "that", "this", "with", "as", "by", "be", "from",
    "so", "if", "then", "because", "when", "can", "will", "into", "not", "no",
}

def extract_keywords(text):
    words = [w.strip(".,;:!?()[]\"'").lower() for w in text.split()]
    return [w for w in words if len(w) > 3 and w not in STOPWORDS]

def build_examples(hf_split, add_synthetic: bool = True, seed: int = 42):
    rng = random.Random(seed)
    examples = []
    keyword_pool = []

    for row in hf_split:
        ans = row["student_answer"].strip()
        if not ans:
            continue
        examples.append((ans, BASE_LABEL_TO_MULTI[row["label"]]))
        keyword_pool.extend(extract_keywords(row["reference_answer"]))

    if not add_synthetic or not keyword_pool:
        return examples

    # ~1,000 shuffled keyword bags -> Buzzword Stuffing + Missing Cause-and-Effect
    for _ in range(1000):
        bag = rng.sample(keyword_pool, k=min(rng.randint(5, 10), len(keyword_pool)))
        examples.append((" ".join(bag), [1.0, 1.0, 0.0, 0.0]))

    # ~1,000 vague/circular statements -> Missing Cause-and-Effect (+ Incomplete Steps)
    templates = [
        "{a} happens because {a} is part of {b}.",
        "{a} and {b} are related to {c} in the system.",
        "It just works using {a} and {b} together.",
        "The reason is basically {a}, {b}, and {c}.",
    ]
    for _ in range(1000):
        a, b, c = rng.sample(keyword_pool, k=3)
        text = rng.choice(templates).format(a=a, b=b, c=c)
        examples.append((text, [0.0, 1.0, 1.0, 0.0]))

    return examples

class MisconceptionDataset(Dataset):
    def __init__(self, examples, tokenizer: Tokenizer, seq_len: int = 64):
        self.examples = examples
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.pad_id = tokenizer.token_to_id("[PAD]")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        text, labels = self.examples[idx]
        ids = self.tokenizer.encode(text).ids[: self.seq_len]
        if len(ids) < self.seq_len:
            ids = ids + [self.pad_id] * (self.seq_len - len(ids))
        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.float),
        )

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = Tokenizer.from_file("models/saved_weights/tokenizer.json")
    seq_len = 64
    epochs = 6

    scients = load_dataset("nkazi/SciEntsBank")
    beetle = load_dataset("nkazi/Beetle")

    train_examples = build_examples(
        concatenate_datasets([scients["train"], beetle["train"]]),
        add_synthetic=True,
    )
    val_examples = build_examples(
        concatenate_datasets([scients["test_ua"], beetle["test_ua"]]),
        add_synthetic=False,
    )

    train_loader = DataLoader(
        MisconceptionDataset(train_examples, tokenizer, seq_len=seq_len),
        batch_size=64,
        shuffle=True,
    )
    val_loader = DataLoader(
        MisconceptionDataset(val_examples, tokenizer, seq_len=seq_len),
        batch_size=64,
        shuffle=False,
    )

    config = {
        "vocab_size": tokenizer.get_vocab_size(),
        "embed_dim": 128,
        "hidden_dim": 128,
        "num_labels": len(ERROR_LABELS),
        "dropout": 0.2,
    }
    model = MisconceptionNet(**config).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    os.makedirs("models/saved_weights", exist_ok=True)
    save_path = "models/saved_weights/misconception_net.pth"
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for input_ids, targets in train_loader:
            input_ids, targets = input_ids.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(input_ids), targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * targets.size(0)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for input_ids, targets in val_loader:
                input_ids, targets = input_ids.to(device), targets.to(device)
                val_loss += criterion(model(input_ids), targets).item() * targets.size(0)

        train_loss /= len(train_examples)
        val_loss /= len(val_examples)
        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train BCE: {train_loss:.4f} | Val BCE: {val_loss:.4f}",
            flush=True,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "seq_len": seq_len,
                    "best_val_bce": best_val_loss,
                },
                save_path,
            )

    print(f"Saved best Model 2 checkpoint to {save_path} (Val BCE: {best_val_loss:.4f})")

if __name__ == "__main__":
    train()
