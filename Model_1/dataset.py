#download nkazi/SciEntsBank and nkazi/Beetle, buldinga  wrod pience tokenizer trained on training split format every pair of [cls] refernce_anser [sep] student answe and [sep] and output pythorch data loader maching feynmangrader

import os
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset, concatenate_datasets
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, processors

# 5-way integer labels in nkazi/SciEntsBank and nkazi/Beetle:
# 0: correct, 1: contradictory, 2: partially_correct_incomplete,
# 3: irrelevant, 4: non_domain
LABEL_TO_SCORE = {
    0: 1.0,  # correct
    1: 0.0,  # contradictory
    2: 0.5,  # partially_correct_incomplete
    3: 0.0,  # irrelevant
    4: 0.0,  # non_domain
}

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]


def build_or_load_tokenizer(
    train_ds,
    save_path: str = "models/saved_weights/tokenizer.json",
    vocab_size: int = 8000,
) -> Tokenizer:
    if os.path.exists(save_path):
        return Tokenizer.from_file(save_path)

    tokenizer = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

    trainer = trainers.WordPieceTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
    )

    def text_iterator():
        for row in train_ds:
            yield row["reference_answer"]
            yield row["student_answer"]

    tokenizer.train_from_iterator(text_iterator(), trainer=trainer)
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[
            ("[CLS]", tokenizer.token_to_id("[CLS]")),
            ("[SEP]", tokenizer.token_to_id("[SEP]")),
        ],
    )

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    tokenizer.save(save_path)
    return tokenizer


class FeynmanDataset(Dataset):
    def __init__(self, hf_split, tokenizer: Tokenizer, seq_len: int = 128):
        self.data = hf_split
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.pad_id = tokenizer.token_to_id("[PAD]")  # 0

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data[idx]
        encoded = self.tokenizer.encode(
            row["reference_answer"],
            row["student_answer"],
        )

        ids = encoded.ids[: self.seq_len]
        if len(ids) < self.seq_len:
            ids = ids + [self.pad_id] * (self.seq_len - len(ids))

        input_ids = torch.tensor(ids, dtype=torch.long)
        # Shape (1, 1, seq_len) -> DataLoader batches it to (batch, 1, 1, seq_len)
        mask = (input_ids != self.pad_id).unsqueeze(0).unsqueeze(1)
        target = torch.tensor(LABEL_TO_SCORE[row["label"]], dtype=torch.float)
        return input_ids, mask, target


def load_feynman_dataloaders(
    seq_len: int = 128,
    batch_size: int = 32,
    vocab_size: int = 8000,
):
    scients = load_dataset("nkazi/SciEntsBank")
    beetle = load_dataset("nkazi/Beetle")

    train_raw = concatenate_datasets([scients["train"], beetle["train"]])
    val_raw = concatenate_datasets([scients["test_ua"], beetle["test_ua"]])

    tokenizer = build_or_load_tokenizer(train_raw, vocab_size=vocab_size)

    train_loader = DataLoader(
        FeynmanDataset(train_raw, tokenizer, seq_len=seq_len),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        FeynmanDataset(val_raw, tokenizer, seq_len=seq_len),
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, val_loader, tokenizer


if __name__ == "__main__":
    train_loader, val_loader, tokenizer = load_feynman_dataloaders()
    input_ids, mask, targets = next(iter(train_loader))
    print("Vocab size:", tokenizer.get_vocab_size())
    print("input_ids shape:", input_ids.shape)
    print("mask shape:", mask.shape)
    print("targets shape:", targets.shape)
    print("Sample targets:", targets[:8])
