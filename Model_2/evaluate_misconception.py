import torch
from torch.utils.data import DataLoader
from datasets import load_dataset, concatenate_datasets
from tokenizers import Tokenizer
from Model_2.misconception_net import MisconceptionNet, ERROR_LABELS
from Model_2.train_misconception import MisconceptionDataset, build_examples

def evaluate_labels(model, loader, device, threshold: float = 0.5):
    model.eval()
    all_probs = []
    all_targets = []

    with torch.no_grad():
        for input_ids, targets in loader:
            probs = torch.sigmoid(model(input_ids.to(device))).cpu()
            all_probs.append(probs)
            all_targets.append(targets)

    probs = torch.cat(all_probs)
    targets = torch.cat(all_targets)
    preds = (probs >= threshold).float()

    print(f"Per-label results on test_ua (threshold={threshold}):")
    for i, name in enumerate(ERROR_LABELS):
        p = preds[:, i]
        t = targets[:, i]
        acc = (p == t).float().mean().item()
        tp = ((p == 1) & (t == 1)).sum().item()
        fp = ((p == 1) & (t == 0)).sum().item()
        fn = ((p == 0) & (t == 1)).sum().item()
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        pos_rate = t.mean().item()
        print(f"  {name:24s} | Acc: {acc:.3f} | F1: {f1:.3f} | Pos rate: {pos_rate:.3f}")

def check_samples(model, tokenizer, seq_len, device):
    pad_id = tokenizer.token_to_id("[PAD]")
    samples = [
        ("Good explanation", "Current only keeps moving if there is a complete closed path connecting both ends of the battery."),
        ("Buzzword stuffing", "Voltage resistance ohm parallel series battery electron circuit power current."),
        ("Contradiction", "Breaking the wire open makes electricity flow faster because charge escapes the loop."),
    ]
    print("\nSample terminal checks:")
    for label, text in samples:
        ids = tokenizer.encode(text).ids[:seq_len]
        if len(ids) < seq_len:
            ids = ids + [pad_id] * (seq_len - len(ids))
        tensor = torch.tensor([ids], dtype=torch.long, device=device)
        probs = model.predict_probs(tensor)[0].cpu().tolist()
        formatted = ", ".join(f"{name}: {p:.3f}" for name, p in zip(ERROR_LABELS, probs))
        print(f"  {label:18s} -> {formatted}")

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(
        "models/saved_weights/misconception_net.pth",
        map_location=device,
        weights_only=True,
    )
    tokenizer = Tokenizer.from_file("models/saved_weights/tokenizer.json")
    seq_len = ckpt["seq_len"]

    model = MisconceptionNet(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    scients = load_dataset("nkazi/SciEntsBank")
    beetle = load_dataset("nkazi/Beetle")
    val_examples = build_examples(
        concatenate_datasets([scients["test_ua"], beetle["test_ua"]]),
        add_synthetic=False,
    )
    val_loader = DataLoader(
        MisconceptionDataset(val_examples, tokenizer, seq_len=seq_len),
        batch_size=64,
        shuffle=False,
    )

    evaluate_labels(model, val_loader, device)
    check_samples(model, tokenizer, seq_len, device)
