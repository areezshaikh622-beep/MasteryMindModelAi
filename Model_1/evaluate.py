import torch
from torch.utils.data import DataLoader
from datasets import load_dataset, concatenate_datasets
from tokenizers import Tokenizer
from Model_1.fyenmind_grader import FeynmanGrader
from Model_1.dataset import FeynmanDataset, LABEL_TO_SCORE


def score_split(model, hf_split, tokenizer, seq_len, device):
    ds = FeynmanDataset(hf_split, tokenizer, seq_len=seq_len)
    loader = DataLoader(ds, batch_size=32, shuffle=False)

    all_preds = []
    all_targets = []
    model.eval()
    with torch.no_grad():
        for input_ids, mask, targets in loader:
            preds = model(input_ids.to(device), mask.to(device)).cpu()
            all_preds.append(preds)
            all_targets.append(targets)

    preds = torch.cat(all_preds)
    targets = torch.cat(all_targets)
    mse = torch.mean((preds - targets) ** 2).item()
    mae = torch.mean(torch.abs(preds - targets)).item()

    pred_centered = preds - preds.mean()
    targ_centered = targets - targets.mean()
    denom = pred_centered.norm() * targ_centered.norm()
    pearson = (torch.dot(pred_centered, targ_centered) / denom).item() if denom > 0 else 0.0
    return mse, mae, pearson, preds.min().item(), preds.max().item()


def predict_pair(model, tokenizer, reference, student_answer, seq_len, device):
    pad_id = tokenizer.token_to_id("[PAD]")
    ids = tokenizer.encode(reference, student_answer).ids[:seq_len]
    if len(ids) < seq_len:
        ids = ids + [pad_id] * (seq_len - len(ids))
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    mask = (input_ids != pad_id).unsqueeze(1).unsqueeze(2)
    with torch.no_grad():
        return model(input_ids, mask).item()


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(
        "models/saved_weights/feynman_grader.pth",
        map_location=device,
        weights_only=True,
    )
    config = ckpt["config"]
    tokenizer = Tokenizer.from_file("models/saved_weights/tokenizer.json")

    model = FeynmanGrader(**config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    scients = load_dataset("nkazi/SciEntsBank")
    beetle = load_dataset("nkazi/Beetle")

    for name, split in [
        ("Unseen Answers (test_ua)", concatenate_datasets([scients["test_ua"], beetle["test_ua"]])),
        ("Unseen Questions (test_uq)", concatenate_datasets([scients["test_uq"], beetle["test_uq"]])),
        ("Unseen Domains (test_ud)", scients["test_ud"]),
    ]:
        mse, mae, r, lo, hi = score_split(model, split, tokenizer, config["seq_len"], device)
        print(f"{name:28s} | MSE: {mse:.4f} | MAE: {mae:.4f} | r: {r:.3f} | range: [{lo:.3f}, {hi:.3f}]")

    ref = "An electric circuit needs a closed loop so charge can flow continuously from the battery and back."
    samples = [
        ("Good explanation", "Current only keeps moving if there is a complete closed path connecting both ends of the battery."),
        ("Buzzword stuffing", "Voltage resistance ohm parallel series battery electron circuit power current."),
        ("Contradiction", "Breaking the wire open makes electricity flow faster because charge escapes the loop."),
    ]
    print("\nSample terminal checks:")
    for label, text in samples:
        s = predict_pair(model, tokenizer, ref, text, config["seq_len"], device)
        print(f"  {label:18s} -> {s:.3f}")
