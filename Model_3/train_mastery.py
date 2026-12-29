import csv
import os
import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from Model_3.mastery_lstm import MasteryLSTM

def load_assistments_if_present(raw_dir: str = "data/raw", num_concepts: int = 20, max_len: int = 30):
    if not os.path.isdir(raw_dir):
        return None
    csv_files = [
        os.path.join(raw_dir, f)
        for f in os.listdir(raw_dir)
        if f.lower().endswith(".csv") and "assist" in f.lower()
    ]
    if not csv_files:
        return None

    by_student = {}
    skill_map = {}
    with open(csv_files[0], newline="", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            uid = row.get("user_id")
            skill = row.get("skill_id") or row.get("skill_name")
            correct = row.get("correct")
            if not uid or not skill or correct not in ("0", "1", "0.0", "1.0"):
                continue
            if skill not in skill_map:
                if len(skill_map) >= num_concepts:
                    continue
                skill_map[skill] = len(skill_map) + 1
            hint_val = float(row.get("hint_count") or 0) > 0
            by_student.setdefault(uid, []).append(
                (skill_map[skill], float(correct), 1.0 if hint_val else 0.0)
            )

    sequences = [seq[:max_len] for seq in by_student.values() if len(seq) >= 4]
    return sequences if sequences else None

def generate_simulated_sequences(
    n_students: int = 1600,
    num_concepts: int = 20,
    seq_len: int = 24,
    seed: int = 42,
):
    rng = random.Random(seed)
    sequences = []

    for _ in range(n_students):
        ability = rng.uniform(-0.8, 0.8)
        mastery = [max(0.05, min(0.95, 0.25 + 0.15 * ability + rng.uniform(-0.1, 0.1))) for _ in range(num_concepts)]
        seq = []
        current = rng.randint(0, num_concepts - 1)

        for _ in range(seq_len):
            if rng.random() < 0.35:
                current = (current + rng.choice([1, 2, -1])) % num_concepts
            p_know = mastery[current]
            hint = 1.0 if (p_know < 0.55 and rng.random() < 0.65) else 0.0
            effective_p = min(0.98, p_know + (0.12 if hint > 0 else 0.0))
            correct = 1.0 if rng.random() < effective_p else 0.0
            score = round(min(1.0, max(0.0, correct * rng.uniform(0.75, 1.0) + (1.0 - correct) * rng.uniform(0.0, 0.45))), 3)

            seq.append((current + 1, score, hint, correct))

            # Update mastery: unassisted recall boosts skill more than hinted recall
            gain = (0.16 if hint == 0.0 else 0.07) if correct == 1.0 else 0.03
            mastery[current] = min(0.98, mastery[current] + gain)
            # Slight prerequisite transfer to next concept
            nxt = (current + 1) % num_concepts
            mastery[nxt] = min(0.98, mastery[nxt] + 0.25 * gain)
            # Mild decay on untouched concepts
            for k in range(num_concepts):
                if k != current:
                    mastery[k] = max(0.05, mastery[k] - 0.004)

        sequences.append(seq)
    return sequences

class MasteryDataset(Dataset):
    def __init__(self, sequences, max_len: int = 24):
        self.sequences = sequences
        self.max_len = max_len

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx][: self.max_len]
        pad_n = self.max_len - len(seq)

        c_ids = [step[0] for step in seq] + [0] * pad_n
        scores = [step[1] for step in seq] + [0.0] * pad_n
        hints = [step[2] for step in seq] + [0.0] * pad_n
        targets = [step[3] if len(step) == 4 else step[1] for step in seq] + [0.0] * pad_n

        return (
            torch.tensor(c_ids, dtype=torch.long),
            torch.tensor(scores, dtype=torch.float),
            torch.tensor(hints, dtype=torch.float),
            torch.tensor(targets, dtype=torch.float),
        )

def next_step_loss_and_metrics(logits, concept_ids, targets):
    # Predict step t+1 outcome for concept_ids[:, 1:] using hidden state at step t (logits[:, :-1, :])
    pred_logits = logits[:, :-1, :]
    next_concepts = concept_ids[:, 1:]
    next_targets = targets[:, 1:]

    valid = next_concepts > 0
    gather_idx = (next_concepts - 1).clamp(min=0).unsqueeze(-1)
    chosen_logits = pred_logits.gather(-1, gather_idx).squeeze(-1)

    loss = nn.functional.binary_cross_entropy_with_logits(
        chosen_logits[valid],
        next_targets[valid],
    )
    probs = torch.sigmoid(chosen_logits[valid])
    acc = ((probs >= 0.5).float() == next_targets[valid]).float().mean().item()
    return loss, acc, probs.detach(), next_targets[valid].detach()

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_concepts = 20
    max_len = 24
    epochs = 8

    assist = load_assistments_if_present(num_concepts=num_concepts, max_len=max_len)
    if assist is not None:
        source_name = "ASSISTments CSV"
        sequences = assist
    else:
        source_name = "Simulated DKT sequences (no ASSISTments CSV in data/raw/)"
        sequences = generate_simulated_sequences(num_concepts=num_concepts, seq_len=max_len)

    split = int(0.8 * len(sequences))
    train_loader = DataLoader(MasteryDataset(sequences[:split], max_len), batch_size=64, shuffle=True)
    val_loader = DataLoader(MasteryDataset(sequences[split:], max_len), batch_size=64, shuffle=False)

    config = {
        "num_concepts": num_concepts,
        "embed_dim": 32,
        "hidden_dim": 64,
        "num_layers": 1,
        "dropout": 0.2,
    }
    model = MasteryLSTM(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)

    os.makedirs("models/saved_weights", exist_ok=True)
    save_path = "models/saved_weights/mastery_lstm.pth"
    best_val_bce = float("inf")

    print(f"Data source: {source_name} | Train: {split} | Val: {len(sequences) - split}", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        train_bce = 0.0
        for c_ids, scores, hints, targets in train_loader:
            c_ids, scores, hints, targets = (
                c_ids.to(device),
                scores.to(device),
                hints.to(device),
                targets.to(device),
            )
            optimizer.zero_grad()
            logits = model(c_ids, scores, hints)
            loss, _, _, _ = next_step_loss_and_metrics(logits, c_ids, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_bce += loss.item()

        model.eval()
        val_bce = 0.0
        val_acc = 0.0
        with torch.no_grad():
            for c_ids, scores, hints, targets in val_loader:
                c_ids, scores, hints, targets = (
                    c_ids.to(device),
                    scores.to(device),
                    hints.to(device),
                    targets.to(device),
                )
                logits = model(c_ids, scores, hints)
                loss, acc, _, _ = next_step_loss_and_metrics(logits, c_ids, targets)
                val_bce += loss.item()
                val_acc += acc

        train_bce /= len(train_loader)
        val_bce /= len(val_loader)
        val_acc /= len(val_loader)
        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train BCE: {train_bce:.4f} | "
            f"Val BCE: {val_bce:.4f} | "
            f"Next-Step Acc: {val_acc:.3f}",
            flush=True,
        )

        if val_bce < best_val_bce:
            best_val_bce = val_bce
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "data_source": source_name,
                    "best_val_bce": best_val_bce,
                },
                save_path,
            )

    # Sanity check: repeated high unassisted scores vs repeated low hinted scores on concept 3
    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True)["model_state_dict"])
    strong = model.predict_mastery(
        torch.tensor([[3, 3, 3, 3, 3]], device=device),
        torch.tensor([[0.85, 0.90, 0.92, 0.95, 0.96]], device=device),
        torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0]], device=device),
    )[0, 2].item()
    weak = model.predict_mastery(
        torch.tensor([[3, 3, 3, 3, 3]], device=device),
        torch.tensor([[0.20, 0.15, 0.30, 0.25, 0.20]], device=device),
        torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0]], device=device),
    )[0, 2].item()
    print(f"\nConcept 3 P(Mastery) -> Strong unassisted: {strong:.3f} | Weak hinted: {weak:.3f}")
    print(f"Saved best Model 3 checkpoint to {save_path}")

if __name__ == "__main__":
    train()
