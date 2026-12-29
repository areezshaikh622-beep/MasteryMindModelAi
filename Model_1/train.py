import os
import time
import torch
import torch.nn as nn
from Model_1.fyenmind_grader import FeynmanGrader
from Model_1.dataset import load_feynman_dataloaders


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_abs_err = 0.0
    total_items = 0

    with torch.no_grad():
        for input_ids, mask, targets in loader:
            input_ids = input_ids.to(device)
            mask = mask.to(device)
            targets = targets.to(device)

            preds = model(input_ids, mask)
            loss = criterion(preds, targets)

            batch_n = targets.size(0)
            total_loss += loss.item() * batch_n
            total_abs_err += torch.abs(preds - targets).sum().item()
            total_items += batch_n

    return total_loss / total_items, total_abs_err / total_items


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training on:", device, flush=True)

    seq_len = 64
    batch_size = 32
    epochs = 5

    print("Loading datasets...", flush=True)
    train_loader, val_loader, tokenizer = load_feynman_dataloaders(
        seq_len=seq_len,
        batch_size=batch_size,
    )
    vocab_size = tokenizer.get_vocab_size()
    total_batches = len(train_loader)
    print(f"Ready: {total_batches} train batches per epoch", flush=True)

    config = {
        "vocab_size": vocab_size,
        "seq_len": seq_len,
        "d_model": 128,
        "n_layers": 3,
        "h": 4,
        "d_ff": 256,
        "dropout": 0.15,
    }

    model = FeynmanGrader(**config).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)

    os.makedirs("models/saved_weights", exist_ok=True)
    save_path = "models/saved_weights/feynman_grader.pth"
    best_val_mse = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        t0 = time.time()

        for batch_idx, (input_ids, mask, targets) in enumerate(train_loader, start=1):
            input_ids = input_ids.to(device)
            mask = mask.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            preds = model(input_ids, mask)
            loss = criterion(preds, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            batch_n = targets.size(0)
            running_loss += loss.item() * batch_n
            seen += batch_n

            if batch_idx == 1 or batch_idx % 25 == 0 or batch_idx == total_batches:
                elapsed = time.time() - t0
                print(
                    f"  Epoch {epoch:02d} | Batch {batch_idx:03d}/{total_batches} | "
                    f"Running MSE: {running_loss / seen:.4f} | {elapsed:.1f}s",
                    flush=True,
                )

        train_mse = running_loss / seen
        val_mse, val_mae = evaluate(model, val_loader, criterion, device)
        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train MSE: {train_mse:.4f} | "
            f"Val MSE: {val_mse:.4f} | "
            f"Val MAE: {val_mae:.4f}",
            flush=True,
        )

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "best_val_mse": best_val_mse,
                },
                save_path,
            )

    print(f"Done. Best Val MSE: {best_val_mse:.4f} saved to {save_path}", flush=True)


if __name__ == "__main__":
    train()
