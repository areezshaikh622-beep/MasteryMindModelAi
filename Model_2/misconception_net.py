import torch
import torch.nn as nn

ERROR_LABELS = [
    "Buzzword Stuffing",
    "Missing Cause-and-Effect",
    "Incomplete Steps",
    "Direct Contradiction",
]

class MisconceptionNet(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_labels: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.bigru = nn.GRU(
            embed_dim,
            hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        # hidden_dim * 2 because the GRU reads forward and backward
        self.classifier = nn.Linear(hidden_dim * 2, num_labels)

    def forward(self, input_ids):
        # input_ids: (batch, seq_len)
        x = self.dropout(self.embedding(input_ids))
        out, _ = self.bigru(x)  # (batch, seq_len, hidden_dim * 2)

        # Masked mean pooling ignores [PAD] tokens (ID 0)
        mask = (input_ids != 0).unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

        logits = self.classifier(self.dropout(pooled))
        return logits

    def predict_probs(self, input_ids):
        self.eval()
        with torch.no_grad():
            return torch.sigmoid(self.forward(input_ids))

if __name__ == "__main__":
    model = MisconceptionNet(vocab_size=5485)
    fake_ids = torch.randint(1, 5485, (4, 64))
    fake_ids[:, -8:] = 0

    logits = model(fake_ids)
    probs = torch.sigmoid(logits)
    loss = nn.BCEWithLogitsLoss()(logits, torch.zeros(4, 4))
    loss.backward()

    print("Logits shape:", logits.shape)
    print("Sample probs:", probs[0].detach())
    print("Model 2 backward pass OK!")


# returning logits from forwards - pairing with nn.BCEQQithLogitsLoss() during training,
# combines (sigmoid and binary cross-entropy in one numerically stable step)
#predicts_probs applies torch.sigmoid when you want 0.0 - 1.0 error probabilities at inference time
#masked mean pooling also keeps [pad[ tokens from dilution short sutdent explanations]]



#step two, mapping SciEntsBank and Beetle lables onto your 4 binary flags that we have initialized above, and mix in synthetic
#examples of buzzword stuffind and missing cuase-and-effect so all 4 hands get real trainign signlas 

#step 3 - train misconcpetionnet and save weights, fast trraining loop, one layer BIGRU