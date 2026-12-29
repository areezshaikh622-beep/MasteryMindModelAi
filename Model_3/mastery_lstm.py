import torch
import torch.nn as nn

class MasteryLSTM(nn.Module):
    def __init__(
        self,
        num_concepts: int,
        embed_dim: int = 32,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.num_concepts = num_concepts
        # ID 0 is reserved for sequence padding
        self.concept_embed = nn.Embedding(num_concepts + 1, embed_dim, padding_idx=0)
        # Input at step t: concept embedding + feynman_score + hint_used
        self.lstm = nn.LSTM(
            input_size=embed_dim + 2,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        # Outputs mastery probability logit for every concept 1..num_concepts
        self.head = nn.Linear(hidden_dim, num_concepts)

    def forward(self, concept_ids, scores, hints):
        # All inputs have shape (batch, seq_len)
        emb = self.concept_embed(concept_ids)
        extra = torch.stack([scores.float(), hints.float()], dim=-1)
        x = torch.cat([emb, extra], dim=-1)

        out, _ = self.lstm(x)
        logits = self.head(self.dropout(out))
        return logits  # (batch, seq_len, num_concepts)

    def predict_mastery(self, concept_ids, scores, hints):
        self.eval()
        with torch.no_grad():
            probs = torch.sigmoid(self.forward(concept_ids, scores, hints))
            return probs[:, -1, :]  # latest mastery vector across all concepts

if __name__ == "__main__":
    num_concepts = 20
    model = MasteryLSTM(num_concepts=num_concepts)

    concept_ids = torch.randint(1, num_concepts + 1, (4, 10))
    scores = torch.rand(4, 10)
    hints = torch.randint(0, 2, (4, 10)).float()

    logits = model(concept_ids, scores, hints)
    latest_mastery = model.predict_mastery(concept_ids, scores, hints)
    print("Logits shape:", logits.shape)
    print("Latest mastery shape:", latest_mastery.shape)
    print("Sample P(Mastery) first 5 concepts:", latest_mastery[0, :5].round(decimals=3))
    print("Model 3 backward pass OK!" if logits.sum().backward() is None else "")
