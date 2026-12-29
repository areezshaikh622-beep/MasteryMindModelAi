import torch
import torch.nn as nn
import math


class InputEmbeddings(nn.Module):

    # dimentions of vector - d_model
    # vocab size - vocab_size

    def __init__(self,d_model:int, vocab_size: int):
        super().__init__()
        self.d_model = d_model
        self.vocab_sizs = vocab_size

        #making the chart
        self.embedding = nn.Embedding(vocab_size, d_model)

    #get positional 512 vecotrs for each words based on the batch
    def forward(self, x):
        return self.embedding(x) * math.sqrt(self.d_model)

class PositionalEncoding(nn.Module):
    # we give the d_model to show we need a 512 vector size
    #dropout - variable that makes model less overfit
    #seq_len - max length of sentence

    def __init__(self, d_model: int, seq_len: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.dropout = nn.Dropout(dropout)

        #creating the postiional embedding
        positional_encoding = torch.zeros(seq_len, d_model)

        #creating vector of shape (seq_len, 1)
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)

        #denominator of the Position Encoding Formula
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        #numberator of the formula POsitional Encoding

        #applying sin to even [position]
        positional_encoding[:, 0::2] = torch.sin(position * div_term)

        #apply cos to odd position
        positional_encoding[:, 1::2] = torch.cos(position * div_term)

        #add batch dimension to tensor
        positional_encoding = positional_encoding.unsqueeze(0)

        #buffer - if wanting to have tensor keep insdie module not as parameter but wants to be saved
        self.register_buffer('positional_encoding', positional_encoding)

    def forward(self, x):

        #tell model don't learn this positional encoding as they are fixed
        x = x + (self.positional_encoding[:, :x.shape[1], :]).requires_grad_(False)
        return self.dropout(x)



class LayerNormalization(nn.Module):
    def __init__(self, eps: float = 10**-6):
        super().__init__()

        #if sigma in denominator is 0 or close to x the value will be very big or undefined
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(1)) # multiplied
        self.bias = nn.Parameter(torch.zeros(1)) # addition

    def forward(self, x):

        #using keepDIm so dimention is kept if cancellation occurs
        mean = x.mean(dim = -1, keepdim=True)
        std = x.std(dim = -1, keepdim = True)
        return self.alpha * (x - mean) / (std + self.eps) + self.bias

#Feed forward Using this Formula - max(0, xW1 + b1)W2 + b2
class FeedForwardblock(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()

        #mapping input from 512 -> 2048

        self.d_model = d_model
        self.d_ff = d_ff
        self.linear_2 = nn.Linear(d_ff, d_model)
        self.linear_1 = nn.Linear(d_model, d_ff) # w1 and b1

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear_2(self.dropout(torch.relu(self.linear_1(x))))

class MultiHeadAttentionBlock(nn.Module):
    def __init__(self, d_model: int, h: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.h = h
        self.dropout = dropout
        assert d_model % h == 0, "D_model is not divisible by h"

        self.d_k = d_model // h
        self.w_q = nn.Linear(d_model, d_model) #wq
        self.w_k = nn.Linear(d_model, d_model) #wk
        self.w_v = nn.Linear(d_model, d_model) #wv
        self.w_o = nn.Linear(d_model, d_model) #Wo
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def attention(query, key, value, mask, dropout: nn.Dropout):
        d_k = query.shape[-1]

        attention_scores = (query @ key.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            attention_scores.masked_fill_(mask == 0, -1e9)
        attention_scores = attention_scores.softmax(dim = -1)
        if dropout is not None:
            attention_scores = dropout(attention_scores)

        return (attention_scores @ value), attention_scores

    def forward(self, q, k, v, mask):
        query = self.w_q(q) # (Batch, Seq_len, d_model) --> (Batch, seq_len, d_model)
        key = self.w_k(k) # (Batch, Seq_len, d_model) --> (Batch, seq_len, d_model)
        value = self.w_v(v) # (Batch, Seq_len, d_model) --> (Batch, seq_len, d_model)

        # (Batch, Seq_len, d_model) --> (Batch, seq_len, h, d_k) --> (Batch, seq_len, d_k)
        query = query.view(query.shape[0], query.shape[1], self.h, self.d_k).transpose(1, 2)
        key = key.view(key.shape[0], key.shape[1], self.h, self.d_k).transpose(1, 2)
        value = value.view(value.shape[0], value.shape[1], self.h, self.d_k).transpose(1, 2)

        x, self.attention_scores = MultiHeadAttentionBlock.attention(query, key, value, mask, self.dropout)

        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.h * self.d_k)

        return self.w_o(x)

class ResidualConnection(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization()

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))


class EncoderBlock(nn.Module):
    def __init__(self, self_attention_block: MultiHeadAttentionBlock, feed_forward_block: FeedForwardblock, dropout: float):
        super().__init__()
        self.self_attention_block = self_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connections = nn.ModuleList([ResidualConnection(dropout) for _ in range(2)])

    def forward(self, x, src_mask):
        x = self.residual_connections[0](x, lambda x: self.self_attention_block(x, x, x, src_mask))
        x = self.residual_connections[1](x, self.feed_forward_block)
        return x


class Encoder(nn.Module):
    def __init__(self, layers: nn.ModuleList):
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization()

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


#wrapper + regression head
# - connectiosn all separead buidling blocks into one model

#connects all teh building blocks into all connected with each otehr


class FeynmanGrader(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int = 512,
        n_layers: int = 6,
        h: int = 8,
        d_ff: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embeddings = InputEmbeddings(d_model, vocab_size)
        self.pos_encoding = PositionalEncoding(d_model, seq_len, dropout)

        encoder_blocks = nn.ModuleList([
            EncoderBlock(
                MultiHeadAttentionBlock(d_model, h, dropout),
                FeedForwardblock(d_model, d_ff, dropout),
                dropout,
            )
            for _ in range(n_layers)
        ])
        self.encoder = Encoder(encoder_blocks)
        self.regression_head = nn.Linear(d_model, 1)

    def forward(self, x, mask=None):
        x = self.embeddings(x)
        x = self.pos_encoding(x)
        x = self.encoder(x, mask)
        cls_output = x[:, 0, :]
        score = torch.sigmoid(self.regression_head(cls_output))
        return score.squeeze(-1)


#simulation toy data

