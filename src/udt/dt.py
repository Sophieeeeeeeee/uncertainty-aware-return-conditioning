import torch
from torch import nn


class DecisionTransformer(nn.Module):
    # Decision Transformer model for behavior cloning
    def __init__(self, hidden_size=64, max_timesteps=1024, *, state_dim=11, action_dim=3):
        super().__init__()
        self.embed_return = nn.Linear(1, hidden_size)
        self.embed_state = nn.Linear(state_dim, hidden_size)
        self.embed_action = nn.Linear(action_dim, hidden_size)
        self.embed_timestep = nn.Embedding(max_timesteps, hidden_size)

        layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=4,
            dim_feedforward=256,
            dropout=0.0,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)
        self.predict_action = nn.Linear(hidden_size, action_dim)

    def forward(self, states, actions, returns_to_go, timesteps, attention_mask):
        # Embed inputs and apply transformer to predict actions
        time_embedding = self.embed_timestep(timesteps)

        return_tokens = self.embed_return(returns_to_go / 1000.0) + time_embedding
        state_tokens = self.embed_state(states) + time_embedding
        action_tokens = self.embed_action(actions) + time_embedding

        tokens = torch.stack(
            (return_tokens, state_tokens, action_tokens), dim=2
        ).flatten(1, 2)

        token_count = tokens.size(1)
        causal_mask = torch.ones(
            (token_count, token_count), dtype=torch.bool, device=tokens.device
        ).triu(diagonal=1)
        padding_mask = ~attention_mask.repeat_interleave(3, dim=1)

        encoded = self.transformer(
            tokens, mask=causal_mask, src_key_padding_mask=padding_mask
        )
        return self.predict_action(encoded[:, 1::3]).tanh()