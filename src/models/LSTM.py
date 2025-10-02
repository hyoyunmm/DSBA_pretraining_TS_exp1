
import torch
import torch.nn as nn

class VanillaLSTM(nn.Module):
    """
    Encoder-only LSTM:
      x_enc: (B, L, D=enc_in) -> last hidden -> Linear -> (B, pred_len, out_dim)
    """
    def __init__(self, params: dict):
        super().__init__()
        enc_in   = params.get("enc_in", params.get("dim_in", None)) ## enc_in or dim_in
        pred_len = params.get("pred_len")
        if enc_in is None or pred_len is None:
            raise ValueError("VanillaLSTM needs 'enc_in' and 'pred_len' in params.")

        d_model    = params.get("d_model", 128)
        num_layers = params.get("num_layers", 2)
        dropout    = params.get("dropout", 0.1)
        out_dim    = params.get("out_dim", enc_in)

        self.pred_len = pred_len
        self.out_dim  = out_dim

        self.lstm = nn.LSTM(
            input_size  = enc_in,
            hidden_size = d_model,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0
        )
        self.head = nn.Linear(d_model, pred_len * out_dim)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        h, _ = self.lstm(x_enc)      # (B, L, d_model)
        last = h[:, -1, :]           # (B, d_model)
        y = self.head(last)          # (B, pred_len*out_dim)
        return y.view(x_enc.size(0), self.pred_len, self.out_dim)
