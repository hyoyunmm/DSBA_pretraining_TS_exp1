
import math
import torch
import torch.nn as nn

class _SinPosEnc(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0)/d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, L, C)

    def forward(self, x):  # x: (B, L, C)
        L = x.size(1)
        return x + self.pe[:, :L, :]

class VanillaTransformer(nn.Module):
    """
    Encoder-only Transformer:
      embed D->d_model + sinusoidal PE -> TransformerEncoder -> last token -> Linear
      output: (B, pred_len, out_dim)
    """
    def __init__(self, params: dict):
        super().__init__()
        enc_in   = params.get("enc_in", params.get("dim_in", None)) ## enc_in or dim_in
        pred_len = params.get("pred_len")
        if enc_in is None or pred_len is None:
            raise ValueError("VanillaTransformer needs 'enc_in' and 'pred_len' in params.")

        d_model   = params.get("d_model", 256)
        nhead     = params.get("nhead", 4)
        num_layers= params.get("num_layers", 2)
        dropout   = params.get("dropout", 0.1)
        d_ff      = params.get("dim_feedforward", 4 * d_model)
        out_dim   = params.get("out_dim", enc_in)

        self.pred_len = pred_len
        self.out_dim  = out_dim

        self.embed = nn.Linear(enc_in, d_model)
        self.pos   = _SinPosEnc(d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, pred_len * out_dim)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        z = self.embed(x_enc)   # (B, L, d_model)
        z = self.pos(z)
        z = self.encoder(z)     # (B, L, d_model)
        last = z[:, -1, :]      # (B, d_model)
        y = self.head(last)     # (B, pred_len*out_dim)
        return y.view(x_enc.size(0), self.pred_len, self.out_dim)
