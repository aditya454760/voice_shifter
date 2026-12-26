"""Optional dynamic int8 packing for short CPU trials."""
import torch


class Compact(torch.nn.Module):
    def __init__(self,m):
        super().__init__()
        m=m.float()
        m.qconfig=torch.ao.quantization.default_dynamic_qconfig
        self.q=torch.ao.nn.quantized.dynamic.Linear.from_float(m)
    def forward(self,x):
        return self.q(x.float()).to(x.dtype)
def compact(m):
    for n,c in list(m.named_children()):
        if type(c)==torch.nn.Linear and c.weight.numel()>=262144:
            setattr(m,n,Compact(c))
        else:compact(c)


def pack(model):
    for name in ("base_lm", "residual_lm", "feat_decoder", "feat_encoder"):
        compact(getattr(model.tts_model, name))
