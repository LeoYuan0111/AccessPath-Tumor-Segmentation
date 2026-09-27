#!/usr/bin/env python3
"""The frozen feature extractor: UNI2-h across K GPUs, with color augmentation on the GPU.

    svc  = Uni2Service(devices=[0, 1, 2, 3])
    emb  = svc.embed(tiles_u8, aug=params)               # [N, 1536]      tiles: uint8 [N, 224, 224, 3]
    toks = svc.embed(tiles_u8, tokens=True, aug=params)  # [N, 256, 1536] patch tokens

"""
import os
import sys
import threading

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

CKPT = C.UNI2_CKPT
N_PREFIX = 9        # 1 CLS + 8 register tokens
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
# Ruifrok-Johnston H&E&DAB stain matrix (rows = stain RGB vectors)
_RGB_FROM_HED = torch.tensor([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]])
_HED_FROM_RGB = torch.linalg.inv(_RGB_FROM_HED)


# UNI2-h is a ViT-giant/14 with 8 register tokens and a SwiGLU MLP. These are its architecture hyper-parameters.
UNI2H = dict(img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5, embed_dim=1536,
             mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True, reg_tokens=8,
             dynamic_img_size=True)


def _load_state_dict(model, ckpt):
    """Accept the shapes a pathology backbone checkpoint actually arrives in."""
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("model_state_dict", sd.get("state_dict", sd))
    sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
    if any(k.startswith("backbone.") for k in sd):
        sd = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    real = [k for k in missing if not k.endswith(("decision_threshold",))]
    if len(real) > len(sd) // 2:
        raise SystemExit(
            f"\n{ckpt}\n  does not look like a UNI2-h backbone: {len(real)} of "
            f"{len(list(model.state_dict()))} tensors were not found in it.\n"
            f"  $UNI2_CKPT must point at the frozen FEATURE EXTRACTOR (about 2.7 GB), not at a "
            f"trained head.\n")
    return model


def _build_backbone(device):
    """One frozen UNI2-h replica on `device`.

    With $UNI2_CKPT set, the weights are loaded from that local file and nothing touches the network.
    Without it, the weights are pulled from the Hugging Face hub, which needs an
    account with access to the gated repository."""
    import timm
    if os.path.exists(CKPT):
        model = timm.create_model("vit_giant_patch14_224", pretrained=False,
                                  mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU, **UNI2H)
        _load_state_dict(model, CKPT)
    else:
        model = timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True,
                                  mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU, **UNI2H)
    bb = model.to(device, memory_format=torch.channels_last).eval()
    for p in bb.parameters():
        p.requires_grad = False
    return bb


# --------------------------------------------------------------------------- GPU color ops
def _rgb2lab(x):
    """x [b,3,H,W] in [0,1] sRGB -> CIELAB (D65). Standard convention (L 0..100)."""
    def inv(c):
        return torch.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    r, g, b = inv(x[:, 0]), inv(x[:, 1]), inv(x[:, 2])
    X = (r * 0.4124 + g * 0.3576 + b * 0.1805) / 0.95047
    Y = (r * 0.2126 + g * 0.7152 + b * 0.0722)
    Z = (r * 0.0193 + g * 0.1192 + b * 0.9505) / 1.08883
    def f(t):
        return torch.where(t > 0.008856, t.clamp(min=1e-6) ** (1.0 / 3.0), 7.787 * t + 16.0 / 116.0)
    fx, fy, fz = f(X), f(Y), f(Z)
    return torch.stack([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)], 1)


def _lab2rgb(lab):
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    fy = (L + 16) / 116; fx = fy + a / 500; fz = fy - b / 200
    def fi(t):
        t3 = t ** 3
        return torch.where(t3 > 0.008856, t3, (t - 16.0 / 116.0) / 7.787)
    X = fi(fx) * 0.95047; Y = fi(fy); Z = fi(fz) * 1.08883
    r = X * 3.2406 - Y * 1.5372 - Z * 0.4986
    g = -X * 0.9689 + Y * 1.8758 + Z * 0.0415
    bb = X * 0.0557 - Y * 0.2040 + Z * 1.0570
    def f(c):
        c = c.clamp(min=0.0)
        return torch.where(c > 0.0031308, 1.055 * c ** (1.0 / 2.4) - 0.055, 12.92 * c)
    return torch.clamp(torch.stack([f(r), f(g), f(bb)], 1), 0.0, 1.0)


class Uni2Service:
    def __init__(self, devices=(0,), ckpt=CKPT, micro=128):
        self.devices = [torch.device(f"cuda:{d}" if isinstance(d, int) else d) for d in devices]
        self.micro = micro
        self.models, self.mean, self.std, self.M, self.Minv = [], {}, {}, {}, {}
        for d in self.devices:
            torch.cuda.set_device(d)
            self.models.append(_build_backbone(d))
            k = str(d)
            self.mean[k] = _MEAN.to(d); self.std[k] = _STD.to(d)
            self.M[k] = _RGB_FROM_HED.to(d).float(); self.Minv[k] = _HED_FROM_RGB.to(d).float()
        self.out_device = self.devices[0]

    def _aug_gpu(self, x, aug, device):
        """x [b,3,H,W] in [0,1]; apply per-window color aug on GPU. Returns [0,1]."""
        k = str(device)
        if "rsna_m" in aug:                                   # RandStainNA in CIELAB
            lab = _rgb2lab(x)
            m = lab.mean(dim=(2, 3), keepdim=True); s = lab.std(dim=(2, 3), keepdim=True) + 1e-6
            tm = torch.as_tensor(aug["rsna_m"], device=device).view(1, 3, 1, 1)
            ts = torch.as_tensor(aug["rsna_s"], device=device).view(1, 3, 1, 1)
            x = _lab2rgb((lab - m) / s * ts + tm)
        if "hed_a" in aug:                                    # HED-jitter
            OD = -torch.log((x * 255.0 + 1.0) / 256.0)
            stains = torch.einsum("bchw,cd->bdhw", OD, self.Minv[k])
            a = torch.as_tensor(aug["hed_a"], device=device).view(1, 3, 1, 1)
            b = torch.as_tensor(aug["hed_b"], device=device).view(1, 3, 1, 1)
            stains = stains * a + b
            OD2 = torch.einsum("bchw,cd->bdhw", stains, self.M[k])
            x = torch.clamp((torch.exp(-OD2) * 256.0 - 1.0) / 255.0, 0.0, 1.0)
        if "photo" in aug:                                    # brightness/contrast/gamma
            br, co, ga = [float(v) for v in aug["photo"]]
            x = x * br
            mu = x.mean(dim=(1, 2, 3), keepdim=True)
            x = torch.clamp((x - mu) * co + mu, 0.0, 1.0) ** ga
        return x

    @torch.no_grad()
    def _run_one(self, model, device, tiles, tokens, store, sl, aug):
        mean, std = self.mean[str(device)], self.std[str(device)]
        res = []
        for b in range(0, tiles.shape[0], self.micro):
            xu = torch.from_numpy(tiles[b:b + self.micro]).to(device, non_blocking=True)  # uint8 HWC
            x = xu.permute(0, 3, 1, 2).float().div_(255.0)                                 # [0,1]
            if aug:
                x = self._aug_gpu(x, aug, device)
            x = ((x - mean) / std).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = model.forward_features(x)[:, N_PREFIX:, :] if tokens else model(x)
            res.append(f.float().cpu())
        store[sl] = torch.cat(res, 0).numpy().astype(np.float16)

    @torch.no_grad()
    def embed(self, tiles, tokens=False, aug=None):
        """tiles: uint8 np [N,224,224,3] HWC. aug: per-window param dict (or None). Returns float16
        [N,1536] (pooled) or [N,256,1536] (patch tokens)."""
        N = tiles.shape[0]
        if N == 0:
            return np.zeros((0, 256, 1536) if tokens else (0, 1536), np.float16)
        store = np.zeros((N, 256, 1536) if tokens else (N, 1536), np.float16)
        K = len(self.models)
        bounds = [int(round(i * N / K)) for i in range(K + 1)]
        threads = []
        for di in range(K):
            a, b = bounds[di], bounds[di + 1]
            if a >= b:
                continue
            t = threading.Thread(target=self._run_one,
                                 args=(self.models[di], self.devices[di], tiles[a:b], tokens,
                                       store, slice(a, b), aug))
            t.start(); threads.append(t)
        for t in threads:
            t.join()
        return store

    def embed_grid(self, scale_tiles, tokens=False, aug=None):
        """scale_tiles: list of (tiles_u8[n,224,224,3], gh, gw). pooled -> [gh,gw,1536];
        tokens -> (emb[n,256,1536], gh, gw)."""
        grids = []
        for tiles, gh, gw in scale_tiles:
            emb = self.embed(tiles, tokens=tokens, aug=aug)
            grids.append((emb, gh, gw) if tokens else emb.reshape(gh, gw, -1))
        return grids
