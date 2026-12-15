import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class TemporalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(width, width, 5, padding=2 * dilation, dilation=dilation, groups=width),
            nn.Conv1d(width, width, 1),
            nn.GroupNorm(4, width),
            nn.GELU(),
        )

    def forward(self, x):
        return x + self.net(x)


class Encoder(nn.Module):
    def __init__(self, arch, outputs):
        super().__init__()
        self.arch = arch
        if arch in ('sensefi-lenet', 'sensefi-resnet18'):
            from models.sensefi.UT_HAR_model import UT_HAR_LeNet, UT_HAR_ResNet18
            if arch == 'sensefi-lenet':
                self.net = UT_HAR_LeNet()
                self.net.fc[-1] = nn.Linear(128, outputs)
            else:
                self.net = UT_HAR_ResNet18()
                self.net.fc = nn.Linear(self.net.fc.in_features, outputs)
            return
        if arch == 'mlp':
            self.net = nn.Sequential(nn.Flatten(), nn.Linear(32 * 128, 64), nn.GELU())
            width = 64
        elif arch == 'gru':
            self.net = nn.GRU(32, 48, batch_first=True)
            width = 48
        elif arch == 'cnn':
            self.net = nn.Sequential(
                nn.Conv1d(32, 48, 5, padding=2),
                nn.GroupNorm(4, 48),
                nn.GELU(),
                nn.Conv1d(48, 48, 5, padding=2),
                nn.GELU(),
                nn.AdaptiveAvgPool1d(4),
                nn.Flatten(),
            )
            width = 192
        else:
            inputs = 32 if arch == 'temporal-no-delta' else 64
            dilations = [1, 1, 1] if arch == 'temporal-no-dilation' else [1, 2, 4]
            self.net = nn.Sequential(nn.Conv1d(inputs, 48, 1), *(TemporalBlock(48, d) for d in dilations))
            width = 48 * 4 if arch == 'temporal-avg-only' else 48 * 5
        self.head = nn.Linear(width, outputs)

    def forward(self, x):
        if self.arch.startswith('sensefi-'):
            view = x.transpose(1, 2).unsqueeze(1)
            return self.net(F.interpolate(view, size=(250, 90), mode='bilinear', align_corners=False))
        if self.arch == 'gru':
            _, h = self.net(x.transpose(1, 2))
            features = h[-1]
        elif self.arch in ('mlp', 'cnn'):
            features = self.net(x)
        else:
            if self.arch != 'temporal-no-delta':
                x = torch.cat([x, F.pad(x.diff(dim=-1), (1, 0))], dim=1)
            h = self.net(x)
            if self.arch == 'temporal-avg-only':
                features = F.adaptive_avg_pool1d(h, 4).flatten(1)
            else:
                features = torch.cat([F.adaptive_avg_pool1d(h, 4).flatten(1), h.amax(dim=2)], dim=1)
        return self.head(features)


def encode_texts(prompts, source):
    if source.startswith('openclip:'):
        import open_clip
        _, arch, weights = source.split(':', 2)
        model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=weights, device='cpu')
        model.eval()
        tokenizer = open_clip.get_tokenizer(arch)
        with torch.inference_mode():
            return F.normalize(model.encode_text(tokenizer(prompts)).float(), dim=1)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(source, device='cpu')
    return model.encode(prompts, normalize_embeddings=True, convert_to_tensor=True).float()


def prototypes(names, source, descriptions=None, prompt_style='template', return_all=False):
    if source.startswith('random:'):
        dim = int(source.split(':', 1)[1])
        g = torch.Generator().manual_seed(42)
        mat = torch.randn(len(names), dim, generator=g)
        q, _ = torch.linalg.qr(mat.T if len(names) <= dim else mat)
        vecs = q.T[:len(names)] if len(names) <= dim else F.normalize(mat, dim=1)
        return (vecs, [[v] for v in vecs]) if return_all else vecs

    descriptions = descriptions or {}
    prompts, sizes = [], []
    for n in names:
        if prompt_style == 'bare':
            phrases = [n]
        else:
            phrases = [f'A person performs the activity: {n}.']
            if prompt_style == 'kinematic':
                extra = descriptions.get(n, [])
                if not isinstance(extra, list) or any(not isinstance(s, str) for s in extra):
                    raise ValueError('Descriptions must map labels to lists of sentences')
                phrases = extra if extra else phrases
        sizes.append(len(phrases))
        prompts.extend(phrases)

    vectors = encode_texts(prompts, source)
    grouped = list(vectors.split(sizes))
    mean_bank = F.normalize(torch.stack([v.mean(0) for v in grouped]), dim=1)
    return (mean_bank, grouped) if return_all else mean_bank