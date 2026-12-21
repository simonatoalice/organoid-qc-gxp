"""Small U-Net; training on Lab A, validation on Lab A, test on A and B."""
from __future__ import annotations
import random
import zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from skimage.transform import resize
from .data import pair
from .analysis import largest

SIZE = 128


def preprocess(x: np.ndarray) -> np.ndarray:
    # Fixed resize: no dataset statistics, no test-set fit.
    return resize(x, (SIZE, SIZE), preserve_range=True,
                  anti_aliasing=True).astype(np.float32)


class Images(Dataset):
    def __init__(self, path: Path, rows):
        self.path = path
        self.rows = rows.to_dict('records')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        with zipfile.ZipFile(self.path) as z:
            x, y = pair(z, self.rows[idx])
        target = resize(y.astype(np.uint8), (SIZE, SIZE), order=0,
                        preserve_range=True, anti_aliasing=False)
        return (torch.from_numpy(preprocess(x)[None]),
                torch.from_numpy(target.astype(np.float32)[None]))


def block(a: int, b: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(b, b, 3, padding=1), nn.ReLU())


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1, self.e2, self.center = block(1, 8), block(8, 16), block(16, 32)
        self.pool = nn.MaxPool2d(2)
        self.u2, self.u1 = nn.ConvTranspose2d(32, 16, 2, 2), nn.ConvTranspose2d(16, 8, 2, 2)
        self.d2, self.d1 = block(32, 16), block(16, 8)
        self.out = nn.Conv2d(8, 1, 1)

    def forward(self, x):
        a = self.e1(x)
        b = self.e2(self.pool(a))
        c = self.center(self.pool(b))
        d = self.d2(torch.cat([self.u2(c), b], dim=1))
        return self.out(self.d1(torch.cat([self.u1(d), a], dim=1)))


def loss_fn(logits, y):
    p = logits.sigmoid()
    dims = (1, 2, 3)
    dice = (2*(p*y).sum(dims)+1)/(p.sum(dims)+y.sum(dims)+1)
    return nn.functional.binary_cross_entropy_with_logits(logits, y) + 1-dice.mean()


def train(path, df, checkpoint, epochs=8, seed=42):
    if epochs < 1:
        raise ValueError('epochs must be positive')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    tr = df[(df.split == 'train') & (df.lab == 'LabA')]
    va = df[(df.split == 'val') & (df.lab == 'LabA')]
    if tr.empty or va.empty:
        raise ValueError('Missing Lab A train or validation rows')
    train_loader = DataLoader(Images(path, tr), batch_size=8, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(Images(path, va), batch_size=8)
    model = UNet()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best = float('inf')
    history = []
    for epoch in range(1, epochs+1):
        model.train()
        total = 0.
        for x, y in train_loader:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item()*len(x)
        model.eval()
        val = 0.
        with torch.no_grad():
            for x, y in val_loader:
                val += loss_fn(model(x), y).item()*len(x)
        val /= len(va)
        history.append(dict(epoch=epoch, train_loss=total/len(tr), val_loss=val))
        print(f'Epoch {epoch}/{epochs}: train loss {total/len(tr):.4f}, validation loss {val:.4f}',
              flush=True)
        if val < best:
            best = val
            torch.save(model.state_dict(), checkpoint)
    return history


def load_model(checkpoint):
    model = UNet()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    return model.eval()


@torch.inference_mode()
def predict(model, x):
    t = torch.from_numpy(preprocess(x)[None, None])
    p = model(t).sigmoid()[0, 0].numpy()
    p = resize(p, x.shape, order=1, preserve_range=True, anti_aliasing=False)
    return largest(p >= .5)
