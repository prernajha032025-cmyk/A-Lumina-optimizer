"""Dataset loaders with offline-safe fallbacks."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset

from src.utils.runtime import repo_root


class CharCorpus(Dataset):
    def __init__(self, data: torch.Tensor, seq_len: int) -> None:
        self.data = data
        self.seq_len = seq_len

    def __len__(self) -> int:
        return max(0, self.data.numel() - self.seq_len - 1)

    def __getitem__(self, idx: int):
        x = self.data[idx : idx + self.seq_len]
        y = self.data[idx + 1 : idx + self.seq_len + 1]
        return x, y


def _fallback_vision(n_train: int, n_test: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    x_train = torch.rand(n_train, 1, 28, 28, generator=g)
    y_train = torch.randint(0, 10, (n_train,), generator=g)
    x_test = torch.rand(n_test, 1, 28, 28, generator=g)
    y_test = torch.randint(0, 10, (n_test,), generator=g)
    return TensorDataset(x_train, y_train), TensorDataset(x_test, y_test)


def load_vision(profile: str, batch_size: int, seed: int):
    cache = repo_root() / "data" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    meta = {"fallback": False, "source": "torchvision"}
    try:
        from torchvision import datasets, transforms

        if profile == "gpu-full":
            tfm = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
                ]
            )
            train = datasets.CIFAR10(str(cache), train=True, download=True, transform=tfm)
            test = datasets.CIFAR10(str(cache), train=False, download=True, transform=tfm)
            meta.update(dataset="cifar-10", in_ch=3, num_classes=10)
        else:
            tfm = transforms.Compose(
                [transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))]
            )
            train = datasets.FashionMNIST(str(cache), train=True, download=True, transform=tfm)
            test = datasets.FashionMNIST(str(cache), train=False, download=True, transform=tfm)
            meta.update(dataset="fashion-mnist", in_ch=1, num_classes=10)
    except Exception as exc:
        train, test = _fallback_vision(2048, 512, seed=seed)
        meta.update(
            dataset="synthetic-vision-fallback",
            fallback=True,
            fallback_reason=str(exc),
            in_ch=1,
            num_classes=10,
            source="synthetic",
        )

    meta["n_train"] = len(train)
    meta["n_test"] = len(test)
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train, batch_size=batch_size, shuffle=True, generator=g, num_workers=0
    )
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, test_loader, meta


PUBLIC_DOMAIN_FALLBACK = (
    "Alice was beginning to get very tired of sitting by her sister on the bank, "
    "and of having nothing to do. Once or twice she had peeped into the book her "
    "sister was reading, but it had no pictures or conversations in it, and what "
    "is the use of a book, thought Alice, without pictures or conversations? "
) * 40


def load_char_corpus(seq_len: int, batch_size: int, seed: int, profile: str):
    path = repo_root() / "data" / "nlp" / "corpus.txt"
    meta = {"fallback": False, "source": str(path)}
    text = ""
    if path.exists():
        text = path.read_text(encoding="utf-8", errors="ignore")
    if len(text) < 1000:
        # Offline-safe public-domain fallback if the local corpus is missing.
        try:
            text = PUBLIC_DOMAIN_FALLBACK
            meta["fallback"] = True
            meta["source"] = "embedded-public-domain"
        except Exception:
            text = ("the quick brown fox jumps over the lazy dog. ") * 200
            meta["fallback"] = True
            meta["source"] = "tiny-fallback"
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
    n = data.numel()
    split = int(0.9 * n)
    train_ds = CharCorpus(data[:split], seq_len)
    val_ds = CharCorpus(data[split:], seq_len)
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    meta.update(
        {
            "vocab_size": len(chars),
            "n_chars": int(n),
            "seq_len": seq_len,
            "profile": profile,
            "task": "char_lm",
        }
    )
    return train_loader, val_loader, meta
