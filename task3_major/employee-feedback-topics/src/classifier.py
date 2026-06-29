"""A linear classification head on top of the frozen BERT embeddings.

This is the literal "a layer on top to classify" piece. Topic discovery
(topics.py) is unsupervised; here we freeze the BERT encoder, take its
embeddings as features, and train a single linear layer to map an embedding to
its discovered topic. The payoff: any new, unseen response can be routed to a
topic in one forward pass, without re-running UMAP/HDBSCAN over the whole
corpus. Because the encoder is frozen, this trains in seconds on CPU.

Noise points (topic == -1) are excluded from training.
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

import config as C


class LinearHead(nn.Module):
    def __init__(self, in_dim: int, n_classes: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, n_classes)

    def forward(self, x):
        return self.fc(x)


def train_head(embeddings: np.ndarray, topics: np.ndarray, epochs: int = 300):
    """Train the head on (embedding -> topic). Returns (model, report, mapping)."""
    keep = topics != -1
    X, y = embeddings[keep], topics[keep]

    classes = sorted(set(y.tolist()))
    to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([to_idx[v] for v in y])

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y_idx, test_size=C.CLASSIFIER_TEST_SIZE,
        random_state=C.RANDOM_STATE, stratify=y_idx,
    )

    model = LinearHead(X.shape[1], len(classes))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    Xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.long)
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(Xt), yt)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(X_te, dtype=torch.float32)).argmax(1).numpy()
    report = classification_report(
        y_te, pred, zero_division=0,
        target_names=[f"topic {c}" for c in classes],
    )
    return model, report, {i: c for c, i in to_idx.items()}
