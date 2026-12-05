"""Symmetric contrastive loss, with explicit ambiguous/positive relations."""

import torch
from .model import normalize


def ambiguous_pairs(captions, groups, style_groups=None):
    n = len(captions)
    if len(groups) != n or (style_groups is not None and len(style_groups) != n):
        raise ValueError("relation length mismatch")
    normalized = [" ".join(text.lower().split()) for text in captions]
    return torch.tensor(
        [
            [
                i != j
                and (
                    groups[i] == groups[j]
                    or normalized[i] == normalized[j]
                    or (
                        style_groups is not None
                        and style_groups[i] is not None
                        and style_groups[i] == style_groups[j]
                    )
                )
                for j in range(n)
            ]
            for i in range(n)
        ],
        dtype=torch.bool,
    )


def contrastive_loss(image, text, temperature=0.07, ambiguous=None, positives=None):
    if image.ndim != 2 or image.shape != text.shape or image.shape[0] == 0:
        raise ValueError("empty/mismatched embeddings")
    if not 0 < temperature < 100:
        raise ValueError("invalid temperature")
    image = normalize(image)
    text = normalize(text)
    n = len(image)
    device = image.device
    positive = (
        torch.eye(n, dtype=torch.bool, device=device)
        if positives is None
        else positives.to(device)
    )
    if (
        positive.dtype != torch.bool
        or positive.shape != (n, n)
        or not positive.diagonal().all()
        or not torch.equal(positive, positive.T)
    ):
        raise ValueError(
            "positive matrix must be boolean symmetric and include diagonal"
        )
    allowed = torch.ones_like(positive)
    if ambiguous is not None:
        ambiguous = ambiguous.to(device)
        if (
            ambiguous.dtype != torch.bool
            or ambiguous.shape != (n, n)
            or ambiguous.diagonal().any()
            or not torch.equal(ambiguous, ambiguous.T)
        ):
            raise ValueError(
                "ambiguous matrix must be boolean symmetric with false diagonal"
            )
        if (ambiguous & positive).any():
            raise ValueError("positive cannot also be ambiguous")
        allowed = ~ambiguous
    logits = (image @ text.T) / temperature

    def direction(scores, pos, valid):
        denominator = torch.logsumexp(scores.masked_fill(~valid, -torch.inf), dim=1)
        numerator = torch.logsumexp(scores.masked_fill(~pos, -torch.inf), dim=1)
        return (denominator - numerator).mean()

    loss = (
        direction(logits, positive, allowed)
        + direction(logits.T, positive.T, allowed.T)
    ) / 2
    if not torch.isfinite(loss):
        raise ValueError("nonfinite contrastive loss")
    return loss
