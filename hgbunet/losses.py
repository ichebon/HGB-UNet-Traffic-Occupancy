"""0.5 * CrossEntropy + 0.5 * Dice (void pixels ignored)."""
import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    def __init__(self, num_classes, ignore_index=255, smooth=1e-6):
        super().__init__(); self.num_classes, self.ignore_index, self.smooth = num_classes, ignore_index, smooth
    def forward(self, logits, targets):
        probs = torch.softmax(logits, 1)
        valid = targets != self.ignore_index
        t = targets.clone(); t[~valid] = 0
        one_hot = torch.zeros_like(probs).scatter_(1, t.unsqueeze(1), 1.0)
        m = valid.unsqueeze(1).expand_as(probs)
        probs, one_hot = probs * m, one_hot * m
        inter = (probs * one_hot).sum((0, 2, 3))
        denom = probs.sum((0, 2, 3)) + one_hot.sum((0, 2, 3))
        dice = (2 * inter + self.smooth) / (denom + self.smooth)
        present = one_hot.sum((0, 2, 3)) > 0
        if present.sum() == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)
        return 1.0 - dice[present].mean()

class CombinedLoss(nn.Module):
    def __init__(self, num_classes, ignore_index=255, alpha=0.5):
        super().__init__()
        self.alpha, self.ce, self.dice = alpha, nn.CrossEntropyLoss(ignore_index=ignore_index), DiceLoss(num_classes, ignore_index)
    def forward(self, logits, targets):
        return self.alpha * self.ce(logits, targets) + (1 - self.alpha) * self.dice(logits, targets)
