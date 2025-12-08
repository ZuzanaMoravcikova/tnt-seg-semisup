# -------------------------------------------------------------
# Author: Zuzana Moravčíková
# Project: Deep-Learning-Based Segmentation of Tunneling Nanotubes in Volumetric Bioimage Data
# Year: 2025
# Contact: 514286@mail.muni.cz
# License: MIT
# -------------------------------------------------------------

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np


def dice_loss(score, target):
    target = target.float()
    smooth = 1e-5
    intersect = torch.sum(score * target)
    y_sum = torch.sum(target * target)
    z_sum = torch.sum(score * score)
    loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
    loss = 1 - loss
    return loss


def dice_loss1(score, target):
    target = target.float()
    smooth = 1e-5
    intersect = torch.sum(score * target)
    y_sum = torch.sum(target)
    z_sum = torch.sum(score)
    loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
    loss = 1 - loss
    return loss


def entropy_loss(p, c=2):
    y1 = -1 * torch.sum(p * torch.log(p + 1e-6), dim=1) / torch.tensor(np.log(c)).cuda()
    ent = torch.mean(y1)

    return ent


def softmax_dice_loss(input_logits, target_logits):
    """Takes softmax on both sides and returns MSE loss

    Note:
    - Returns the sum over all examples. Divide by the batch size afterwards
      if you want the mean.
    - Sends gradients to inputs but not the targets.
    """
    assert input_logits.size() == target_logits.size()
    input_softmax = F.softmax(input_logits, dim=1)
    target_softmax = F.softmax(target_logits, dim=1)
    n = input_logits.shape[1]
    dice = 0
    for i in range(0, n):
        dice += dice_loss1(input_softmax[:, i], target_softmax[:, i])
    mean_dice = dice / n

    return mean_dice


def entropy_loss_map(p, c=2):
    ent = -1 * torch.sum(p * torch.log(p + 1e-6), dim=1, keepdim=True) / torch.tensor(np.log(c)).cuda()
    return ent


def softmax_mse_loss(input_logits, target_logits):
    """Takes softmax on both sides and returns MSE loss

    Note:
    - Returns the sum over all examples. Divide by the batch size afterwards
      if you want the mean.
    - Sends gradients to inputs but not the targets.
    """
    assert input_logits.size() == target_logits.size()
    input_softmax = F.softmax(input_logits, dim=1)
    target_softmax = F.softmax(target_logits, dim=1)

    mse_loss = (input_softmax - target_softmax) ** 2
    return mse_loss


def softmax_kl_loss(input_logits, target_logits):
    """Takes softmax on both sides and returns KL divergence

    Note:
    - Returns the sum over all examples. Divide by the batch size afterwards
      if you want the mean.
    - Sends gradients to inputs but not the targets.
    """
    assert input_logits.size() == target_logits.size()
    input_log_softmax = F.log_softmax(input_logits, dim=1)
    target_softmax = F.softmax(target_logits, dim=1)

    # return F.kl_div(input_log_softmax, target_softmax)
    kl_div = F.kl_div(input_log_softmax, target_softmax, reduction='none')
    # mean_kl_div = torch.mean(0.2*kl_div[:,0,...]+0.8*kl_div[:,1,...])
    return kl_div


def symmetric_mse_loss(input1, input2):
    """Like F.mse_loss but sends gradients to both directions

    Note:
    - Returns the sum over all examples. Divide by the batch size afterwards
      if you want the mean.
    - Sends gradients to both input1 and input2.
    """
    assert input1.size() == input2.size()
    return torch.mean((input1 - input2) ** 2)


class OriginalSupervisedLoss(nn.Module):
    """
    L_sup = w_ce * CrossEntropy(logits, y) + w_dice * Dice(p1, y==1)
    logits: [B,2,...], y: [B,...]{0,1}
    """
    def __init__(self, ce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.ce_weight = float(ce_weight)
        self.dice_weight = float(dice_weight)

    def forward(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, y)
        p1 = F.softmax(logits, dim=1)[:, 1]         # [B,...]
        d = dice_loss(p1, (y == 1))
        return self.ce_weight * ce + self.dice_weight * d


class CS2NetLoss(nn.Module):
    def __init__(self, alpha=0.6, epsilon=1e-5):
        """
        Combined loss from CS2Net paper (arXiv:2010.07486): L = α * LWCE + (1 - α) * LDice
        Args:
            alpha (float): weight between WCE and Dice loss
            epsilon (float): smoothing factor to avoid divide-by-zero
        """
        super().__init__()
        self.alpha = alpha
        self.epsilon = epsilon

    def forward(self, preds, targets):
        """
        Args:
            preds: Tensor of shape (B, 1, D, H, W) with sigmoid-applied predictions
            targets: Tensor of same shape with binary ground truth [0, 1]
        """
        preds = preds.contiguous()
        targets = targets.contiguous()

        p = preds.view(-1)
        g = targets.view(-1)

        sum_p = p.sum()
        N = p.numel()
        omega = (N - sum_p) / (sum_p + self.epsilon)

        # Weighted Cross Entropy (WCE) Loss
        wce = - (omega * g * torch.log(p + self.epsilon) + (1 - g) * torch.log(1 - p + self.epsilon))
        L_WCE = wce.mean()

        # Dice Loss
        numerator = 2 * (p * g).sum() + self.epsilon
        denominator = (p ** 2).sum() + (g ** 2).sum() + self.epsilon
        L_Dice = 1 - (numerator / denominator)

        # Total Loss
        L_total = self.alpha * L_WCE + (1 - self.alpha) * L_Dice
        return L_total


class CS2NetFromLogits(nn.Module):
    """
    Adapts CS2NetLoss (expects prob1 & [B,1,...] target) to logits+indices.
    """
    def __init__(self, alpha: float = 0.6, epsilon: float = 1e-5):
        super().__init__()
        self.inner = CS2NetLoss(alpha=alpha, epsilon=epsilon)

    def forward(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        prob1 = F.softmax(logits, dim=1)[:, 1:2]
        target = (y == 1).float().unsqueeze(1)
        return self.inner(prob1, target)
