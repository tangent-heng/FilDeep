import torch
import torch.nn.functional as F


def characteristic_line_loss(target_line, predicted_line, coordinate_weights):
    """CLL: coordinate-weighted L2 loss for characteristic lines."""

    loss = 0
    for axis in range(3):
        axis_loss = torch.mean(torch.norm(target_line[:, axis] - predicted_line[:, axis], 2, 1))
        loss += axis_loss * coordinate_weights[axis]
    return loss


def cross_section_loss(target_section, recovered_section):
    """CSL: MSE reconstruction loss for cross-section SDF images."""

    return F.mse_loss(target_section, recovered_section)
