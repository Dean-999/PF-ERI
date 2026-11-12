"""Within-group hinge ranking core adapted from RankIQA."""

# Modified from xialeiliu/RankIQA on 2026-11-03 at the commit recorded in provenance.json.
# Dynamic group/level sizes and caller-supplied margins replace the Caffe data layout.

import torch


def pairwise_hinge_loss(scores, margin):
    levels = scores.shape[1]
    better, worse = torch.triu_indices(levels, levels, offset=1, device=scores.device)
    return torch.relu(margin - (scores[:, better] - scores[:, worse])).sum() / scores.numel()
