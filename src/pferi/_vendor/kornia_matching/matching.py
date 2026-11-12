# LICENSE HEADER MANAGED BY add-license-header
#
# Copyright 2018 Kornia Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified by PF-ERI: retained only the SNN/SMNN core and its CPU float32
# distance path; removed Kornia-specific validation and unrelated dependencies.

from typing import Optional, Tuple

import torch


def _get_lazy_distance_matrix(
    desc1: torch.Tensor, desc2: torch.Tensor, dm_: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Use the provided matrix or the supported CPU float32 torch.cdist path."""
    if dm_ is None:
        dm = torch.cdist(desc1, desc2)
    else:
        dm = dm_
    return dm


def _no_match(dm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Output empty distance and index tensors with the input device and dtype."""
    dists = torch.empty(0, 1, device=dm.device, dtype=dm.dtype)
    idxs = torch.empty(0, 2, device=dm.device, dtype=torch.long)
    return dists, idxs


def match_snn(
    desc1: torch.Tensor, desc2: torch.Tensor, th: float = 0.8, dm: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return nearest/second-nearest L2 ratios at or below the inclusive threshold."""
    if desc1.shape[0] == 0 or desc2.shape[0] < 2:
        return _no_match(desc1)
    distance_matrix = _get_lazy_distance_matrix(desc1, desc2, dm)
    vals, idxs_in_2 = torch.topk(distance_matrix, 2, dim=1, largest=False)
    ratio = vals[:, 0] / vals[:, 1]
    mask = ratio <= th
    match_dists = ratio[mask]
    if len(match_dists) == 0:
        return _no_match(distance_matrix)
    idxs_in1 = torch.arange(0, idxs_in_2.size(0), device=distance_matrix.device)[mask]
    idxs_in_2 = idxs_in_2[:, 0][mask]
    matches_idxs = torch.cat([idxs_in1.view(-1, 1), idxs_in_2.view(-1, 1)], 1)
    return match_dists.view(-1, 1), matches_idxs.view(-1, 2)


def match_smnn(
    desc1: torch.Tensor, desc2: torch.Tensor, th: float = 0.95, dm: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return mutual SNN matches with the larger of the two directional ratios."""
    if (desc1.shape[0] < 2) or (desc2.shape[0] < 2):
        return _no_match(desc1)
    distance_matrix = _get_lazy_distance_matrix(desc1, desc2, dm)

    dists1, idx1 = match_snn(desc1, desc2, th, distance_matrix)
    dists2, idx2 = match_snn(desc2, desc1, th, distance_matrix.t())

    if len(dists2) > 0 and len(dists1) > 0:
        # Join by integer indices as in Kornia; matching rows are one-to-one.
        reverse_lookup = torch.full((desc2.size(0),), -1, dtype=torch.long, device=idx2.device)
        reverse_lookup[idx2[:, 0]] = torch.arange(idx2.size(0), device=idx2.device)
        reverse_positions = reverse_lookup[idx1[:, 1]]
        mutual = (reverse_positions >= 0) & (idx2[reverse_positions, 1] == idx1[:, 0])
        matches_idxs = idx1[mutual]
        match_dists = torch.maximum(dists1[mutual], dists2[reverse_positions[mutual]])
    else:
        match_dists, matches_idxs = _no_match(distance_matrix)
    return match_dists, matches_idxs
