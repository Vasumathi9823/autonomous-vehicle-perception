"""Train with the box loss of Ultralytics modified by a Normalized Gaussian Wasserstein Distance term (Wang et al., arXiv 2110.13389).

The CIoU box term (1 - CIoU) is replaced by  (1 - a) * (1 - CIoU) + a * (1 - NWD),   NWD = exp( - W2(N_pred, N_target) / C ),
where each box (cx, cy, w, h) is modelled as a 2D Gaussian with mean (cx, cy) and covariance diag(w^2/4, h^2/4), so that
W2^2 = (cx - cx')^2 + (cy - cy')^2 + ((w - w')/2)^2 + ((h - h')/2)^2, measured in input pixels.  C is a length scale in pixels.
This addresses the hypersensitivity of IoU for tiny boxes (our Eq. 2).  Everything else is the standard training of run_exp.py.
Environment variables: NWD_ALPHA (default 0.5), NWD_C (default 12.8).  All other arguments are those of run_exp.py.
"""
import os, sys
R = r"<PROJECT_ROOT>\Revision_2026"
sys.path.insert(0, R + r"\code")
import torch
from ultralytics.utils import loss as L
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import bbox2dist

ALPHA = float(os.environ.get('NWD_ALPHA', 0.5))
C = float(os.environ.get('NWD_C', 12.8))


def nwd(p_xyxy, t_xyxy, c):
    pc, tc = (p_xyxy[:, :2] + p_xyxy[:, 2:]) / 2, (t_xyxy[:, :2] + t_xyxy[:, 2:]) / 2
    pwh, twh = p_xyxy[:, 2:] - p_xyxy[:, :2], t_xyxy[:, 2:] - t_xyxy[:, :2]
    w2 = ((pc - tc) ** 2).sum(1) + (((pwh - twh) / 2) ** 2).sum(1)
    return torch.exp(-torch.sqrt(w2 + 1e-7) / c)


def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask, imgsz, stride):
    weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
    iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
    st = stride.unsqueeze(0).expand(fg_mask.shape[0], -1, -1)[fg_mask]            # stride of each positive anchor [K, 1]
    d = nwd(pred_bboxes[fg_mask] * st, target_bboxes[fg_mask] * st, C).unsqueeze(-1)
    loss_iou = (((1.0 - ALPHA) * (1.0 - iou) + ALPHA * (1.0 - d)) * weight).sum() / target_scores_sum
    target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
    loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
    return loss_iou, loss_dfl.sum() / target_scores_sum


L.BboxLoss.forward = forward

if __name__ == '__main__':
    import run_exp
    print('NWD box loss active: alpha', ALPHA, 'C', C, flush=True)
    run_exp.main()
