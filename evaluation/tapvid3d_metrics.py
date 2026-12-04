"""3D APD, AJ, and OA."""

from typing import Mapping
import einops
import numpy as np


PIXEL_TO_FIXED_METRIC_THRESH = {
    1: 0.01,
    2: 0.04,
    4: 0.16,
    8: 0.64,
    16: 2.56,
}


def compute_tapvid3d_metrics(
    gt_occluded: np.ndarray,
    gt_tracks: np.ndarray,
    pred_occluded: np.ndarray,
    pred_tracks: np.ndarray,
    valids: np.ndarray,
    query_points: np.ndarray,
) -> Mapping[str, np.ndarray]:
  """Returns 3D APD, AJ, and OA for causal tracking.

  Inputs are [b, t, n] (and [b, t, n, 3] for the tracks). Only frames from each track's query frame on are
  evaluated. The predicted tracks are rescaled by the median norm of the points visible in both prediction and
  ground truth. Distances 1, 2, 4, 8, and 16 are used only to average APD and AJ. Metrics are computed
  separately for each video; these numbers are between 0 and 1.

  Args:
     gt_occluded: boolean [b, t, n]. True indicates that the point is occluded.
     gt_tracks: the target points, [b, t, n, 3].
     pred_occluded: boolean predicted occlusions, in the same format as gt_occluded.
     pred_tracks: track predictions, in the same format as gt_tracks.
     valids: boolean [b, t, n] of the annotated points.
     query_points: query points, [b, n, 3]; the first value is the query frame.

  Returns:
      A dict with the following keys:

      occlusion_accuracy: OA, accuracy at predicting occlusion.
      average_pts_within_thresh: APD, mean of the within-threshold fractions at
        metric distances 0.01, 0.04, 0.16, 0.64, and 2.56.
      average_jaccard: AJ, mean of the Jaccard scores at those same distances.
  """
  order = 'b t n'
  output_order = 'b n t'
  gt_occluded = einops.rearrange(gt_occluded, f'{order} -> {output_order}')
  pred_occluded = einops.rearrange(pred_occluded, f'{order} -> {output_order}')
  valids = einops.rearrange(valids, f'{order} -> {output_order}')
  gt_tracks = einops.rearrange(gt_tracks, f'{order} d -> {output_order} d')
  pred_tracks = einops.rearrange(pred_tracks, f'{order} d -> {output_order} d')

  summing_axis = (-2, -1)

  query_frame = query_points[..., 0]
  query_frame = np.round(query_frame).astype(np.int32)
  eye = np.eye(gt_tracks.shape[-2], dtype=np.int32)
  # evaluate frames after the query frame
  query_frame_to_eval_frames = np.cumsum(eye, axis=1)
  evaluation_points = query_frame_to_eval_frames[query_frame] > 0

  evaluation_points = np.logical_and(evaluation_points, valids)

  metrics = {}

  pred_norms = np.sqrt(
      np.maximum(1e-12, np.sum(np.square(pred_tracks), axis=-1))
  )
  gt_norms = np.sqrt(np.maximum(1e-12, np.sum(np.square(gt_tracks), axis=-1)))
  either_occluded = np.logical_or(gt_occluded, pred_occluded)
  either_occluded = np.logical_or(either_occluded, ~evaluation_points)
  nan_mat = np.full(pred_norms.shape, np.nan)
  pred_norms = np.where(either_occluded, nan_mat, pred_norms)
  gt_norms = np.where(either_occluded, nan_mat, gt_norms)
  scale_factor = np.nanmedian(
      gt_norms, axis=(-2, -1), keepdims=True
  ) / np.nanmedian(pred_norms, axis=(-2, -1), keepdims=True)

  pred_tracks = pred_tracks * scale_factor[..., None]
  evaluation_weights = np.ones(gt_occluded.shape) * evaluation_points.astype(np.float64)
  # Occlusion accuracy is simply how often the predicted occlusion equals the
  # ground truth.
  metrics['occlusion_accuracy'] = np.sum(
      np.equal(pred_occluded, gt_occluded) * evaluation_weights,
      axis=summing_axis,
  ) / np.sum(evaluation_weights, axis=summing_axis)

  visible = np.logical_not(gt_occluded)
  pred_visible = np.logical_not(pred_occluded)
  all_frac_within = []
  all_jaccard = []
  for thresh in [1, 2, 4, 8, 16]:
    # True positives are points that are within the threshold and where both
    # the prediction and the ground truth are listed as visible.
    pointwise_thresh = PIXEL_TO_FIXED_METRIC_THRESH[thresh]
    within_dist = np.sum(
        np.square(pred_tracks - gt_tracks),
        axis=-1,
    ) < np.square(pointwise_thresh)
    is_correct = np.logical_and(within_dist, visible)

    # Compute the frac_within_threshold, which is the fraction of points
    # within the threshold among points that are visible in the ground truth,
    # ignoring whether they're predicted to be visible.
    count_correct = np.sum(
        is_correct * evaluation_weights,
        axis=summing_axis,
    )
    count_visible_points = np.sum(
        visible * evaluation_weights,
        axis=summing_axis
    )
    frac_correct = count_correct / count_visible_points
    all_frac_within.append(frac_correct)

    true_positives = np.sum(
        (is_correct & pred_visible) * evaluation_weights,
        axis=summing_axis)

    # The denominator of the jaccard metric is the true positives plus
    # false positives plus false negatives.  However, note that true positives
    # plus false negatives is simply the number of points in the ground truth
    # which is easier to compute than trying to compute all three quantities.
    # Thus we just add the number of points in the ground truth to the number
    # of false positives.
    #
    # False positives are simply points that are predicted to be visible,
    # but the ground truth is not visible or too far from the prediction.
    gt_positives = np.sum(visible * evaluation_weights, axis=summing_axis)
    false_positives = (~visible) & pred_visible
    false_positives = false_positives | ((~within_dist) & pred_visible)
    false_positives = np.sum(
        false_positives * evaluation_weights, axis=summing_axis
    )
    jaccard = true_positives / (gt_positives + false_positives)
    all_jaccard.append(jaccard)

  metrics['average_jaccard'] = np.mean(
      np.stack(all_jaccard, axis=-2),
      axis=-2,
  )
  metrics['average_pts_within_thresh'] = np.mean(
      np.stack(all_frac_within, axis=-2),
      axis=-2,
  )

  return metrics