"""Lightweight, training-free LAVAD-style temporal scoring utilities."""

from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np


def _caption_similarity(first: str, second: str) -> float:
    first_tokens = set(first.lower().split())
    second_tokens = set(second.lower().split())
    if not first_tokens or not second_tokens:
        return 0.0
    return len(first_tokens & second_tokens) / len(first_tokens | second_tokens)


def _roc_auc(labels: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    positives = [score for label, score in zip(labels, scores) if label == 1]
    negatives = [score for label, score in zip(labels, scores) if label == 0]
    if not positives or not negatives:
        return None
    wins = sum(1.0 if positive > negative else 0.5 if positive == negative else 0.0
               for positive in positives for negative in negatives)
    return wins / (len(positives) * len(negatives))


def _average_precision(labels: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    positive_count = sum(labels)
    if positive_count == 0:
        return None
    ranked = sorted(zip(scores, labels), key=lambda item: item[0], reverse=True)
    true_positives = 0
    precision_sum = 0.0
    for rank, (_, label) in enumerate(ranked, start=1):
        if label == 1:
            true_positives += 1
            precision_sum += true_positives / rank
    return precision_sum / positive_count


def evaluate_frame_scores(labels: Sequence[int], scores: Sequence[float]) -> Dict[str, Any]:
    """Return LAVAD-style frame-level ROC AUC and average precision."""
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have the same length")
    normalized_labels = [1 if int(label) else 0 for label in labels]
    normalized_scores = [float(np.clip(score, 0.0, 1.0)) for score in scores]
    return {
        "frame_count": len(normalized_labels),
        "positive_frames": sum(normalized_labels),
        "roc_auc": _roc_auc(normalized_labels, normalized_scores),
        "average_precision": _average_precision(normalized_labels, normalized_scores),
    }


class LightweightLAVAD:
    """Temporal caption aggregation without training or additional model weights.

    The class follows LAVAD's score-refinement structure using existing visual
    scores and captions. It is intentionally model-agnostic so it can run beside
    the existing CLIP/BLIP pipeline.
    """

    def __init__(
        self,
        temporal_window: int = 10,
        nearest_count: int = 10,
        summary_fn: Optional[Callable[[List[str]], str]] = None,
        adaptive_windows: bool = True,
    ) -> None:
        self.temporal_window = max(1, temporal_window)
        self.nearest_count = max(1, nearest_count)
        self.summary_fn = summary_fn
        self.adaptive_windows = adaptive_windows
        self.modality_weights = {"visual": 0.75, "pose": 0.15, "audio": 0.10}
        self.samples: List[Dict[str, Any]] = []

    def calibrate_modality_weights(self) -> Dict[str, float]:
        """Choose modality weights on supplied labels using frame-level ROC-AUC."""
        labels = [sample["label"] for sample in self.samples]
        if not self.samples or not all(label is not None for label in labels):
            return dict(self.modality_weights)
        if not any(sample["pose_score"] is not None for sample in self.samples) and not any(
            sample["audio_score"] is not None for sample in self.samples
        ):
            return dict(self.modality_weights)

        best_auc = -1.0
        best_weights = dict(self.modality_weights)
        for visual_weight in np.arange(0.5, 1.01, 0.1):
            for pose_weight in np.arange(0.0, 0.51, 0.1):
                audio_weight = 1.0 - visual_weight - pose_weight
                if audio_weight < 0.0 or audio_weight > 0.5:
                    continue
                scores = []
                for sample in self.samples:
                    values = [visual_weight * sample["visual_score"]]
                    if sample["pose_score"] is not None:
                        values.append(pose_weight * sample["pose_score"])
                    if sample["audio_score"] is not None:
                        values.append(audio_weight * sample["audio_score"])
                    scores.append(sum(values))
                auc = _roc_auc(labels, scores)
                if auc is not None and auc > best_auc:
                    best_auc = auc
                    best_weights = {
                        "visual": float(visual_weight),
                        "pose": float(pose_weight),
                        "audio": float(audio_weight),
                    }
        self.modality_weights = best_weights
        return dict(self.modality_weights)

    @staticmethod
    def _fallback_summary(captions: List[str]) -> str:
        unique_captions = []
        for caption in captions:
            if caption and caption not in unique_captions:
                unique_captions.append(caption)
        return ". ".join(unique_captions[:4])

    def _summaries_by_block(self) -> Dict[int, str]:
        summaries = {}
        for block_start in range(0, len(self.samples), self.temporal_window):
            captions = [
                sample["caption"]
                for sample in self.samples[block_start:block_start + self.temporal_window]
            ]
            summary = self._fallback_summary(captions)
            if self.summary_fn:
                try:
                    summary = self.summary_fn(captions) or summary
                except Exception:
                    pass
            summaries[block_start // self.temporal_window] = summary
        return summaries

    def _window_bounds(self, index: int) -> tuple:
        half_window = self.temporal_window // 2
        if self.adaptive_windows and self.temporal_window > 2:
            nearby_start = max(0, index - half_window)
            nearby_end = min(len(self.samples), index + half_window + 1)
            nearby_scores = [
                sample["visual_score"]
                for sample in self.samples[nearby_start:nearby_end]
            ]
            volatility = float(np.std(nearby_scores)) if len(nearby_scores) > 1 else 0.0
            if volatility > 0.20:
                half_window = max(1, half_window // 2)
            elif volatility < 0.05:
                half_window = min(self.temporal_window, half_window + 2)
        return max(0, index - half_window), min(len(self.samples), index + half_window + 1)

    def _nearest_context(self, index: int) -> tuple:
        target = self.samples[index]
        candidates = []
        for candidate_index, candidate in enumerate(self.samples):
            if candidate_index == index:
                continue
            caption_score = _caption_similarity(target["caption"], candidate["caption"])
            embedding_score = 0.0
            if target["image_embedding"] is not None and candidate["image_embedding"] is not None:
                embedding_score = float(np.clip(
                    (np.dot(target["image_embedding"], candidate["image_embedding"]) + 1.0) / 2.0,
                    0.0, 1.0,
                ))
            similarity = 0.5 * caption_score + 0.5 * embedding_score
            candidates.append((similarity, candidate_index, candidate["visual_score"]))
        candidates.sort(reverse=True)
        nearest = candidates[:self.nearest_count]
        if not nearest:
            return 0.0, []
        weights = np.exp(np.array([item[0] for item in nearest], dtype=float))
        weighted_score = float(np.dot(
            weights,
            np.array([item[2] for item in nearest], dtype=float),
        ) / max(weights.sum(), 1e-8))
        return weighted_score, [item[1] for item in nearest]

    def add_sample(
        self,
        timestamp: float,
        frame_number: int,
        caption: str,
        visual_score: float,
        label: Optional[int] = None,
        alignment_score: Optional[float] = None,
        pose_score: Optional[float] = None,
        audio_score: Optional[float] = None,
        image_embedding: Optional[Sequence[float]] = None,
    ) -> None:
        self.samples.append({
            "timestamp": float(timestamp),
            "frame_number": int(frame_number),
            "caption": caption or "",
            "visual_score": float(np.clip(visual_score, 0.0, 1.0)),
            "label": None if label is None else int(label),
            "alignment_score": None if alignment_score is None else float(np.clip(alignment_score, 0.0, 1.0)),
            "pose_score": None if pose_score is None else float(np.clip(pose_score, 0.0, 1.0)),
            "audio_score": None if audio_score is None else float(np.clip(audio_score, 0.0, 1.0)),
            "image_embedding": None if image_embedding is None else np.asarray(image_embedding, dtype=float),
        })

    def finalize(self) -> Dict[str, Any]:
        if not self.samples:
            return {"enabled": True, "frame_scores": [], "metrics": {}}

        visual_scores: List[float] = []
        multimodal_scores: List[float] = []
        summaries = self._summaries_by_block()
        frame_context: List[Dict[str, Any]] = []
        for index, sample in enumerate(self.samples):
            start, end = self._window_bounds(index)
            window = self.samples[start:end]

            temporal_score = sum(item["visual_score"] for item in window) / len(window)
            caption_similarities = [
                _caption_similarity(sample["caption"], item["caption"])
                for item in window if item is not sample
            ]
            context_score = max(caption_similarities, default=0.0)
            alignment_score = sample["alignment_score"]
            if alignment_score is None:
                alignment_score = context_score
            nearest_score, nearest_indices = self._nearest_context(index)
            summary = summaries.get(index // self.temporal_window, "")
            summary_score = _caption_similarity(sample["caption"], summary)

            # This is the LAVAD-comparable visual score: local evidence, temporal
            # context, cross-modal alignment, temporal summary, and top-K refinement.
            refined_visual_score = (
                0.35 * sample["visual_score"]
                + 0.20 * temporal_score
                + 0.20 * nearest_score
                + 0.15 * alignment_score
                + 0.10 * summary_score
            )
            visual_scores.append(float(np.clip(refined_visual_score, 0.0, 1.0)))

            # Add available safety modalities without penalizing datasets that do
            # not contain audio or pose labels.
            modality_values = [(refined_visual_score, self.modality_weights["visual"])]
            if sample["pose_score"] is not None:
                modality_values.append((sample["pose_score"], self.modality_weights["pose"]))
            if sample["audio_score"] is not None:
                modality_values.append((sample["audio_score"], self.modality_weights["audio"]))
            weight_total = sum(weight for _, weight in modality_values)
            multimodal_score = sum(value * weight for value, weight in modality_values) / weight_total
            multimodal_scores.append(float(np.clip(multimodal_score, 0.0, 1.0)))
            frame_context.append({
                "summary": summary,
                "adaptive_window": end - start,
                "nearest_indices": nearest_indices,
            })

        labels = [sample["label"] for sample in self.samples]
        known_labels = all(label is not None for label in labels)
        metrics = {}
        if known_labels:
            metrics = {
                "visual_lavad": evaluate_frame_scores(labels, visual_scores),
                "multimodal_extension": evaluate_frame_scores(labels, multimodal_scores),
            }

        return {
            "enabled": True,
            "method": "lightweight_lavad_temporal_refinement",
            "temporal_window_samples": self.temporal_window,
            "nearest_count": self.nearest_count,
            "adaptive_windows": self.adaptive_windows,
            "llm_summaries_enabled": self.summary_fn is not None,
            "modality_weights": self.modality_weights,
            "frame_scores": [
                {
                    "timestamp": sample["timestamp"],
                    "frame_number": sample["frame_number"],
                    "caption": sample["caption"],
                    "visual_lavad_score": visual_score,
                    "multimodal_score": multimodal_score,
                    "caption_alignment": sample["alignment_score"],
                    "pose_score": sample["pose_score"],
                    "audio_score": sample["audio_score"],
                    "temporal_summary": context["summary"],
                    "adaptive_window_samples": context["adaptive_window"],
                    "nearest_frame_indices": context["nearest_indices"],
                    **({"label": sample["label"]} if sample["label"] is not None else {}),
                }
                for sample, visual_score, multimodal_score, context in zip(
                    self.samples, visual_scores, multimodal_scores, frame_context
                )
            ],
            "metrics": metrics,
        }