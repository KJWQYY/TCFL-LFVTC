"""Build MovieNet graph features using training movies as the neighbor pool."""

import argparse
import json
import os
import pickle
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import numpy as np


SPLITS = ("train", "val", "test")
VISUAL_DIR = "Visual_features"
TOPIC_DIR = "Topic_features"
MODEL_VERSION = "ViT-L-14-336"
FEATURE_DIM = 768


@dataclass
class Movies:
    ids: list[str]
    cast: list[set[str]]
    visual: np.ndarray
    topic: np.ndarray


def read_pickle(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def ordered_features(cache, ids, path):
    missing = [movie_id for movie_id in ids if movie_id not in cache]
    if missing:
        raise ValueError(f"{path} is missing {len(missing)} movies, including {missing[:5]}")
    features = np.vstack([cache[movie_id] for movie_id in ids]).astype(np.float32, copy=False)
    if features.shape != (len(ids), FEATURE_DIM) or not np.isfinite(features).all():
        raise ValueError(f"Expected finite {FEATURE_DIM}-dimensional vectors in {path}")
    return features


def load_movies(feature_root, split, topics, topic_path):
    metadata_path = feature_root.parent / "meta" / f"shot_meta_{split}_L.json"
    with metadata_path.open(encoding="utf-8-sig") as stream:
        metadata = json.load(stream)
    ids = metadata["id"]
    cast = metadata["meta"]
    if not ids or len(ids) != len(cast) or len(set(ids)) != len(ids):
        raise ValueError(f"Expected distinct movie IDs paired with metadata in {metadata_path}")

    visual_path = feature_root / VISUAL_DIR / f"mean_{MODEL_VERSION}_{split}.pkl"
    return Movies(
        ids=ids,
        cast=[set(actors) for actors in cast],
        visual=ordered_features(read_pickle(visual_path), ids, visual_path),
        topic=ordered_features(topics, ids, topic_path),
    )


def unit_rows(features):
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.where(norms > 0, norms, 1.0)


def edge_scores(targets, train):
    # All three scores at [i, j] refer to the edge from train[j] to targets[i].
    shape = (len(targets.ids), len(train.ids))
    actor = np.fromiter(
        (len(target_cast & source_cast) for target_cast in targets.cast for source_cast in train.cast),
        dtype=np.float32,
        count=shape[0] * shape[1],
    ).reshape(shape)
    visual = unit_rows(targets.visual) @ unit_rows(train.visual).T
    topic = unit_rows(targets.topic) @ unit_rows(train.topic).T
    return actor, visual, topic


def combine_weights(scores, norms, *, actor_weight=0.3, visual_weight=0.3, topic_weight=0.3):
    coefficients = (actor_weight, visual_weight, topic_weight)
    weights = np.zeros_like(scores[0])
    for score, norm, coefficient in zip(scores, norms, coefficients):
        if norm > 0:
            weights += coefficient * (score / (norm + 1e-8))
    return weights


def fit_train_weights(train):
    if len(train.ids) < 2:
        raise ValueError("At least two training movies are required.")
    scores = edge_scores(train, train)
    actor = scores[0]
    nonself = ~np.eye(len(train.ids), dtype=bool)
    actor_min = float(actor[nonself].min())
    actor_span = (float(actor[nonself].max()) - actor_min) or 1.0
    actor -= actor_min
    actor /= actor_span
    for score in scores:
        np.fill_diagonal(score, 0.0)
    norms = tuple(float(np.linalg.norm(score)) for score in scores)
    return combine_weights(scores, norms), actor_min, actor_span, norms


def query_weights(targets, train, actor_min, actor_span, norms):
    scores = edge_scores(targets, train)
    scores[0][:] = (scores[0] - actor_min) / actor_span
    # Use the training edge scales so queries are independent of their batch.
    return combine_weights(scores, norms)


def feature_dict(ids, features):
    return {movie_id: features[index:index + 1].copy() for index, movie_id in enumerate(ids)}


@contextmanager
def cache_write_lock(output_dir):
    # Serialize writes to a cache set. The OS releases the lock when the process exits.
    if os.name == "nt":
        lock_path = output_dir / ".tcipm_review1.lock"
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_TEMPORARY
        descriptor = os.open(lock_path, flags)
    else:
        import fcntl

        descriptor = os.open(output_dir, os.O_RDONLY)
    try:
        if os.name != "nt":
            fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def save_caches(output_dir, outputs):
    output_dir.mkdir(parents=True, exist_ok=True)
    with cache_write_lock(output_dir), TemporaryDirectory(prefix=".tcipm-", dir=output_dir) as temporary:
        pending = Path(temporary) / "pending"
        previous = Path(temporary) / "previous"
        for relative_path, features in outputs.items():
            path = pending / relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as stream:
                pickle.dump(features, stream, protocol=pickle.HIGHEST_PROTOCOL)

            target = output_dir / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                backup = previous / relative_path
                backup.parent.mkdir(parents=True, exist_ok=True)
                copy2(target, backup)

        try:
            for relative_path in outputs:
                (pending / relative_path).replace(output_dir / relative_path)
        except BaseException:
            # Restore the files already replaced if publishing the set fails.
            for relative_path in outputs:
                if (pending / relative_path).exists():
                    continue
                target = output_dir / relative_path
                backup = previous / relative_path
                if backup.exists():
                    backup.replace(target)
                else:
                    target.unlink()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument(
        "--output-dir", type=Path,
        help="Graph cache root. Defaults to the feature root and replaces the four VTM files.",
    )
    args = parser.parse_args()
    feature_root = args.feature_root.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir else feature_root

    topic_path = feature_root / TOPIC_DIR / "w_topic_BERTopic.pkl"
    topics = read_pickle(topic_path)
    splits = {split: load_movies(feature_root, split, topics, topic_path) for split in SPLITS}
    all_ids = [movie_id for movies in splits.values() for movie_id in movies.ids]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Movie IDs overlap between the train, validation, and test manifests.")

    train = splits["train"]
    train_weights, actor_min, actor_span, norms = fit_train_weights(train)

    outputs = {}
    topic_features = {}
    for split, targets in splits.items():
        weights = (
            train_weights
            if split == "train"
            else query_weights(targets, train, actor_min, actor_span, norms)
        )
        # Equivalent to weighted GraphConv with norm, weights and bias disabled,
        # followed by a residual connection to each target's own features.
        visual = targets.visual + weights @ train.visual * 0.1
        topic = targets.topic + weights @ train.topic * 0.1
        outputs[Path(VISUAL_DIR) / f"VTM_{MODEL_VERSION}_{split}.pkl"] = feature_dict(targets.ids, visual)
        topic_features.update(feature_dict(targets.ids, topic))
        neighbors = len(train.ids) - (split == "train")
        print(f"{split}: {len(targets.ids)} movies, {neighbors} training neighbors each")

    outputs[Path(TOPIC_DIR) / "VTM_topic_BERTopic.pkl"] = topic_features
    save_caches(output_dir, outputs)
    print(f"Saved graph caches to {output_dir}")


if __name__ == "__main__":
    main()

