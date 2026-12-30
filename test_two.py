import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    coverage_error,
    f1_score,
    label_ranking_loss,
    precision_score,
    recall_score,
)

from dataloader.dataset_stagetwo import trailer_multimodal_features
from utils.tools import generate_positional_encoding, sigmoid, str2bool


def collect_predictions(model_path, config):
    visual_version = config["visual_feature_version"]
    dataset = trailer_multimodal_features(
        phase="test",
        data_dir=config["data_dir"],
        feature_dir=config["feature_dir"],
        visual_feature_dir=config["visual_feature_dir"],
        visual_feature_file=f"{visual_version}_test.pkl" if visual_version else None,
        cau_visual=config["cau_visual"],
        audio_feature_dir=config["audio_feature_dir"],
        audio_feature_file=config["audio_feature_file"],
        cau_audio=config["cau_audio"],
        text_feature_dir=config["text_feature_dir"],
        text_token_file=config["text_token_file"],
        text_feature_file=config["text_feature_file"],
        cau_text=config["cau_text"],
        meta_glo_file=config["meta_glo_file"],
        meta_loc_file=config["meta_loc_file"],
        num_classes=config["num_categories"],
    )
    if len(dataset) == 0:
        raise ValueError("The test split contains no movies.")
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=config["batch_size"], shuffle=False, num_workers=config["n_cpu"]
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.load(model_path / "epoch-best.pkl", map_location=device).eval()
    pe = generate_positional_encoding(
        config["hidden_dim"], config["ori_len"] + config["cau_len"]
    ).to(device)
    feature_keys = (
        "visual_feature",
        "cau_visual_feature",
        "VTM_visual_feature",
        "topic_feature",
        "VTM_topic_feature",
    )

    ids = []
    logit_batches = []
    label_batches = []
    with torch.no_grad():
        for sample in loader:
            features = {
                key: sample[key].to(device=device, dtype=torch.float32) for key in feature_keys
            }
            type_index = torch.cat((
                torch.zeros(features["visual_feature"].shape[-1], dtype=torch.long, device=device),
                torch.ones(features["cau_visual_feature"].shape[-1], dtype=torch.long, device=device),
            ))
            output = model(features, type_index, pe, config["lambda_f"], config["lambda_m"])
            ids.extend(sample["movie_id"])
            logit_batches.append(output.detach().cpu())
            label_batches.append(sample["label_onehot"].to(dtype=torch.long, device="cpu"))

    logits = torch.cat(logit_batches, dim=0)
    labels = torch.cat(label_batches, dim=0)
    expected_shape = (len(dataset), config["num_categories"])
    if logits.shape != expected_shape or labels.shape != expected_shape:
        raise ValueError(f"Expected prediction and label matrices with shape {expected_shape}.")
    if len(ids) != len(dataset) or len(ids) != len(set(ids)):
        raise ValueError("Expected one distinct movie ID per row of the test predictions.")
    return ids, logits, labels


def save_predictions(path, payload):
    # Exclusive creation prevents concurrent evaluations from replacing a saved result.
    stream = path.open("xb")
    try:
        with stream:
            torch.save(payload, stream)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def evaluate(scores, labels, best_epoch):
    predicted = scores >= 0.1
    averages = ("micro", "samples", "weighted", "macro")
    mAP = {
        mode: float(average_precision_score(labels, scores, average=mode)) for mode in averages
    }
    precision = {
        mode: float(precision_score(labels, predicted, average=mode, zero_division=0))
        for mode in averages
    }
    recall = {
        mode: float(recall_score(labels, predicted, average=mode, zero_division=0))
        for mode in averages
    }
    macro_f1 = float(f1_score(labels, predicted, average="macro", zero_division=0))

    print("outputs shape:", scores.shape, labels.shape)
    for mode in ("macro", "micro"):
        print(f"recall-{mode}: {recall[mode]}")
        print(f"precision-{mode}: {precision[mode]}")
        print(f"mAP-{mode}: {mAP[mode]}")
    print("Macro-F1:", macro_f1)
    print("coverage:", coverage_error(labels, scores))
    print("ranking_loss:", label_ranking_loss(labels, scores))

    per_genre_predictions = scores >= 0.15
    positive_labels = labels.astype(bool)
    correct = np.count_nonzero(per_genre_predictions & positive_labels, axis=0)
    predicted_counts = np.count_nonzero(per_genre_predictions, axis=0)
    label_counts = np.count_nonzero(positive_labels, axis=0)
    return {
        "best epoch": best_epoch,
        "mAP": mAP,
        "precision": precision,
        "recall": recall,
        "macro_f1": macro_f1,
        "precision per genre": {
            i: float(correct[i] / count) if count else -0.01
            for i, count in enumerate(predicted_counts)
        },
        "recall per genre": {
            i: float(correct[i] / count) if count else -0.01
            for i, count in enumerate(label_counts)
        },
    }


def test_main(model_path, *, seed=None, save_results=True):
    model_path = Path(model_path)
    with (model_path / "train_info.json").open(encoding="utf-8") as stream:
        config = json.load(stream)

    recorded_seed = config.get("seed")
    if recorded_seed is None and seed is None:
        raise ValueError("This checkpoint has no recorded training seed. Pass --seed to identify it.")
    run_seed = int(recorded_seed) if recorded_seed is not None else seed
    if seed is not None and seed != run_seed:
        raise ValueError(f"Requested seed {seed} does not match the training seed {run_seed}.")

    prediction_path = model_path / "test_predictions.pt"
    if prediction_path.exists():
        raise FileExistsError(f"Predictions already exist at {prediction_path}.")

    ids, logits, labels = collect_predictions(model_path, config)
    scores = sigmoid(logits.numpy())
    save_predictions(prediction_path, {
        "ids": ids,
        "pre": logits,
        "scores": torch.from_numpy(scores),
        "labels": labels,
        "label_indices": list(range(labels.shape[1])),
        "model_name": config.get("model_name", model_path.name),
        "seed": run_seed,
        "split": "test",
        "best_epoch": config.get("best_epoch"),
    })
    print(f"Saved predictions for {len(ids)} movies to {prediction_path}")

    results = evaluate(scores, labels.numpy(), config.get("best_epoch"))
    if save_results:
        with (model_path / "testing_results.json").open("w", encoding="utf-8") as stream:
            json.dump(results, stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", type=Path, required=True, help="Directory with the trained checkpoint.")
    parser.add_argument("--seed", type=int, help="Training seed for older checkpoints that did not record it.")
    parser.add_argument("--save_results", type=str2bool, default=True, help="Write the aggregate metrics JSON.")
    args = parser.parse_args()
    test_main(args.model_path, seed=args.seed, save_results=args.save_results)
