#!/usr/bin/env python3
"""
Train Multi-Speaker Tacotron2 Text-to-Speech Model

Trains a zero-shot multi-speaker Tacotron2 model on LibriTTS data.
The pipeline includes data preparation, speaker embedding extraction,
and Tacotron2 training with mel-spectrogram prediction.

Usage:
    python scripts/train_tacotron2.py config/tacotron2/train.yaml \
        --data_folder /path/to/LibriTTS \
        --device cuda:0

    python scripts/train_tacotron2.py config/tacotron2/train.yaml \
        --data_folder /path/to/LibriTTS \
        --max_grad_norm 1.0

Authors:
    Based on SpeechBrain LibriTTS Tacotron2 recipe
"""

import os
import sys
import logging

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from hyperpyyaml import load_hyperpyyaml

import speechbrain as sb

from src.models.tacotron2_brain import Tacotron2Brain
from src.data.dataset import dataio_prepare_tacotron2
from src.data.libritts_prepare import prepare_libritts
from src.data.speaker_embeddings import compute_speaker_embeddings

os.environ["TOKENIZERS_PARALLELISM"] = "false"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    """Main entry point for Tacotron2 training."""
    # Parse command-line arguments and load YAML config
    hparams_file, run_opts, overrides = sb.parse_arguments(sys.argv[1:])

    with open(hparams_file, encoding="utf-8") as fin:
        hparams = load_hyperpyyaml(fin, overrides)

    # Initialize distributed training if requested
    sb.utils.distributed.ddp_init_group(run_opts)

    # Create experiment directory
    sb.create_experiment_directory(
        experiment_directory=hparams["output_folder"],
        hyperparams_to_save=hparams_file,
        overrides=overrides,
    )

    # Step 1: Prepare LibriTTS data
    if not hparams["skip_prep"]:
        logger.info("Step 1/3: Preparing LibriTTS data...")
        sb.utils.distributed.run_on_main(
            prepare_libritts,
            kwargs={
                "data_folder": hparams["data_folder"],
                "save_json_train": hparams["train_json"],
                "save_json_valid": hparams["valid_json"],
                "save_json_test": hparams["test_json"],
                "sample_rate": hparams["sample_rate"],
                "train_split": hparams["train_split"],
                "valid_split": hparams["valid_split"],
                "test_split": hparams["test_split"],
                "seed": hparams["seed"],
                "model_name": hparams["model"].__class__.__name__,
            },
        )

    # Step 2: Compute speaker embeddings
    logger.info("Step 2/3: Computing speaker embeddings...")
    sb.utils.distributed.run_on_main(
        compute_speaker_embeddings,
        kwargs={
            "input_filepaths": [
                hparams["train_json"],
                hparams["valid_json"],
                hparams["test_json"],
            ],
            "output_file_paths": [
                hparams["train_speaker_embeddings_pickle"],
                hparams["valid_speaker_embeddings_pickle"],
                hparams["test_speaker_embeddings_pickle"],
            ],
            "data_folder": hparams["data_folder"],
            "spk_emb_encoder_path": hparams["spk_emb_encoder"],
            "spk_emb_sr": hparams["spk_emb_sample_rate"],
            "mel_spec_params": {
                "custom_mel_spec_encoder": hparams["custom_mel_spec_encoder"],
                "sample_rate": hparams["spk_emb_sample_rate"],
                "hop_length": hparams["hop_length"],
                "win_length": hparams["win_length"],
                "n_mel_channels": hparams["n_mel_channels"],
                "n_fft": hparams["n_fft"],
                "mel_fmin": hparams["mel_fmin"],
                "mel_fmax": hparams["mel_fmax"],
                "mel_normalized": hparams["mel_normalized"],
                "power": hparams["power"],
                "norm": hparams["norm"],
                "mel_scale": hparams["mel_scale"],
                "dynamic_range_compression": hparams[
                    "dynamic_range_compression"
                ],
            },
            "device": run_opts["device"],
        },
    )

    # Step 3: Build datasets and train
    logger.info("Step 3/3: Training Tacotron2...")
    datasets = dataio_prepare_tacotron2(hparams)

    tacotron2_brain = Tacotron2Brain(
        modules=hparams["modules"],
        opt_class=hparams["opt_class"],
        hparams=hparams,
        run_opts=run_opts,
        checkpointer=hparams["checkpointer"],
    )

    # Load pretrained model if specified
    if "pretrained_separator" in hparams:
        sb.utils.distributed.run_on_main(
            hparams["pretrained_separator"].collect_files
        )
        hparams["pretrained_separator"].load_collected(
            device=run_opts["device"]
        )

    if hparams["use_tensorboard"]:
        tacotron2_brain.tensorboard_logger = (
            sb.utils.train_logger.TensorboardLogger(
                save_dir=hparams["output_folder"] + "/tensorboard"
            )
        )

    # Train
    tacotron2_brain.fit(
        tacotron2_brain.hparams.epoch_counter,
        train_set=datasets["train"],
        valid_set=datasets["valid"],
        train_loader_kwargs=hparams["train_dataloader_opts"],
        valid_loader_kwargs=hparams["valid_dataloader_opts"],
    )

    # Test
    if "test" in datasets:
        tacotron2_brain.evaluate(
            datasets["test"],
            test_loader_kwargs=hparams["test_dataloader_opts"],
        )

    logger.info("Tacotron2 training completed successfully!")


if __name__ == "__main__":
    main()
