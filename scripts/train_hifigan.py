#!/usr/bin/env python3
"""
Train HiFi-GAN Neural Vocoder

Trains a HiFi-GAN vocoder to convert mel-spectrograms into
high-quality speech waveforms. Uses adversarial training with
multi-period and multi-scale discriminators.

For more details: https://arxiv.org/pdf/2010.05646.pdf

Usage:
    python scripts/train_hifigan.py config/hifigan/train.yaml \
        --data_folder /path/to/LibriTTS

    python scripts/train_hifigan.py config/hifigan/train.yaml \
        --data_folder /path/to/LibriTTS \
        --device cuda:0

Authors:
    Based on SpeechBrain HiFi-GAN recipe
"""

import os
import sys
import logging

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hyperpyyaml import load_hyperpyyaml

import speechbrain as sb

from src.models.hifigan_brain import HifiGanBrain
from src.data.dataset import dataio_prepare_hifigan
from src.data.libritts_prepare import prepare_libritts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    """Main entry point for HiFi-GAN vocoder training."""
    # Parse command-line arguments and load YAML config
    hparams_file, run_opts, overrides = sb.parse_arguments(sys.argv[1:])

    with open(hparams_file, encoding="utf-8") as fin:
        hparams = load_hyperpyyaml(fin, overrides)

    # Create experiment directory
    sb.create_experiment_directory(
        experiment_directory=hparams["output_folder"],
        hyperparams_to_save=hparams_file,
        overrides=overrides,
    )

    # Step 1: Prepare LibriTTS data
    if not hparams["skip_prep"]:
        logger.info("Step 1/2: Preparing LibriTTS data...")
        sb.utils.distributed.run_on_main(
            prepare_libritts,
            kwargs={
                "data_folder": hparams["data_folder"],
                "save_json_train": hparams["train_json"],
                "save_json_valid": hparams["valid_json"],
                "save_json_test": hparams["test_json"],
                "sample_rate": hparams["sample_rate"],
                "split_ratio": hparams["split_ratio"],
                "libritts_subsets": hparams["libritts_subsets"],
                "model_name": "HiFi-GAN",
            },
        )

    # Step 2: Build datasets and train
    logger.info("Step 2/2: Training HiFi-GAN vocoder...")
    datasets = dataio_prepare_hifigan(hparams)

    hifi_gan_brain = HifiGanBrain(
        modules=hparams["modules"],
        opt_class=[
            hparams["opt_class_generator"],
            hparams["opt_class_discriminator"],
            hparams["sch_class_generator"],
            hparams["sch_class_discriminator"],
        ],
        hparams=hparams,
        run_opts=run_opts,
        checkpointer=hparams["checkpointer"],
    )

    if hparams["use_tensorboard"]:
        hifi_gan_brain.tensorboard_logger = (
            sb.utils.train_logger.TensorboardLogger(
                save_dir=hparams["output_folder"] + "/tensorboard"
            )
        )

    # Train
    hifi_gan_brain.fit(
        hifi_gan_brain.hparams.epoch_counter,
        train_set=datasets["train"],
        valid_set=datasets["valid"],
        train_loader_kwargs=hparams["train_dataloader_opts"],
        valid_loader_kwargs=hparams["valid_dataloader_opts"],
    )

    # Test
    if "test" in datasets:
        hifi_gan_brain.evaluate(
            datasets["test"],
            test_loader_kwargs=hparams["test_dataloader_opts"],
        )

    logger.info("HiFi-GAN training completed successfully!")


if __name__ == "__main__":
    main()
