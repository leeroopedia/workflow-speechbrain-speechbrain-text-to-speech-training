"""
LibriTTS Data Preparation

Prepares JSON manifest files from the LibriTTS corpus for use in
Tacotron2 and HiFi-GAN training. Processes the multi-speaker dataset
to extract speaker IDs, text transcriptions, audio paths, and duration
metadata.

The preparation script supports:
- Explicit train/valid/test splits by LibriTTS subset names
- Automatic random splitting by ratio
- Resampling audio files to the target sample rate
- Phoneme computation via G2P for Tacotron2 models
- Filtering of short utterances (<1.0 seconds)

Authors:
    Based on SpeechBrain LibriTTS recipe by Pradnya Kandarkar (2022)
"""

import json
import logging
import os
import random
from typing import Dict, List, Optional

import torch
import torchaudio
from tqdm import tqdm

logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def prepare_libritts(
    data_folder: str,
    save_json_train: str,
    save_json_valid: str,
    save_json_test: str,
    sample_rate: int,
    split_ratio: List[int] = None,
    libritts_subsets: Optional[List[str]] = None,
    train_split: Optional[List[str]] = None,
    valid_split: Optional[List[str]] = None,
    test_split: Optional[List[str]] = None,
    seed: int = 1234,
    model_name: Optional[str] = None,
    skip_prep: bool = False,
) -> None:
    """Prepare JSON manifest files for LibriTTS dataset.

    Scans the LibriTTS directory structure, extracts metadata, and
    writes JSON manifests used by the SpeechBrain data pipeline.

    Arguments
    ---------
    data_folder : str
        Path to the folder where the LibriTTS dataset is stored.
    save_json_train : str
        Path where the train manifest JSON will be saved.
    save_json_valid : str
        Path where the validation manifest JSON will be saved.
    save_json_test : str
        Path where the test manifest JSON will be saved.
    sample_rate : int
        Target sample rate for the dataset.
    split_ratio : list of int, optional
        Train/valid/test split percentages (e.g., [80, 10, 10]).
        Used only when explicit splits are not provided.
    libritts_subsets : list of str, optional
        LibriTTS subsets to use when no explicit splits are given.
    train_split : list of str, optional
        Subset names for training (e.g., ["train-clean-100"]).
    valid_split : list of str, optional
        Subset names for validation (e.g., ["dev-clean"]).
    test_split : list of str, optional
        Subset names for testing (e.g., ["test-clean"]).
    seed : int
        Random seed for reproducibility.
    model_name : str, optional
        Model name used to determine data preparation specifics.
    skip_prep : bool
        If True, skip preparation entirely.
    """
    if split_ratio is None:
        split_ratio = [80, 10, 10]

    if skip_prep:
        return

    random.seed(seed)

    if _skip_if_done(save_json_train, save_json_valid, save_json_test):
        logger.info("Preparation completed in previous run, skipping.")
        return

    logger.info(
        f"Creating {save_json_train}, {save_json_valid}, and {save_json_test}"
    )

    # If explicit splits are provided, create manifests for each
    if train_split:
        wav_list = _collect_wav_files(data_folder, train_split)
        _create_json_manifest(wav_list, save_json_train, sample_rate, model_name)
    if valid_split:
        wav_list = _collect_wav_files(data_folder, valid_split)
        wav_list = random.sample(wav_list, min(500, len(wav_list)))
        _create_json_manifest(wav_list, save_json_valid, sample_rate, model_name)
    if test_split:
        wav_list = _collect_wav_files(data_folder, test_split)
        _create_json_manifest(wav_list, save_json_test, sample_rate, model_name)

    if _skip_if_done(save_json_train, save_json_valid, save_json_test):
        logger.info("Preparation completed.")
        return

    # Fallback: use libritts_subsets with random splitting
    if libritts_subsets:
        wav_list = _collect_wav_files(data_folder, libritts_subsets)
        data_split = _split_sets(wav_list, split_ratio)
        _create_json_manifest(
            data_split["train"], save_json_train, sample_rate, model_name
        )
        _create_json_manifest(
            data_split["valid"], save_json_valid, sample_rate, model_name
        )
        _create_json_manifest(
            data_split["test"], save_json_test, sample_rate, model_name
        )


def _collect_wav_files(data_folder: str, split_list: List[str]) -> List[str]:
    """Collect all .wav files from the specified LibriTTS subsets.

    Arguments
    ---------
    data_folder : str
        Root path to LibriTTS data.
    split_list : list of str
        Subset names (e.g., ["train-clean-100", "dev-clean"]).

    Returns
    -------
    list of str
        Paths to all .wav files found in the specified subsets.
    """
    wav_list = []
    for subset_name in split_list:
        subset_folder = os.path.join(data_folder, subset_name)
        if not os.path.exists(subset_folder):
            logger.warning(
                f"Subset folder not found: {subset_folder}. "
                f"Please download LibriTTS subset '{subset_name}'."
            )
            continue
        for root, _, files in os.walk(subset_folder):
            for f in files:
                if f.endswith(".wav"):
                    wav_list.append(os.path.join(root, f))
    return wav_list


def _create_json_manifest(
    wav_list: List[str],
    json_file: str,
    sample_rate: int,
    model_name: Optional[str] = None,
) -> None:
    """Create a JSON manifest file from a list of wav files.

    Each entry contains: utterance ID, wav path, duration,
    speaker ID, and normalized text label.

    Arguments
    ---------
    wav_list : list of str
        Paths to wav files.
    json_file : str
        Output JSON file path.
    sample_rate : int
        Target sample rate.
    model_name : str, optional
        Model name for conditional processing.
    """
    # Optionally load G2P model for phoneme computation
    g2p = None
    if model_name == "Tacotron2":
        try:
            from speechbrain.inference.text import GraphemeToPhoneme

            logger.info(
                "Computing phonemes using SpeechBrain G2P. This may take a while."
            )
            g2p = GraphemeToPhoneme.from_hparams(
                "speechbrain/soundchoice-g2p", run_opts={"device": DEVICE}
            )
        except ImportError:
            logger.warning("GraphemeToPhoneme not available; skipping phoneme computation.")

    os.makedirs(os.path.dirname(json_file), exist_ok=True)
    json_dict: Dict = {}

    for wav_file in tqdm(wav_list, desc=f"Processing {os.path.basename(json_file)}"):
        signal, sig_sr = torchaudio.load(wav_file)
        duration = signal.shape[1] / sig_sr

        # Filter short utterances
        if duration < 1.0:
            continue

        path_parts = wav_file.split(os.path.sep)
        uttid, _ = os.path.splitext(path_parts[-1])

        # Read normalized text
        normalized_text_path = os.path.join(
            os.sep, *path_parts[:-1], uttid + ".normalized.txt"
        )
        try:
            with open(normalized_text_path, encoding="utf-8") as f:
                normalized_text = f.read().replace("{", "").replace("}", "")
        except FileNotFoundError:
            logger.warning(f"Text file not found: {normalized_text_path}")
            continue

        # Resample if needed
        if sig_sr != sample_rate:
            resampled_signal = torchaudio.functional.resample(
                signal, sig_sr, sample_rate
            )
            os.unlink(wav_file)
            torchaudio.save(wav_file, resampled_signal, sample_rate=sample_rate)

        spk_id = uttid.split("_")[0]

        json_dict[uttid] = {
            "uttid": uttid,
            "wav": wav_file,
            "duration": duration,
            "spk_id": spk_id,
            "label": normalized_text,
            "segment": "train" in json_file,
        }

        # Compute phonemes for non-Tacotron2 models
        if model_name not in ["Tacotron2", "HiFi-GAN"] and g2p is not None:
            from speechbrain.utils.text_to_sequence import _g2p_keep_punctuations

            phonemes = _g2p_keep_punctuations(g2p, normalized_text)
            json_dict[uttid]["label_phoneme"] = phonemes

    with open(json_file, mode="w", encoding="utf-8") as json_f:
        json.dump(json_dict, json_f, indent=2)

    logger.info(f"{json_file} successfully created with {len(json_dict)} entries!")


def _skip_if_done(*filenames: str) -> bool:
    """Check if all manifest files already exist."""
    return all(os.path.isfile(f) for f in filenames)


def _split_sets(
    wav_list: List[str], split_ratio: List[int]
) -> Dict[str, List[str]]:
    """Randomly split wav list into train/valid/test sets.

    Arguments
    ---------
    wav_list : list of str
        All wav file paths.
    split_ratio : list of int
        Percentages for train, valid, and test.

    Returns
    -------
    dict
        Keys: "train", "valid", "test". Values: lists of wav paths.
    """
    random.shuffle(wav_list)
    total = sum(split_ratio)
    n = len(wav_list)
    data_split = {}
    offset = 0
    for i, name in enumerate(["train", "valid"]):
        count = int(n * split_ratio[i] / total)
        data_split[name] = wav_list[offset : offset + count]
        offset += count
    data_split["test"] = wav_list[offset:]
    return data_split
