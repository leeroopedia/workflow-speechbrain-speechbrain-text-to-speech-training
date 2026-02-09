"""
Dataset Pipeline Construction

Builds SpeechBrain DynamicItemDataset instances for Tacotron2 and
HiFi-GAN training. Defines audio processing pipelines that compute
mel-spectrograms, text sequences, and handle audio segmentation.

Authors:
    Based on SpeechBrain LibriTTS recipes
"""

import logging
from typing import Dict

import torch
import torchaudio

import speechbrain as sb

logger = logging.getLogger(__name__)


def dataio_prepare_tacotron2(hparams: Dict) -> Dict:
    """Prepare datasets for Tacotron2 training.

    Builds a data pipeline that:
    1. Converts text labels to integer sequences using text_to_sequence
    2. Loads and resamples audio
    3. Computes mel-spectrograms

    Arguments
    ---------
    hparams : dict
        Hyperparameters including text_cleaners, sample_rate,
        mel_spectogram function, data paths, and splits.

    Returns
    -------
    dict
        Dictionary of DynamicItemDataset instances keyed by split name.
    """
    from speechbrain.utils.text_to_sequence import text_to_sequence

    @sb.utils.data_pipeline.takes("wav", "label")
    @sb.utils.data_pipeline.provides("mel_text_pair")
    def audio_pipeline(wav, label):
        text_seq = torch.IntTensor(
            text_to_sequence(label, hparams["text_cleaners"])
        )

        audio, sig_sr = torchaudio.load(wav)
        if sig_sr != hparams["sample_rate"]:
            audio = torchaudio.functional.resample(
                audio, sig_sr, hparams["sample_rate"]
            )

        mel = hparams["mel_spectogram"](audio=audio.squeeze())
        len_text = len(text_seq)

        return text_seq, mel, len_text

    datasets = {}
    data_info = {
        "train": hparams["train_json"],
        "valid": hparams["valid_json"],
        "test": hparams["test_json"],
    }
    for dataset in hparams["splits"]:
        datasets[dataset] = sb.dataio.dataset.DynamicItemDataset.from_json(
            json_path=data_info[dataset],
            replacements={"data_root": hparams["data_folder"]},
            dynamic_items=[audio_pipeline],
            output_keys=["mel_text_pair", "wav", "label", "uttid"],
        )
        datasets[dataset] = datasets[dataset].filtered_sorted(
            sort_key="duration",
            key_max_value={"duration": hparams["avoid_if_longer_than"]},
        )

    return datasets


def dataio_prepare_hifigan(hparams: Dict) -> Dict:
    """Prepare datasets for HiFi-GAN vocoder training.

    Builds a data pipeline that:
    1. Loads audio and segments it to fixed length during training
    2. Pads shorter audio segments as needed
    3. Computes mel-spectrograms from audio segments

    Arguments
    ---------
    hparams : dict
        Hyperparameters including segment_size, mel_spectogram function,
        data paths, and splits.

    Returns
    -------
    dict
        Dictionary of DynamicItemDataset instances keyed by split name.
    """
    segment_size = hparams["segment_size"]

    @sb.utils.data_pipeline.takes("wav", "segment")
    @sb.utils.data_pipeline.provides("mel", "sig")
    def audio_pipeline(wav, segment):
        audio = sb.dataio.dataio.read_audio(wav)
        audio = torch.FloatTensor(audio)
        audio = audio.unsqueeze(0)

        if segment:
            if audio.size(1) >= segment_size:
                max_audio_start = audio.size(1) - segment_size
                audio_start = torch.randint(0, max_audio_start, (1,))
                audio = audio[:, audio_start : audio_start + segment_size]
            else:
                audio = torch.nn.functional.pad(
                    audio, (0, segment_size - audio.size(1)), "constant"
                )

        mel = hparams["mel_spectogram"](audio=audio.squeeze(0))

        return mel, audio

    datasets = {}
    data_info = {
        "train": hparams["train_json"],
        "valid": hparams["valid_json"],
        "test": hparams["test_json"],
    }
    for dataset in hparams["splits"]:
        datasets[dataset] = sb.dataio.dataset.DynamicItemDataset.from_json(
            json_path=data_info[dataset],
            replacements={"data_root": hparams["data_folder"]},
            dynamic_items=[audio_pipeline],
            output_keys=["id", "mel", "sig"],
        )

    return datasets
