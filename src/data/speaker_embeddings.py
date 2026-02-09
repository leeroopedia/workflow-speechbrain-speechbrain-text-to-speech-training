"""
Speaker Embedding Precomputation

Extracts speaker embeddings for all utterances using a pretrained
ECAPA-TDNN model (or a custom mel-spectrogram encoder). The resulting
embeddings are saved as pickle files and used to condition the
multi-speaker Tacotron2 model during training and inference.

Authors:
    Based on SpeechBrain recipe by Pradnya Kandarkar (2023)
"""

import json
import logging
import os
import pickle
from typing import Dict, List, Optional

import torchaudio
from tqdm import tqdm

logger = logging.getLogger(__name__)


def compute_speaker_embeddings(
    input_filepaths: List[str],
    output_file_paths: List[str],
    data_folder: str,
    spk_emb_encoder_path: str,
    spk_emb_sr: int,
    mel_spec_params: Dict,
    device: str,
) -> None:
    """Compute speaker embeddings for all utterances in the JSON manifests.

    Processes each JSON manifest file, loads each utterance's audio,
    computes a fixed-dimensional speaker embedding using a pretrained
    encoder, and saves the result as a pickle file.

    Arguments
    ---------
    input_filepaths : list of str
        Paths to JSON manifest files (train, valid, test).
    output_file_paths : list of str
        Paths to output pickle files for the embeddings.
    data_folder : str
        Path to the LibriTTS data folder.
    spk_emb_encoder_path : str
        Path or HuggingFace model ID for the speaker encoder
        (e.g., "speechbrain/spkrec-ecapa-voxceleb").
    spk_emb_sr : int
        Sample rate expected by the speaker embedding encoder.
    mel_spec_params : dict
        Parameters for mel-spectrogram computation. Must include
        'custom_mel_spec_encoder' (bool) to select encoder type.
    device : str
        Device for computation (e.g., "cuda:0" or "cpu").
    """
    if _skip_if_done(output_file_paths):
        logger.info("Speaker embeddings already computed, skipping.")
        return

    # Initialize speaker encoder
    spk_emb_encoder = _load_speaker_encoder(
        spk_emb_encoder_path,
        mel_spec_params.get("custom_mel_spec_encoder", False),
        device,
    )

    for i, (input_path, output_path) in enumerate(
        zip(input_filepaths, output_file_paths)
    ):
        if os.path.isfile(output_path):
            logger.info(f"Embeddings already exist: {output_path}, skipping.")
            continue

        logger.info(f"Computing speaker embeddings for {input_path}")

        speaker_embeddings = {}

        with open(input_path, encoding="utf-8") as f:
            json_data = json.load(f)

        for utt_id, utt_data in tqdm(
            json_data.items(), desc=f"Embeddings [{os.path.basename(input_path)}]"
        ):
            utt_wav_path = utt_data["wav"].replace("{data_root}", data_folder)

            signal, sig_sr = torchaudio.load(utt_wav_path)
            if sig_sr != spk_emb_sr:
                signal = torchaudio.functional.resample(signal, sig_sr, spk_emb_sr)
            signal = signal.to(device)

            if mel_spec_params.get("custom_mel_spec_encoder", False):
                spk_emb = spk_emb_encoder.encode_waveform(signal)
            else:
                spk_emb = spk_emb_encoder.encode_batch(signal)

            speaker_embeddings[utt_id] = spk_emb.squeeze().detach().cpu()

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "wb") as output_file:
            pickle.dump(
                speaker_embeddings,
                output_file,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

        logger.info(
            f"Created {output_path} with {len(speaker_embeddings)} embeddings."
        )


def _load_speaker_encoder(
    encoder_path: str,
    custom_mel_spec: bool,
    device: str,
):
    """Load the pretrained speaker embedding encoder.

    Arguments
    ---------
    encoder_path : str
        HuggingFace model ID or local path.
    custom_mel_spec : bool
        If True, use MelSpectrogramEncoder; otherwise use EncoderClassifier.
    device : str
        Computation device.

    Returns
    -------
    encoder
        Initialized speaker embedding encoder.
    """
    if custom_mel_spec:
        from speechbrain.inference.encoders import MelSpectrogramEncoder

        return MelSpectrogramEncoder.from_hparams(
            source=encoder_path, run_opts={"device": device}
        )
    else:
        from speechbrain.inference.classifiers import EncoderClassifier

        return EncoderClassifier.from_hparams(
            source=encoder_path, run_opts={"device": device}
        )


def _skip_if_done(filepaths: List[str]) -> bool:
    """Check if all embedding files already exist."""
    return all(os.path.isfile(f) for f in filepaths)
