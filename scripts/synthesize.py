#!/usr/bin/env python3
"""
Text-to-Speech Inference and Synthesis

Generates speech from text input using trained Tacotron2 and HiFi-GAN
models. Supports multi-speaker synthesis by specifying a speaker
embedding from a reference utterance.

Usage:
    python scripts/synthesize.py \
        --text "Hello, this is a test of text to speech." \
        --tacotron2_source speechbrain/tts-tacotron2-ljspeech \
        --vocoder_source speechbrain/tts-hifigan-ljspeech \
        --output_wav output.wav

    python scripts/synthesize.py \
        --text "Hello, this is a multi-speaker test." \
        --tacotron2_source /path/to/tacotron2/checkpoint \
        --vocoder_source speechbrain/tts-hifigan-libritts-16kHz \
        --speaker_embedding /path/to/spk_emb.pt \
        --output_wav output.wav

Authors:
    Based on SpeechBrain TTS inference patterns
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torchaudio

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Synthesize speech from text using Tacotron2 + HiFi-GAN",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="Input text to synthesize.",
    )
    parser.add_argument(
        "--tacotron2_source",
        type=str,
        required=True,
        help="HuggingFace model ID or local path for Tacotron2.",
    )
    parser.add_argument(
        "--vocoder_source",
        type=str,
        default="speechbrain/tts-hifigan-libritts-16kHz",
        help="HuggingFace model ID or local path for HiFi-GAN vocoder.",
    )
    parser.add_argument(
        "--speaker_embedding",
        type=str,
        default=None,
        help="Path to a .pt file containing speaker embedding tensor. "
        "Required for multi-speaker models.",
    )
    parser.add_argument(
        "--output_wav",
        type=str,
        default="synthesized_speech.wav",
        help="Output wav file path (default: synthesized_speech.wav).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Computation device (default: cpu).",
    )
    parser.add_argument(
        "--sample_rate",
        type=int,
        default=16000,
        help="Output sample rate (default: 16000).",
    )
    args = parser.parse_args()

    logger.info("Loading models...")

    # Load vocoder
    from speechbrain.inference.vocoders import HIFIGAN

    vocoder = HIFIGAN.from_hparams(
        source=args.vocoder_source,
        run_opts={"device": args.device},
    )

    # Load Tacotron2
    from speechbrain.inference.TTS import Tacotron2

    tacotron2 = Tacotron2.from_hparams(
        source=args.tacotron2_source,
        run_opts={"device": args.device},
    )

    logger.info(f"Synthesizing: '{args.text}'")

    # Load speaker embedding if provided
    spk_emb = None
    if args.speaker_embedding:
        spk_emb = torch.load(args.speaker_embedding, map_location=args.device)
        if spk_emb.dim() == 1:
            spk_emb = spk_emb.unsqueeze(0)
        logger.info(f"Loaded speaker embedding from {args.speaker_embedding}")

    # Generate mel-spectrogram from text
    if spk_emb is not None:
        mel_output, mel_length, alignment = tacotron2.encode_text(
            args.text, spk_emb=spk_emb
        )
    else:
        mel_output, mel_length, alignment = tacotron2.encode_text(args.text)

    # Convert mel-spectrogram to waveform
    waveforms = vocoder.decode_batch(mel_output)

    # Save output
    os.makedirs(os.path.dirname(os.path.abspath(args.output_wav)), exist_ok=True)
    torchaudio.save(
        args.output_wav,
        waveforms.squeeze(1).cpu(),
        args.sample_rate,
    )

    logger.info(f"Synthesized speech saved to {args.output_wav}")
    logger.info(f"Duration: {waveforms.shape[-1] / args.sample_rate:.2f}s")


if __name__ == "__main__":
    main()
