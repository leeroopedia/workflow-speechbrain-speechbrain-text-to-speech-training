# SpeechBrain Multi-Speaker Text-to-Speech Training

> Train a multi-speaker text-to-speech system using Tacotron2 with speaker embeddings and HiFi-GAN vocoder on LibriTTS.

## Overview

### What is this?

A complete pipeline for building a multi-speaker text-to-speech (TTS) system that converts text into natural-sounding speech. It uses two neural network models working together: Tacotron2 predicts mel-spectrograms from text, and HiFi-GAN converts those spectrograms into audio waveforms. Speaker embeddings allow the system to generate speech in different voices without retraining.

### Why use this?

Building a multi-speaker TTS system from scratch requires coordinating multiple training stages: data preparation, speaker embedding extraction, spectrogram model training, and vocoder training. This workflow provides the complete pipeline in a single, organized repository with SpeechBrain's training infrastructure handling distributed training, checkpointing, logging, and evaluation.

### When to use this?

Use this workflow when you need to:
- Build a custom TTS system that can speak in multiple voices
- Train on the LibriTTS corpus (or adapt to other multi-speaker datasets)
- Generate speech conditioned on speaker identity from a reference utterance

**Example use cases:**
- Voice assistant development with multiple speaker personas
- Audiobook generation with distinct narrator voices
- Accessibility applications that synthesize speech from text
- Speech-to-speech translation systems (synthesis component)

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU with at least 16GB VRAM (recommended)
- ~50GB disk space for LibriTTS dataset + model checkpoints
- LibriTTS dataset downloaded from [OpenSLR](https://www.openslr.org/60/)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-speechbrain-speechbrain-text-to-speech-training.git
cd workflow-speechbrain-speechbrain-text-to-speech-training
pip install -r requirements.txt
```

### Basic Usage

**Train Tacotron2 (spectrogram model):**
```bash
python scripts/train_tacotron2.py config/tacotron2/train.yaml \
    --data_folder /path/to/LibriTTS \
    --device cuda:0
```

**Train HiFi-GAN (vocoder):**
```bash
python scripts/train_hifigan.py config/hifigan/train.yaml \
    --data_folder /path/to/LibriTTS \
    --device cuda:0
```

**Synthesize speech:**
```bash
python scripts/synthesize.py \
    --text "Hello, this is a test of text to speech." \
    --tacotron2_source speechbrain/tts-tacotron2-ljspeech \
    --vocoder_source speechbrain/tts-hifigan-libritts-16kHz \
    --output_wav output.wav
```

---

## Project Structure

```
workflow-speechbrain-speechbrain-text-to-speech-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── tacotron2/
│   │   └── train.yaml          # Tacotron2 hyperparameters and model config
│   └── hifigan/
│       └── train.yaml          # HiFi-GAN hyperparameters and model config
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── libritts_prepare.py # LibriTTS data preparation and JSON manifests
│   │   ├── speaker_embeddings.py # Speaker embedding extraction with ECAPA-TDNN
│   │   └── dataset.py          # SpeechBrain dataset pipeline construction
│   ├── models/
│   │   ├── __init__.py
│   │   ├── tacotron2_brain.py  # Tacotron2 Brain subclass (training logic)
│   │   └── hifigan_brain.py    # HiFi-GAN Brain subclass (adversarial training)
│   ├── training/
│   │   └── __init__.py
│   └── utils/
│       └── __init__.py
├── scripts/
│   ├── train_tacotron2.py      # Main entry point for Tacotron2 training
│   ├── train_hifigan.py        # Main entry point for HiFi-GAN training
│   └── synthesize.py           # Inference script for speech synthesis
└── tests/
    ├── __init__.py
    └── test_data_prepare.py    # Tests for data preparation utilities
```

**Why this structure?** This is an ML training workflow with two distinct model training stages (Tacotron2 and HiFi-GAN) that share data preparation code. The structure separates:
- **config/** - YAML hyperparameters, one directory per model
- **src/data/** - Data preparation and pipeline code shared across models
- **src/models/** - SpeechBrain Brain subclasses defining training logic
- **scripts/** - Entry points that wire everything together
- **tests/** - Validation of data preparation utilities

---

## Configuration

Both models use SpeechBrain's HyperPyYAML configuration system. YAML files define model architectures, training hyperparameters, and data paths with cross-references (`!ref`) and object instantiation (`!new:`).

### Tacotron2 Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `epochs` | Total training epochs | `700` |
| `batch_size` | Training batch size | `32` |
| `learning_rate` | Initial learning rate (Noam scheduler) | `0.001` |
| `sample_rate` | Audio sample rate | `16000` |
| `n_mel_channels` | Mel-spectrogram frequency bins | `80` |
| `encoder_embedding_dim` | Text encoder dimension | `1024` |
| `decoder_rnn_dim` | Decoder RNN hidden size | `2048` |
| `spk_emb_size` | Speaker embedding dimension | `192` |
| `guided_attention_weight` | Guided attention loss weight | `25.0` |
| `gate_loss_weight` | Stop token prediction loss weight | `1.0` |
| `train_split` | LibriTTS training subsets | `["train-clean-100"]` |

### HiFi-GAN Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `epochs` | Total training epochs | `100` |
| `batch_size` | Training batch size | `64` |
| `learning_rate` | Initial learning rate | `0.0002` |
| `segment_size` | Audio segment size for training | `8192` |
| `upsample_factors` | Generator upsampling factors | `[8, 8, 2, 2]` |
| `upsample_initial_channel` | Generator initial channels | `512` |
| `resblock_kernel_sizes` | Residual block kernel sizes | `[3, 7, 11]` |

### Overriding Parameters

Override any parameter from the command line:
```bash
python scripts/train_tacotron2.py config/tacotron2/train.yaml \
    --data_folder /path/to/LibriTTS \
    --epochs 500 \
    --batch_size 16 \
    --learning_rate 0.0005
```

---

## Detailed Usage

### Step-by-Step Guide

The TTS training pipeline consists of 5 steps:

#### Step 1: LibriTTS Data Preparation

The training script automatically prepares LibriTTS data on first run. It creates JSON manifest files containing utterance metadata (audio path, duration, speaker ID, text). To use different subsets:

```bash
python scripts/train_tacotron2.py config/tacotron2/train.yaml \
    --data_folder /path/to/LibriTTS \
    --train_split '["train-clean-100", "train-clean-360"]'
```

#### Step 2: Speaker Embedding Extraction

Speaker embeddings are automatically computed using a pretrained ECAPA-TDNN model from HuggingFace (`speechbrain/spkrec-ecapa-voxceleb`). These 192-dimensional embeddings capture speaker identity and are cached as pickle files.

#### Step 3: Tacotron2 Training

The Tacotron2 model is trained with:
- **Teacher forcing**: Ground-truth mel frames as decoder input
- **Guided attention loss**: Encourages monotonic text-to-mel alignment
- **Gate loss**: Trains stop token prediction
- **Noam LR scheduling**: Warmup followed by decay

Progress samples (mel-spectrograms and audio) are saved every 10 epochs.

#### Step 4: HiFi-GAN Vocoder Training

Train the vocoder separately:
```bash
python scripts/train_hifigan.py config/hifigan/train.yaml \
    --data_folder /path/to/LibriTTS
```

The vocoder uses adversarial training:
- **Generator**: Mel-spectrogram to waveform conversion
- **Discriminator**: Multi-period + multi-scale architecture
- **Loss**: Adversarial + feature matching + L1 spectrogram

#### Step 5: Inference

After training both models, synthesize speech:
```bash
python scripts/synthesize.py \
    --text "Your text here." \
    --tacotron2_source /path/to/tacotron2/results \
    --vocoder_source /path/to/hifigan/results \
    --speaker_embedding /path/to/spk_emb.pt \
    --output_wav output.wav
```

### Advanced Options

**Distributed training:**
```bash
python -m torch.distributed.launch --nproc_per_node=4 \
    scripts/train_tacotron2.py config/tacotron2/train.yaml \
    --data_folder /path/to/LibriTTS \
    --distributed_launch
```

**Resume from checkpoint:**
Training automatically resumes from the latest checkpoint if one exists in the output folder.

**TensorBoard logging:**
```bash
python scripts/train_tacotron2.py config/tacotron2/train.yaml \
    --data_folder /path/to/LibriTTS \
    --use_tensorboard True
```

---

## Development

### Running Tests
```bash
pytest tests/
```

### Code Style
The codebase follows PEP 8 conventions with type hints on function signatures.

---

## References

- [SpeechBrain](https://github.com/speechbrain/speechbrain) - The underlying speech processing toolkit
- [LibriTTS](https://www.openslr.org/60/) - Multi-speaker English TTS corpus
- [Tacotron2](https://arxiv.org/abs/1712.05884) - Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions
- [HiFi-GAN](https://arxiv.org/abs/2010.05646) - Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis
- [ECAPA-TDNN](https://arxiv.org/abs/2005.07143) - Speaker embedding model used for multi-speaker conditioning

---

## License

This project follows the license terms of [SpeechBrain](https://github.com/speechbrain/speechbrain/blob/develop/LICENSE) (Apache 2.0).
