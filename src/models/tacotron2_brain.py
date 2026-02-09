"""
Tacotron2 Brain Subclass

Implements the SpeechBrain Brain subclass for training the zero-shot
multi-speaker Tacotron2 text-to-speech model. Handles forward pass,
loss computation, learning rate annealing, checkpoint management,
and inference sample generation.

The model predicts mel-spectrograms from text sequences conditioned
on precomputed speaker embeddings. Loss combines mel reconstruction,
gate prediction (stop token), guided attention, and optional speaker
embedding consistency.

Authors:
    Based on SpeechBrain recipe by Georges Abous-Rjeili (2021),
    Artem Ploujnikov (2021), Yingzhi Wang (2022), Pradnya Kandarkar (2023)
"""

import logging
import os
from typing import Optional, Tuple

import torch
import torchaudio

import speechbrain as sb
from speechbrain.utils.data_utils import scalarize

logger = logging.getLogger(__name__)


class Tacotron2Brain(sb.Brain):
    """Brain implementation for multi-speaker Tacotron2 TTS training.

    This class orchestrates the training loop, including:
    - Forward pass through the Tacotron2 model
    - Composite loss computation (mel + gate + guided attention)
    - Learning rate annealing via Noam scheduler
    - Periodic inference sample generation
    - Checkpoint management with configurable retention

    The model is conditioned on speaker embeddings to enable
    multi-speaker synthesis from a single model.
    """

    def on_fit_start(self) -> None:
        """Initialize training state and optional vocoder for audio logging."""
        self.hparams.progress_sample_logger.reset()
        self.last_epoch = 0
        self.last_batch = None
        self.last_preds = None

        if self.hparams.log_audio_samples:
            from speechbrain.inference.vocoders import HIFIGAN

            self.vocoder = HIFIGAN.from_hparams(
                source=self.hparams.vocoder,
                savedir=self.hparams.vocoder_savedir,
                run_opts={"device": self.device},
                freeze_params=True,
            )

        self.last_loss_stats = {}
        return super().on_fit_start()

    def compute_forward(
        self, batch: Tuple, stage: sb.Stage
    ) -> Tuple[torch.Tensor, ...]:
        """Run the Tacotron2 forward pass.

        Arguments
        ---------
        batch : tuple
            A single training batch.
        stage : sb.Stage
            Current training stage (TRAIN, VALID, or TEST).

        Returns
        -------
        tuple
            Model outputs: (mel_out, mel_out_postnet, gate_out,
            alignments, pred_mel_lengths).
        """
        effective_batch = self.batch_to_device(batch)
        inputs, y, num_items, _, _, spk_embs, spk_ids = effective_batch
        _, input_lengths, _, _, _ = inputs
        max_input_length = input_lengths.max().item()

        return self.modules.model(
            inputs, spk_embs, alignments_dim=max_input_length
        )

    def fit_batch(self, batch: Tuple) -> torch.Tensor:
        """Fit a single batch and apply learning rate annealing.

        Arguments
        ---------
        batch : tuple
            A training batch.

        Returns
        -------
        torch.Tensor
            Detached loss value.
        """
        result = super().fit_batch(batch)
        self.hparams.lr_annealing(self.optimizer)
        return result

    def compute_objectives(
        self,
        predictions: Tuple[torch.Tensor, ...],
        batch: Tuple,
        stage: sb.Stage,
    ) -> torch.Tensor:
        """Compute loss from predicted and target mel-spectrograms.

        Arguments
        ---------
        predictions : tuple
            Model outputs from compute_forward.
        batch : tuple
            The current batch.
        stage : sb.Stage
            Current training stage.

        Returns
        -------
        torch.Tensor
            Scalar loss for backpropagation.
        """
        effective_batch = self.batch_to_device(batch)
        self.last_batch = effective_batch
        self.last_preds = predictions
        self._remember_sample(effective_batch, predictions)
        loss = self._compute_loss(predictions, effective_batch, stage)
        return loss

    def _compute_loss(
        self,
        predictions: Tuple[torch.Tensor, ...],
        batch: Tuple,
        stage: sb.Stage,
    ) -> torch.Tensor:
        """Compute composite loss and update statistics.

        Loss components:
        - Mel-spectrogram reconstruction (L1 + MSE)
        - Gate prediction (BCE for stop token)
        - Guided attention (encourages monotonic alignment)
        - Speaker embedding consistency (future work)

        Arguments
        ---------
        predictions : tuple
            Model predictions.
        batch : tuple
            Processed batch data.
        stage : sb.Stage
            Current training stage.

        Returns
        -------
        torch.Tensor
            Combined loss value.
        """
        inputs, targets, num_items, labels, wavs, spk_embs, spk_ids = batch
        text_padded, input_lengths, _, max_len, output_lengths = inputs

        # Speaker embedding input for consistency loss (WIP)
        spk_emb_input = None

        loss_stats = self.hparams.criterion(
            predictions,
            targets,
            input_lengths,
            output_lengths,
            spk_emb_input,
            self.last_epoch,
        )
        self.last_loss_stats[stage] = scalarize(loss_stats)
        return loss_stats.loss

    def _remember_sample(
        self, batch: Tuple, predictions: Tuple[torch.Tensor, ...]
    ) -> None:
        """Store spectrograms and batch data for progress logging."""
        inputs, targets, num_items, labels, wavs, spk_embs, spk_ids = batch
        text_padded, input_lengths, _, max_len, output_lengths = inputs
        mel_target, _ = targets
        mel_out, mel_out_postnet, gate_out, alignments, pred_mel_lengths = predictions

        alignments_max = (
            alignments[0]
            .max(dim=-1)
            .values.max(dim=-1)
            .values.unsqueeze(-1)
            .unsqueeze(-1)
        )
        alignments_output = alignments[0].T.flip(dims=(1,)) / alignments_max

        self.hparams.progress_sample_logger.remember(
            target=self._get_spectrogram_sample(mel_target),
            output=self._get_spectrogram_sample(mel_out),
            output_postnet=self._get_spectrogram_sample(mel_out_postnet),
            alignments=alignments_output,
            raw_batch=self.hparams.progress_sample_logger.get_batch_sample(
                {
                    "text_padded": text_padded,
                    "input_lengths": input_lengths,
                    "mel_target": mel_target,
                    "mel_out": mel_out,
                    "mel_out_postnet": mel_out_postnet,
                    "max_len": max_len,
                    "output_lengths": output_lengths,
                    "gate_out": gate_out,
                    "alignments": alignments,
                    "labels": labels,
                    "wavs": wavs,
                    "spk_embs": spk_embs,
                    "spk_ids": spk_ids,
                }
            ),
        )

    def batch_to_device(self, batch: Tuple) -> Tuple:
        """Transfer batch tensors to the computation device.

        Arguments
        ---------
        batch : tuple
            Raw batch from the dataloader.

        Returns
        -------
        tuple
            Batch with all tensors moved to self.device.
        """
        (
            text_padded,
            input_lengths,
            mel_padded,
            gate_padded,
            output_lengths,
            len_x,
            labels,
            wavs,
            spk_embs,
            spk_ids,
        ) = batch
        text_padded = text_padded.to(self.device, non_blocking=True).long()
        input_lengths = input_lengths.to(self.device, non_blocking=True).long()
        max_len = torch.max(input_lengths.data).item()
        mel_padded = mel_padded.to(self.device, non_blocking=True).float()
        gate_padded = gate_padded.to(self.device, non_blocking=True).float()
        output_lengths = output_lengths.to(self.device, non_blocking=True).long()

        x = (text_padded, input_lengths, mel_padded, max_len, output_lengths)
        y = (mel_padded, gate_padded)
        len_x = torch.sum(output_lengths)
        spk_embs = spk_embs.to(self.device, non_blocking=True).float()

        return (x, y, len_x, labels, wavs, spk_embs, spk_ids)

    def _get_spectrogram_sample(self, raw: torch.Tensor) -> torch.Tensor:
        """Convert raw spectrogram to image-friendly format.

        Applies sqrt(exp(raw)) transformation for visualization.

        Arguments
        ---------
        raw : torch.Tensor
            Raw model spectrogram output.

        Returns
        -------
        torch.Tensor
            Transformed spectrogram.
        """
        return torch.sqrt(torch.exp(raw[0]))

    def on_stage_end(
        self, stage: sb.Stage, stage_loss: float, epoch: Optional[int]
    ) -> None:
        """Handle end-of-stage logging, checkpointing, and sample generation.

        Arguments
        ---------
        stage : sb.Stage
            The completed stage.
        stage_loss : float
            Average loss for the stage.
        epoch : int or None
            Current epoch number (None during test).
        """
        # Log training samples every 10 epochs
        if stage == sb.Stage.TRAIN and (
            self.hparams.epoch_counter.current % 10 == 0
        ):
            if self.last_batch is None:
                return

            train_sample_path = os.path.join(
                self.hparams.progress_sample_path,
                str(self.hparams.epoch_counter.current),
            )
            os.makedirs(train_sample_path, exist_ok=True)

            _, targets, _, labels, wavs, spk_embs, spk_ids = self.last_batch

            with open(
                os.path.join(train_sample_path, "train_input_text.txt"),
                "w",
                encoding="utf-8",
            ) as f:
                f.write(labels[0])

            torchaudio.save(
                os.path.join(train_sample_path, "train_input_audio.wav"),
                sb.dataio.dataio.read_audio(wavs[0]).unsqueeze(0),
                self.hparams.sample_rate,
            )

            _, mel_out_postnet, _, _, _ = self.last_preds

            if self.hparams.log_audio_samples:
                waveform_ss = self.vocoder.decode_batch(mel_out_postnet[0])
                torchaudio.save(
                    os.path.join(train_sample_path, "train_output_audio.wav"),
                    waveform_ss.squeeze(1).cpu(),
                    self.hparams.sample_rate,
                )

        if stage == sb.Stage.VALID:
            lr = self.optimizer.param_groups[-1]["lr"]
            self.last_epoch = epoch

            self.hparams.train_logger.log_stats(
                stats_meta={"Epoch": epoch, "lr": lr},
                train_stats=self.last_loss_stats[sb.Stage.TRAIN],
                valid_stats=self.last_loss_stats[sb.Stage.VALID],
            )

            epoch_metadata = {
                **{"epoch": epoch},
                **self.last_loss_stats[sb.Stage.VALID],
            }
            self.checkpointer.save_and_keep_only(
                meta=epoch_metadata,
                min_keys=["loss"],
                ckpt_predicate=(
                    (
                        lambda ckpt: (
                            ckpt.meta["epoch"]
                            % self.hparams.keep_checkpoint_interval
                            != 0
                        )
                    )
                    if self.hparams.keep_checkpoint_interval is not None
                    else None
                ),
            )

            output_progress_sample = (
                self.hparams.progress_samples
                and epoch % self.hparams.progress_samples_interval == 0
            )
            if output_progress_sample:
                self.run_inference_sample(sb.Stage.VALID)
                self.hparams.progress_sample_logger.save(epoch)

        if stage == sb.Stage.TEST:
            self.hparams.train_logger.log_stats(
                {"Epoch loaded": self.hparams.epoch_counter.current},
                test_stats=self.last_loss_stats[sb.Stage.TEST],
            )
            if self.hparams.progress_samples:
                self.run_inference_sample(sb.Stage.TEST)
                self.hparams.progress_sample_logger.save("test")

    def run_inference_sample(self, stage: sb.Stage) -> None:
        """Generate an inference sample for monitoring training progress.

        Runs the model in inference mode (autoregressive, no teacher forcing)
        and optionally synthesizes audio using the vocoder.

        Arguments
        ---------
        stage : sb.Stage
            Current stage (VALID or TEST).
        """
        if self.last_batch is None:
            return

        inputs, targets, _, labels, wavs, spk_embs, spk_ids = self.last_batch
        text_padded, input_lengths, _, _, _ = inputs

        mel_out, _, _ = self.hparams.model.infer(
            text_padded[:1], spk_embs[:1], input_lengths[:1]
        )
        self.hparams.progress_sample_logger.remember(
            inference_mel_out=self._get_spectrogram_sample(mel_out)
        )

        if stage == sb.Stage.VALID:
            inf_sample_path = os.path.join(
                self.hparams.progress_sample_path,
                str(self.hparams.epoch_counter.current),
            )
            os.makedirs(inf_sample_path, exist_ok=True)

            with open(
                os.path.join(inf_sample_path, "inf_input_text.txt"),
                "w",
                encoding="utf-8",
            ) as f:
                f.write(labels[0])

            torchaudio.save(
                os.path.join(inf_sample_path, "inf_input_audio.wav"),
                sb.dataio.dataio.read_audio(wavs[0]).unsqueeze(0),
                self.hparams.sample_rate,
            )

            if self.hparams.log_audio_samples:
                waveform_ss = self.vocoder.decode_batch(mel_out)
                torchaudio.save(
                    os.path.join(inf_sample_path, "inf_output_audio.wav"),
                    waveform_ss.squeeze(1).cpu(),
                    self.hparams.sample_rate,
                )
