"""
HiFi-GAN Vocoder Brain Subclass

Implements the SpeechBrain Brain subclass for training the HiFi-GAN
neural vocoder. The vocoder converts mel-spectrograms into high-quality
speech waveforms using adversarial training with multiple discriminators.

Training alternates between:
1. Discriminator update: learns to distinguish real from synthesized audio
2. Generator update: learns to produce audio that fools the discriminator

Loss combines adversarial, feature matching, and mel-spectrogram
reconstruction objectives.

Authors:
    Based on SpeechBrain recipe by Duret Jarod (2021),
    Yingzhi Wang (2022), Pradnya Kandarkar (2022)
"""

import logging
import os
from typing import Dict, Optional, Tuple

import torch
import torchaudio

import speechbrain as sb
from speechbrain.utils.data_utils import scalarize

logger = logging.getLogger(__name__)


class HifiGanBrain(sb.Brain):
    """Brain implementation for HiFi-GAN vocoder training.

    Implements adversarial training with separate generator and
    discriminator optimizers. The generator uses transposed convolutions
    with multi-receptive field fusion blocks. The discriminator combines
    multi-period and multi-scale architectures.

    Loss components:
    - Generator: MSE adversarial + feature matching + L1 spectrogram
    - Discriminator: MSE between real/fake scores
    """

    def compute_forward(
        self, batch: sb.PaddedBatch, stage: sb.Stage
    ) -> Tuple[torch.Tensor, ...]:
        """Generate synthesized waveforms and compute discriminator scores.

        Arguments
        ---------
        batch : PaddedBatch
            Batch with mel-spectrograms and target audio.
        stage : sb.Stage
            Current training stage.

        Returns
        -------
        tuple
            (y_g_hat, scores_fake, feats_fake, scores_real, feats_real)
        """
        batch = batch.to(self.device)
        x, _ = batch.mel
        y, _ = batch.sig

        # Generate waveform from mel-spectrogram
        y_g_hat = self.modules.generator(x)[:, :, : y.size(2)]

        # Discriminator scores for real and synthesized audio
        scores_fake, feats_fake = self.modules.discriminator(y_g_hat.detach())
        scores_real, feats_real = self.modules.discriminator(y)

        return (y_g_hat, scores_fake, feats_fake, scores_real, feats_real)

    def compute_objectives(
        self,
        predictions: Tuple[torch.Tensor, ...],
        batch: sb.PaddedBatch,
        stage: sb.Stage,
    ) -> Dict[str, torch.Tensor]:
        """Compute combined generator and discriminator losses.

        Arguments
        ---------
        predictions : tuple
            Outputs from compute_forward.
        batch : PaddedBatch
            Current batch.
        stage : sb.Stage
            Current training stage.

        Returns
        -------
        dict
            Dictionary containing G_loss and D_loss.
        """
        batch = batch.to(self.device)
        x, _ = batch.mel
        y, _ = batch.sig

        self.last_batch = (x, y)
        self._remember_sample(self.last_batch, predictions)

        y_hat, scores_fake, feats_fake, scores_real, feats_real = predictions

        loss_g = self.hparams.generator_loss(
            stage, y_hat, y, scores_fake, feats_fake, feats_real
        )
        loss_d = self.hparams.discriminator_loss(scores_fake, scores_real)

        loss = {**loss_g, **loss_d}
        self.last_loss_stats[stage] = scalarize(loss)
        return loss

    def fit_batch(self, batch: sb.PaddedBatch) -> torch.Tensor:
        """Train discriminator and generator adversarially.

        The training alternates:
        1. Forward pass to get synthesized waveform
        2. Discriminator update on detached generator output
        3. Re-score with updated discriminator
        4. Generator update to minimize combined losses

        Arguments
        ---------
        batch : PaddedBatch
            Training batch.

        Returns
        -------
        torch.Tensor
            Detached generator loss.
        """
        batch = batch.to(self.device)
        y, _ = batch.sig

        outputs = self.compute_forward(batch, sb.core.Stage.TRAIN)
        (y_g_hat, scores_fake, feats_fake, scores_real, feats_real) = outputs

        # Train discriminator
        loss_d = self.compute_objectives(outputs, batch, sb.core.Stage.TRAIN)[
            "D_loss"
        ]
        self.optimizer_d.zero_grad()
        loss_d.backward()
        self.optimizer_d.step()

        # Re-score with updated discriminator for generator update
        scores_fake, feats_fake = self.modules.discriminator(y_g_hat)
        scores_real, feats_real = self.modules.discriminator(y)
        outputs = (y_g_hat, scores_fake, feats_fake, scores_real, feats_real)

        # Train generator
        loss_g = self.compute_objectives(outputs, batch, sb.core.Stage.TRAIN)[
            "G_loss"
        ]
        self.optimizer_g.zero_grad()
        loss_g.backward()
        self.optimizer_g.step()

        return loss_g.detach().cpu()

    def evaluate_batch(
        self, batch: sb.PaddedBatch, stage: sb.Stage
    ) -> torch.Tensor:
        """Evaluate a single batch using generator loss.

        Arguments
        ---------
        batch : PaddedBatch
            Evaluation batch.
        stage : sb.Stage
            Current stage.

        Returns
        -------
        torch.Tensor
            Detached generator loss.
        """
        out = self.compute_forward(batch, stage=stage)
        loss = self.compute_objectives(out, batch, stage=stage)
        return loss["G_loss"].detach().cpu()

    def on_fit_start(self) -> None:
        """Initialize training state."""
        self.last_epoch = 0
        self.last_batch = None
        self.last_loss_stats = {}
        return super().on_fit_start()

    def init_optimizers(self) -> None:
        """Initialize separate optimizers and schedulers for G and D.

        Called during on_fit_start after parameters are configured
        for DDP, JIT, etc.
        """
        if self.opt_class is not None:
            opt_g_class, opt_d_class, sch_g_class, sch_d_class = self.opt_class

            self.optimizer_g = opt_g_class(self.modules.generator.parameters())
            self.optimizer_d = opt_d_class(
                self.modules.discriminator.parameters()
            )
            self.scheduler_g = sch_g_class(self.optimizer_g)
            self.scheduler_d = sch_d_class(self.optimizer_d)

            if self.checkpointer is not None:
                self.checkpointer.add_recoverable("optimizer_g", self.optimizer_g)
                self.checkpointer.add_recoverable("optimizer_d", self.optimizer_d)
                self.checkpointer.add_recoverable("scheduler_g", self.scheduler_g)
                self.checkpointer.add_recoverable("scheduler_d", self.scheduler_d)

            self.optimizers_dict = {
                "optimizer_g": self.optimizer_g,
                "optimizer_d": self.optimizer_d,
            }

    def _remember_sample(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor],
        predictions: Tuple[torch.Tensor, ...],
    ) -> None:
        """Store samples for progress logging."""
        pass  # Logging handled in run_inference_sample

    def on_stage_end(
        self, stage: sb.Stage, stage_loss: float, epoch: Optional[int]
    ) -> None:
        """Handle end-of-stage logging, LR scheduling, and checkpointing.

        Arguments
        ---------
        stage : sb.Stage
            Completed stage.
        stage_loss : float
            Average loss for the stage.
        epoch : int or None
            Current epoch number.
        """
        if stage == sb.Stage.VALID:
            self.scheduler_g.step()
            self.scheduler_d.step()
            lr_g = self.optimizer_g.param_groups[-1]["lr"]
            lr_d = self.optimizer_d.param_groups[-1]["lr"]

            self.hparams.train_logger.log_stats(
                stats_meta={"Epoch": epoch, "lr_g": lr_g, "lr_d": lr_d},
                train_stats=self.last_loss_stats[sb.Stage.TRAIN],
                valid_stats=self.last_loss_stats[sb.Stage.VALID],
            )

            epoch_metadata = {
                **{"epoch": epoch},
                **self.last_loss_stats[sb.Stage.VALID],
            }
            self.checkpointer.save_and_keep_only(
                meta=epoch_metadata,
                end_of_epoch=True,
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

            self.run_inference_sample("Valid")

        if stage == sb.Stage.TEST:
            self.hparams.train_logger.log_stats(
                {"Epoch loaded": self.hparams.epoch_counter.current},
                test_stats=self.last_loss_stats[sb.Stage.TEST],
            )
            self.run_inference_sample("Test")

    def run_inference_sample(self, name: str) -> None:
        """Generate inference sample with weight normalization removed.

        Creates a copy of the generator without weight normalization
        for clean inference, then saves or logs the synthesized audio.

        Arguments
        ---------
        name : str
            Stage name ("Valid" or "Test").
        """
        with torch.no_grad():
            if self.last_batch is None:
                return
            x, y = self.last_batch

            # Create inference generator without weight norm
            inference_generator = type(self.hparams.generator)(
                in_channels=self.hparams.in_channels,
                out_channels=self.hparams.out_channels,
                resblock_type=self.hparams.resblock_type,
                resblock_dilation_sizes=self.hparams.resblock_dilation_sizes,
                resblock_kernel_sizes=self.hparams.resblock_kernel_sizes,
                upsample_kernel_sizes=self.hparams.upsample_kernel_sizes,
                upsample_initial_channel=self.hparams.upsample_initial_channel,
                upsample_factors=self.hparams.upsample_factors,
                inference_padding=self.hparams.inference_padding,
                cond_channels=self.hparams.cond_channels,
                conv_post_bias=self.hparams.conv_post_bias,
            ).to(self.device)

            inference_generator.load_state_dict(
                self.hparams.generator.state_dict()
            )
            inference_generator.remove_weight_norm()
            sig_out = inference_generator.inference(x)

        # Save audio samples
        folder = (
            self.hparams.epoch_counter.current if name == "Valid" else "test"
        )
        self._save_audio("target", y.squeeze(0), folder)
        self._save_audio("synthesized", sig_out.squeeze(0), folder)

    def _save_audio(
        self, name: str, data: torch.Tensor, epoch: object
    ) -> None:
        """Save a single wav file.

        Arguments
        ---------
        name : str
            Audio file name prefix.
        data : torch.Tensor
            Waveform data.
        epoch : int or str
            Epoch number or "test".
        """
        target_path = os.path.join(
            self.hparams.progress_sample_path, str(epoch)
        )
        os.makedirs(target_path, exist_ok=True)
        file_name = os.path.join(target_path, f"{name}.wav")
        torchaudio.save(file_name, data.cpu(), self.hparams.sample_rate)
