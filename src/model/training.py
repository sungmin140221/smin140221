"""Model Training Module"""

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.nn.parallel import DistributedDataParallel as DDP
from typing import Dict, List, Tuple, Optional
import wandb
from tqdm import tqdm
from pathlib import Path

from .architecture import TransformerModel


class Trainer:
    """Model Trainer with distributed training support"""

    def __init__(
        self,
        model: TransformerModel,
        device: str = "cuda",
        num_gpus: int = 1,
        use_amp: bool = True,
    ):
        self.model = model
        self.device = device
        self.num_gpus = num_gpus
        self.use_amp = use_amp
        self.best_loss = float("inf")

        # Setup model for distributed training if needed
        if num_gpus > 1:
            self.model = DDP(model, device_ids=list(range(num_gpus)))
        else:
            self.model.to(device)

        # Mixed precision training
        if use_amp:
            self.scaler = torch.cuda.amp.GradScaler()
        else:
            self.scaler = None

    def setup_optimizer(
        self,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.01,
        warmup_steps: int = 1000,
        total_steps: int = 100000,
    ) -> Tuple[AdamW, CosineAnnealingLR]:
        """Setup optimizer and scheduler"""
        optimizer = AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=total_steps - warmup_steps,
        )

        return optimizer, scheduler

    def train_epoch(
        self,
        train_dataloader,
        optimizer: AdamW,
        scheduler,
        gradient_accumulation_steps: int = 1,
        max_grad_norm: float = 1.0,
    ) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        progress_bar = tqdm(train_dataloader, desc="Training")
        for step, batch in enumerate(progress_bar):
            input_ids = batch["input_ids"].to(self.device)
            labels = batch["labels"].to(self.device)

            # Forward pass
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    logits = self.model(input_ids)
                    loss = nn.functional.cross_entropy(
                        logits.view(-1, self.model.module.vocab_size if isinstance(self.model, DDP) else self.model.vocab_size),
                        labels.view(-1),
                    )
            else:
                logits = self.model(input_ids)
                loss = nn.functional.cross_entropy(
                    logits.view(-1, self.model.module.vocab_size if isinstance(self.model, DDP) else self.model.vocab_size),
                    labels.view(-1),
                )

            # Backward pass
            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            # Gradient accumulation
            if (step + 1) % gradient_accumulation_steps == 0:
                if self.use_amp:
                    self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)

                if self.use_amp:
                    self.scaler.step(optimizer)
                    self.scaler.update()
                else:
                    optimizer.step()

                optimizer.zero_grad()
                scheduler.step()

            total_loss += loss.item()
            num_batches += 1

            progress_bar.set_postfix({"loss": total_loss / num_batches})

        return total_loss / num_batches

    def validate(
        self,
        val_dataloader,
    ) -> float:
        """Validate model"""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            progress_bar = tqdm(val_dataloader, desc="Validating")
            for batch in progress_bar:
                input_ids = batch["input_ids"].to(self.device)
                labels = batch["labels"].to(self.device)

                logits = self.model(input_ids)
                loss = nn.functional.cross_entropy(
                    logits.view(-1, self.model.module.vocab_size if isinstance(self.model, DDP) else self.model.vocab_size),
                    labels.view(-1),
                )

                total_loss += loss.item()
                num_batches += 1
                progress_bar.set_postfix({"loss": total_loss / num_batches})

        return total_loss / num_batches

    def save_checkpoint(self, filepath: str, epoch: int, loss: float) -> None:
        """Save model checkpoint"""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "epoch": epoch,
            "loss": loss,
            "model": self.model.module.state_dict() if isinstance(self.model, DDP) else self.model.state_dict(),
            "config": self.model.module.config if isinstance(self.model, DDP) else self.model.config,
        }

        torch.save(checkpoint, filepath)

    def load_checkpoint(self, filepath: str) -> Dict:
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint["model"])
        return checkpoint
