"""
Trainer for MoE -> MoE Distillation (DeepSeek-V2 -> CL-MoE)
Includes routing distribution distillation
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, get_cosine_schedule_with_warmup
from typing import Dict, Optional
import logging
from pathlib import Path
from tqdm import tqdm
import wandb

from .distillation_losses import compute_total_distillation_loss


logger = logging.getLogger(__name__)


class MoEToMoETrainer:
    """
    Trainer for distilling an MoE teacher into CL-MoE student.
    Includes both representation and routing distillation.

    Args:
        student_model: CL-MoE student model
        teacher_model_name: Name or path of MoE teacher model
        train_dataloader: Training data loader
        val_dataloader: Validation data loader (optional)
        config: Training configuration dictionary
        device: Device for training
    """

    def __init__(
        self,
        student_model: nn.Module,
        teacher_model_name: str,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        config: Optional[Dict] = None,
        device: str = 'cuda'
    ):
        self.student = student_model.to(device)
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.config = config or {}
        self.device = device

        # Load teacher model
        logger.info(f"Loading MoE teacher model: {teacher_model_name}")
        self.teacher = AutoModelForCausalLM.from_pretrained(
            teacher_model_name,
            torch_dtype=torch.bfloat16,
            device_map='auto',  # Distribute across available GPUs
            trust_remote_code=True
        )
        self.teacher.eval()

        # Freeze teacher
        for param in self.teacher.parameters():
            param.requires_grad = False

        # Setup optimizer
        self.setup_optimizer()

        # Training state
        self.global_step = 0
        self.epoch = 0
        self.best_val_loss = float('inf')

        # Temperature annealing schedule
        self.initial_temperature = self.config.get('initial_temperature', 2.0)
        self.final_temperature = self.config.get('final_temperature', 0.5)
        self.current_temperature = self.initial_temperature

        # Initialize logging
        if self.config.get('use_wandb', False):
            wandb.init(
                project=self.config.get('wandb_project', 'moe-to-moe-distillation'),
                config=self.config
            )

    def setup_optimizer(self):
        """Setup optimizer and learning rate scheduler"""
        # Different learning rates for router and experts
        router_params = []
        expert_params = []
        other_params = []

        for name, param in self.student.named_parameters():
            if 'router' in name:
                router_params.append(param)
            elif 'expert' in name:
                expert_params.append(param)
            else:
                other_params.append(param)

        param_groups = [
            {'params': router_params, 'lr': self.config.get('router_lr', 3e-4)},
            {'params': expert_params, 'lr': self.config.get('expert_lr', 1e-4)},
            {'params': other_params, 'lr': self.config.get('lr', 1e-4)}
        ]

        self.optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay=self.config.get('weight_decay', 0.01)
        )

        # Cosine schedule with warmup
        num_training_steps = len(self.train_dataloader) * self.config.get('num_epochs', 10)
        num_warmup_steps = int(num_training_steps * self.config.get('warmup_ratio', 0.05))

        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps
        )

    def update_temperature(self):
        """Anneal temperature over training"""
        num_training_steps = len(self.train_dataloader) * self.config.get('num_epochs', 10)
        progress = self.global_step / num_training_steps

        # Linear annealing
        self.current_temperature = (
            self.initial_temperature +
            (self.final_temperature - self.initial_temperature) * progress
        )

        # Update router temperatures
        for layer in self.student.layers:
            layer.router.set_temperature(self.current_temperature)

    def extract_teacher_routing(self, teacher_outputs):
        """
        Extract routing probabilities from teacher MoE model.
        This is model-specific and may need adjustment based on teacher architecture.

        Args:
            teacher_outputs: Teacher model outputs

        Returns:
            routing_probs: Averaged routing probabilities across layers
        """
        # DeepSeek-V2 specific extraction
        # Adjust this based on actual teacher model structure
        if hasattr(teacher_outputs, 'router_logits'):
            # If router logits are directly available
            routing_probs = torch.softmax(teacher_outputs.router_logits, dim=-1)
            # Average across layers
            routing_probs = routing_probs.mean(dim=0)  # Assuming shape [layers, B, S, num_experts]
            return routing_probs
        else:
            # Fallback: return None if routing info not available
            logger.warning("Teacher routing information not available")
            return None

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch"""
        self.student.train()
        total_loss = 0.0
        loss_components = {}

        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {self.epoch}")

        for batch_idx, batch in enumerate(progress_bar):
            # Update temperature
            self.update_temperature()

            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)

            # Forward pass - Teacher
            with torch.no_grad():
                teacher_outputs = self.teacher(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                    output_router_logits=True,  # Request routing info
                    return_dict=True
                )

            # Extract teacher routing
            teacher_routing = self.extract_teacher_routing(teacher_outputs)

            # Forward pass - Student
            student_outputs = self.student(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_hidden_states=True
            )

            # Prepare labels (shift for language modeling)
            labels = input_ids.clone()
            labels[:, :-1] = input_ids[:, 1:]
            labels[:, -1] = -100

            # Prepare teacher outputs dict
            teacher_dict = {
                'logits': teacher_outputs.logits,
                'hidden_states': teacher_outputs.hidden_states
            }
            if teacher_routing is not None:
                teacher_dict['routing_probs'] = teacher_routing

            # Compute loss
            loss_weights = self.config.get('loss_weights', {
                'hard': 0.3,
                'soft': 0.4,
                'hidden': 0.1,
                'routing': 0.1,  # Important for MoE->MoE
                'load_balance': 0.01
            })

            loss, loss_dict = compute_total_distillation_loss(
                student_outputs=student_outputs,
                teacher_outputs=teacher_dict,
                labels=labels,
                loss_weights=loss_weights,
                temperature=self.current_temperature
            )

            # Backward pass
            loss.backward()

            # Gradient clipping
            if self.config.get('max_grad_norm', 1.0) > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.student.parameters(),
                    self.config.get('max_grad_norm', 1.0)
                )

            # Optimizer step
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad()

            # Update metrics
            total_loss += loss.item()
            for k, v in loss_dict.items():
                loss_components[k] = loss_components.get(k, 0.0) + v

            self.global_step += 1

            # Update progress bar
            progress_bar.set_postfix({
                'loss': loss.item(),
                'temp': self.current_temperature,
                'lr': self.scheduler.get_last_lr()[0]
            })

            # Log to wandb
            if self.config.get('use_wandb') and self.global_step % self.config.get('log_interval', 100) == 0:
                # Get null-space stats
                null_space_stats = self.student.get_all_null_space_stats()
                avg_capacity = sum(
                    sum(expert_caps.values()) / len(expert_caps)
                    for expert_caps in null_space_stats.values()
                ) / len(null_space_stats)

                wandb.log({
                    'train/loss': loss.item(),
                    'train/temperature': self.current_temperature,
                    'train/learning_rate': self.scheduler.get_last_lr()[0],
                    'train/null_space_capacity': avg_capacity,
                    **{f'train/{k}': v for k, v in loss_dict.items()},
                    'global_step': self.global_step
                })

            # Save checkpoint
            if self.global_step % self.config.get('save_interval', 10000) == 0:
                self.save_checkpoint()

        # Average losses
        num_batches = len(self.train_dataloader)
        avg_loss = total_loss / num_batches
        avg_components = {k: v / num_batches for k, v in loss_components.items()}

        return {'loss': avg_loss, **avg_components}

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation"""
        if self.val_dataloader is None:
            return {}

        self.student.eval()
        total_loss = 0.0
        loss_components = {}

        for batch in tqdm(self.val_dataloader, desc="Validation"):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)

            # Teacher forward
            teacher_outputs = self.teacher(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                output_router_logits=True,
                return_dict=True
            )

            teacher_routing = self.extract_teacher_routing(teacher_outputs)

            # Student forward
            student_outputs = self.student(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_hidden_states=True
            )

            # Labels
            labels = input_ids.clone()
            labels[:, :-1] = input_ids[:, 1:]
            labels[:, -1] = -100

            # Teacher dict
            teacher_dict = {
                'logits': teacher_outputs.logits,
                'hidden_states': teacher_outputs.hidden_states
            }
            if teacher_routing is not None:
                teacher_dict['routing_probs'] = teacher_routing

            # Compute loss
            loss, loss_dict = compute_total_distillation_loss(
                student_outputs=student_outputs,
                teacher_outputs=teacher_dict,
                labels=labels,
                loss_weights=self.config.get('loss_weights', {}),
                temperature=self.current_temperature
            )

            total_loss += loss.item()
            for k, v in loss_dict.items():
                loss_components[k] = loss_components.get(k, 0.0) + v

        # Average
        num_batches = len(self.val_dataloader)
        avg_loss = total_loss / num_batches
        avg_components = {k: v / num_batches for k, v in loss_components.items()}

        return {'val_loss': avg_loss, **{f'val_{k}': v for k, v in avg_components.items()}}

    def train(self, num_epochs: Optional[int] = None):
        """Main training loop"""
        num_epochs = num_epochs or self.config.get('num_epochs', 10)

        logger.info(f"Starting MoE->MoE training for {num_epochs} epochs")

        for epoch in range(num_epochs):
            self.epoch = epoch

            # Train
            train_metrics = self.train_epoch()
            logger.info(f"Epoch {epoch} - Train Loss: {train_metrics['loss']:.4f}")

            # Validate
            if self.val_dataloader:
                val_metrics = self.validate()
                logger.info(f"Epoch {epoch} - Val Loss: {val_metrics['val_loss']:.4f}")

                # Log to wandb
                if self.config.get('use_wandb'):
                    wandb.log({**train_metrics, **val_metrics, 'epoch': epoch})

                # Save best model
                if val_metrics['val_loss'] < self.best_val_loss:
                    self.best_val_loss = val_metrics['val_loss']
                    self.save_checkpoint(is_best=True)

        logger.info("Training completed!")

    def save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint"""
        save_dir = Path(self.config.get('checkpoint_dir', 'ckpts'))
        save_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_name = f"checkpoint_step_{self.global_step}.pt"
        if is_best:
            checkpoint_name = "best_model.pt"

        checkpoint_path = save_dir / checkpoint_name

        torch.save({
            'model_state_dict': self.student.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'global_step': self.global_step,
            'epoch': self.epoch,
            'config': self.config,
            'temperature': self.current_temperature
        }, checkpoint_path)

        logger.info(f"Checkpoint saved to {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path: str):
        """Load checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.student.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.global_step = checkpoint['global_step']
        self.epoch = checkpoint['epoch']
        self.current_temperature = checkpoint.get('temperature', self.initial_temperature)

        logger.info(f"Checkpoint loaded from {checkpoint_path}")
