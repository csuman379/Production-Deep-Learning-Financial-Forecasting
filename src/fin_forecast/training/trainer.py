"""PyTorch trainer with T4/P100-safe AMP auto-detection and resumeable checkpointing."""

from __future__ import annotations

import logging
import math
import platform
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from fin_forecast.data.dataset import make_torch_dataset
from fin_forecast.evaluation.metrics import rmse
from fin_forecast.models.losses import build_torch_quantile_loss, multi_quantile_pinball_np

logger = logging.getLogger(__name__)


@dataclass
class TrainResult:
    best_val_loss: float
    best_epoch: int
    best_checkpoint: Path
    last_checkpoint: Path
    history: list[dict[str, float]]


def _select_device_and_amp(use_amp: bool, device_preference: str = "auto"):
    import torch

    pref = device_preference.lower()
    if pref == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but unavailable; falling back cleanly to CPU.")
        pref = "cpu"

    if pref in ("auto", "cuda") and torch.cuda.is_available():
        device = torch.device("cuda")
        if use_amp:
            if torch.cuda.is_bf16_supported():
                return device, True, torch.bfloat16
            # T4 (Turing) and P100 (Pascal) lack native bf16 tensor cores -> use fp16 + GradScaler
            return device, True, torch.float16
        return device, False, torch.float32
    return torch.device("cpu"), False, torch.float32


class TorchTrainer:
    """Trains a PyTorch quantile forecaster with full epoch-level resume capability."""

    def __init__(
        self,
        model: Any,
        quantiles: Sequence[float],
        cfg: dict[str, Any],
        output_dir: Path,
        seed: int = 42,
    ) -> None:
        self.model = model
        self.quantiles = [float(q) for q in quantiles]
        self.median_idx = int(np.argmin([abs(q - 0.5) for q in self.quantiles]))
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.seed = seed

        self.device, self.amp_enabled, self.amp_dtype = _select_device_and_amp(
            bool(cfg.get("amp", True)),
            str(cfg.get("device", "auto")),
        )
        self.model.to(self.device)
        logger.info(
            "TorchTrainer device=%s amp=%s dtype=%s",
            self.device,
            self.amp_enabled,
            self.amp_dtype,
        )

    def _dataloader_workers(self) -> int:
        if platform.system().lower().startswith("win"):
            return int(self.cfg.get("num_workers_windows", 0))
        return int(self.cfg.get("num_workers_linux", 2))

    def _build_scheduler(self, optimizer: Any, epochs: int) -> tuple[Any, bool]:
        """Create configured LR scheduler; returns `(scheduler, steps_on_val_loss)`."""
        import torch

        sched_name = str(self.cfg.get("scheduler", "cosine")).lower()
        warmup_epochs = int(self.cfg.get("warmup_epochs", 0))

        if sched_name == "plateau":
            return (
                torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer,
                    mode="min",
                    factor=float(self.cfg.get("plateau_factor", 0.5)),
                    patience=int(self.cfg.get("plateau_patience", 3)),
                ),
                True,
            )

        if warmup_epochs > 0:
            def lr_lambda(ep: int) -> float:
                if ep < warmup_epochs:
                    return float(ep + 1) / float(max(1, warmup_epochs))
                progress = float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))
                return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

            return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda), False

        return (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, epochs),
                eta_min=float(self.cfg.get("cosine_eta_min", 1e-5)),
            ),
            False,
        )

    def _save_checkpoint(
        self,
        path: Path,
        epoch: int,
        best_val: float,
        best_epoch: int,
        optimizer: Any,
        scheduler: Any,
        scaler: Any,
        history: list[dict[str, float]],
    ) -> None:
        import torch

        state = {
            "epoch": epoch,
            "best_val": best_val,
            "best_epoch": best_epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict() if scaler is not None else None,
            "history": history,
            "rng_python": random.getstate(),
            "rng_numpy": np.random.get_state(),
            "rng_torch": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        tmp = path.with_suffix(".pt.tmp")
        torch.save(state, tmp)
        tmp.replace(path)

    def fit_dataloaders(
        self,
        train_loader: Any,
        val_loader: Any,
        y_val: np.ndarray,
        resume_from: Path | None = None,
    ) -> TrainResult:
        """Run full reproducible training loop over pre-built train/val DataLoaders."""
        import torch

        epochs = int(self.cfg.get("epochs", 40))
        lr = float(self.cfg.get("lr", 1e-3))
        weight_decay = float(self.cfg.get("weight_decay", 5e-4))
        grad_clip = float(self.cfg.get("grad_clip_norm", 1.0))
        patience = int(self.cfg.get("early_stopping_patience", 8))
        crossing_penalty = float(self.cfg.get("crossing_penalty", 0.0))
        pin_mem = self.device.type == "cuda"

        criterion = build_torch_quantile_loss(self.quantiles, crossing_penalty=crossing_penalty).to(
            self.device
        )
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler, step_on_val = self._build_scheduler(optimizer, epochs)
        use_grad_scaler = self.amp_enabled and self.amp_dtype == torch.float16
        scaler = (
            torch.amp.GradScaler("cuda", enabled=use_grad_scaler)
            if self.device.type == "cuda"
            else None
        )

        start_epoch = 0
        best_val = float("inf")
        best_epoch = -1
        bad_epochs = 0
        history: list[dict[str, float]] = []

        best_ckpt = self.output_dir / "best.pt"
        last_ckpt = self.output_dir / "last.pt"

        if resume_from is not None and Path(resume_from).exists():
            ckpt = torch.load(resume_from, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            scheduler.load_state_dict(ckpt["scheduler_state"])
            if scaler is not None and ckpt.get("scaler_state") is not None:
                scaler.load_state_dict(ckpt["scaler_state"])
            start_epoch = int(ckpt["epoch"]) + 1
            best_val = float(ckpt["best_val"])
            best_epoch = int(ckpt["best_epoch"])
            history = list(ckpt.get("history", []))
            random.setstate(ckpt["rng_python"])
            np.random.set_state(ckpt["rng_numpy"])
            torch.set_rng_state(ckpt["rng_torch"].cpu())
            if torch.cuda.is_available() and ckpt.get("rng_cuda") is not None:
                torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["rng_cuda"]])
            logger.info("Resumed training from %s at epoch %d", resume_from, start_epoch)

        for epoch in range(start_epoch, epochs):
            ep_t0 = time.perf_counter()
            self.model.train()
            train_loss_sum = 0.0
            n_train = 0

            for xb, tb, yb in train_loader:
                xb = xb.to(self.device, non_blocking=pin_mem)
                tb = tb.to(self.device, non_blocking=pin_mem)
                yb = yb.to(self.device, non_blocking=pin_mem)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.amp_enabled,
                ):
                    preds = self.model(xb, tb)
                    loss = criterion(preds, yb)

                if scaler is not None and use_grad_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                    optimizer.step()

                train_loss_sum += float(loss.detach().item()) * len(xb)
                n_train += len(xb)

            train_loss = train_loss_sum / max(1, n_train)
            val_preds = self.predict_loader(val_loader)
            val_loss = multi_quantile_pinball_np(y_val, val_preds, self.quantiles)
            val_rmse = rmse(y_val, val_preds[:, self.median_idx]) if len(val_preds) > 0 else float("nan")

            if step_on_val:
                scheduler.step(val_loss)
            else:
                scheduler.step()

            current_lr = float(optimizer.param_groups[0]["lr"])
            epoch_s = time.perf_counter() - ep_t0
            improved = val_loss < best_val - 1e-6
            record = {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "val_pinball": val_loss,
                "val_rmse": val_rmse,
                "lr": current_lr,
                "epoch_time_s": epoch_s,
            }
            history.append(record)
            logger.info(
                "epoch=%02d/%02d | train_loss=%.5f | val_pinball=%.5f | val_rmse=%.5f | lr=%.2e | time=%.2fs%s",
                epoch + 1,
                epochs,
                train_loss,
                val_loss,
                val_rmse,
                current_lr,
                epoch_s,
                " *" if improved else "",
            )

            if improved:
                best_val = val_loss
                best_epoch = epoch
                bad_epochs = 0
                torch.save(self.model.state_dict(), best_ckpt)
            else:
                bad_epochs += 1

            self._save_checkpoint(
                last_ckpt, epoch, best_val, best_epoch, optimizer, scheduler, scaler, history
            )
            if bad_epochs >= patience:
                logger.info(
                    "Early stopping triggered at epoch %d (best=%d, val_pinball=%.5f)",
                    epoch + 1,
                    best_epoch + 1,
                    best_val,
                )
                break

        if best_ckpt.exists():
            self.model.load_state_dict(
                torch.load(best_ckpt, map_location=self.device, weights_only=True)
            )
        return TrainResult(
            best_val_loss=best_val,
            best_epoch=best_epoch,
            best_checkpoint=best_ckpt,
            last_checkpoint=last_ckpt,
            history=history,
        )

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        tid_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        tid_val: np.ndarray,
        resume_from: Path | None = None,
    ) -> TrainResult:
        """Convenience wrapper building seeded DataLoaders from contiguous NumPy arrays."""
        import torch
        from torch.utils.data import DataLoader

        batch_size = int(self.cfg.get("batch_size", 256))
        num_workers = self._dataloader_workers()
        pin_mem = self.device.type == "cuda"

        generator = torch.Generator()
        generator.manual_seed(self.seed)

        train_loader = DataLoader(
            make_torch_dataset(x_train, y_train, tid_train),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_mem,
            drop_last=False,
            generator=generator,
        )
        val_loader = DataLoader(
            make_torch_dataset(x_val, y_val, tid_val),
            batch_size=batch_size * 2,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_mem,
        )
        return self.fit_dataloaders(train_loader, val_loader, y_val, resume_from=resume_from)

    def predict_loader(self, loader: Any) -> np.ndarray:
        import torch

        self.model.eval()
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for batch in loader:
                xb = batch[0].to(self.device)
                tb = batch[1].to(self.device)
                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.amp_enabled,
                ):
                    out = self.model(xb, tb)
                chunks.append(out.float().cpu().numpy())
        return (
            np.concatenate(chunks, axis=0)
            if chunks
            else np.empty((0, len(self.quantiles)), dtype=np.float32)
        )

    def predict_arrays(self, x: np.ndarray, ticker_ids: np.ndarray, batch_size: int = 512) -> np.ndarray:
        from torch.utils.data import DataLoader

        dummy_y = np.zeros(len(x), dtype=np.float32)
        ds = make_torch_dataset(x, dummy_y, ticker_ids)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        return self.predict_loader(loader)
