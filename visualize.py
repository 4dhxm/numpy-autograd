"""Live training dashboard visualization."""

from __future__ import annotations

from typing import List, Optional

import matplotlib

try:
    matplotlib.use(matplotlib.get_backend())
except Exception:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


class LiveDashboard:
    """A pair of live-updating loss/accuracy plots."""

    def __init__(self, title: str = "NanoNet training") -> None:
        self._epochs: List[int] = []
        self._tr_loss: List[float] = []
        self._va_loss: List[float] = []
        self._tr_acc: List[float] = []
        self._va_acc: List[float] = []

        plt.ion()
        self.fig, (self.ax_loss, self.ax_acc) = plt.subplots(1, 2, figsize=(11, 4))
        self.fig.suptitle(title)

        self.ax_loss.set_xlabel("epoch")
        self.ax_loss.set_ylabel("loss")
        self.ax_loss.set_title("Loss")
        (self._ln_tr_loss,) = self.ax_loss.plot([], [], label="train")
        (self._ln_va_loss,) = self.ax_loss.plot([], [], label="val")
        self.ax_loss.legend(loc="upper right")
        self.ax_loss.grid(alpha=0.3)

        self.ax_acc.set_xlabel("epoch")
        self.ax_acc.set_ylabel("accuracy")
        self.ax_acc.set_title("Accuracy")
        (self._ln_tr_acc,) = self.ax_acc.plot([], [], label="train")
        (self._ln_va_acc,) = self.ax_acc.plot([], [], label="val")
        self.ax_acc.legend(loc="lower right")
        self.ax_acc.grid(alpha=0.3)

        self.fig.tight_layout()

    def update(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        train_acc: float,
        val_acc: float,
    ) -> None:
        self._epochs.append(epoch)
        self._tr_loss.append(train_loss)
        self._va_loss.append(val_loss)
        self._tr_acc.append(train_acc)
        self._va_acc.append(val_acc)

        self._ln_tr_loss.set_data(self._epochs, self._tr_loss)
        self._ln_va_loss.set_data(self._epochs, self._va_loss)
        self._ln_tr_acc.set_data(self._epochs, self._tr_acc)
        self._ln_va_acc.set_data(self._epochs, self._va_acc)
        for ax in (self.ax_loss, self.ax_acc):
            ax.relim()
            ax.autoscale_view()
        try:
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()
        except Exception:
            pass

    def save(self, path: str = "training_curve.png") -> None:
        self.fig.savefig(path, dpi=120, bbox_inches="tight")

    def close(self) -> None:
        plt.ioff()
        plt.close(self.fig)
