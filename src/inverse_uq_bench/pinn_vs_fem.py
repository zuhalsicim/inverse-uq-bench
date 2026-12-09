"""PyTorch 2D Helmholtz PINN vs P1 FEM benchmark with ONNX export and runtime parity check."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from inverse_uq_bench.fem_ref import exact_u, solve_fem_2d


@dataclass(frozen=True)
class PinnVsFemResult:
    kappa: float
    reaction: float
    epochs: int
    final_pde_residual_rms: float
    pinn_l2_error: float
    fem32_l2_error: float
    fem64_l2_error: float
    onnx_max_abs_diff: float
    onnx_path: str | None


class DirichletPinn(nn.Module):
    """Hard-enforces u = 0 on boundary of [0, 1]^2 via x(1-x)y(1-y) * MLP(x, y)."""

    def __init__(self, hidden: int = 48) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        x = xy[:, 0:1]
        y = xy[:, 1:2]
        bc = 16.0 * x * (1.0 - x) * y * (1.0 - y)
        return bc * self.net(xy)


def train_pinn_and_compare(
    kappa: float = 1.0,
    reaction: float = 2.5,
    epochs: int = 350,
    n_colloc: int = 1024,
    seed: int = 7,
    onnx_out: Path | None = None,
) -> PinnVsFemResult:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = DirichletPinn(hidden=48)
    optimizer = torch.optim.Adam(model.parameters(), lr=8e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Interior collocation grid (stratified + jittered)
    side = int(math.sqrt(n_colloc))
    lin = torch.linspace(0.03, 0.97, side)
    gx, gy = torch.meshgrid(lin, lin, indexing="xy")
    xy_base = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)
    scale = 2.0 * math.pi * math.pi * kappa + reaction

    final_res_rms = 0.0
    for _ in range(epochs):
        xy = xy_base.clone().detach().requires_grad_(True)
        u = model(xy)
        grads = torch.autograd.grad(
            u, xy, grad_outputs=torch.ones_like(u), create_graph=True
        )[0]
        ux = grads[:, 0:1]
        uy = grads[:, 1:2]
        uxx = torch.autograd.grad(
            ux, xy, grad_outputs=torch.ones_like(ux), create_graph=True
        )[0][:, 0:1]
        uyy = torch.autograd.grad(
            uy, xy, grad_outputs=torch.ones_like(uy), create_graph=True
        )[0][:, 1:2]
        f = scale * torch.sin(math.pi * xy[:, 0:1]) * torch.sin(math.pi * xy[:, 1:2])
        residual = -kappa * (uxx + uyy) + reaction * u - f
        loss = torch.mean(residual**2)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        final_res_rms = float(torch.sqrt(loss.detach()).item())

    model.eval()
    eval_n = 64
    axis = np.linspace(0.0, 1.0, eval_n + 1, dtype=np.float32)
    ex, ey = np.meshgrid(axis, axis, indexing="xy")
    pts = np.stack([ex.ravel(), ey.ravel()], axis=1)
    with torch.no_grad():
        pred_torch = model(torch.from_numpy(pts)).numpy().reshape((eval_n + 1, eval_n + 1))

    ref = exact_u(ex.astype(np.float64), ey.astype(np.float64))
    h = 1.0 / eval_n
    pinn_l2 = float(math.sqrt(np.sum((pred_torch.astype(np.float64) - ref) ** 2) * h * h))

    fem32 = solve_fem_2d(32, kappa=kappa, reaction=reaction)
    fem64 = solve_fem_2d(64, kappa=kappa, reaction=reaction)

    # Export to ONNX and verify numerical parity in onnxruntime
    onnx_diff = 0.0
    onnx_str: str | None = None
    target_path = onnx_out
    if target_path is not None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        dummy = torch.from_numpy(pts[:16])
        torch.onnx.export(
            model,
            (dummy,),
            str(target_path),
            input_names=["xy"],
            output_names=["u"],
            dynamic_axes={"xy": {0: "batch"}, "u": {0: "batch"}},
            opset_version=18,
            dynamo=False,
        )
        sess = ort.InferenceSession(str(target_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(["u"], {"xy": pts})[0].reshape((eval_n + 1, eval_n + 1))
        onnx_diff = float(np.max(np.abs(ort_out - pred_torch)))
        onnx_str = str(target_path)

    return PinnVsFemResult(
        kappa=kappa,
        reaction=reaction,
        epochs=epochs,
        final_pde_residual_rms=final_res_rms,
        pinn_l2_error=pinn_l2,
        fem32_l2_error=fem32.l2_error,
        fem64_l2_error=fem64.l2_error,
        onnx_max_abs_diff=onnx_diff,
        onnx_path=onnx_str,
    )
