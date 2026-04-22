import argparse
import os
import sys
from pathlib import Path

import torch


def _resolve_generator_model(stargan_repo_path: Path):
    """
    Imports StarGAN v2 Generator class from a local cloned repo.
    """
    sys.path.insert(0, str(stargan_repo_path))
    try:
        from core.model import Generator  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "Impossible d'importer Generator depuis core.model. "
            "Verifiez que --stargan-repo pointe vers le repo StarGAN v2."
        ) from exc
    return Generator


def _extract_generator_state_dict(checkpoint_obj):
    """
    Handles common checkpoint layouts.
    """
    if isinstance(checkpoint_obj, dict):
        for key in ["generator", "nets.generator", "model", "state_dict", "G"]:
            if key in checkpoint_obj and isinstance(checkpoint_obj[key], dict):
                return checkpoint_obj[key]
        if all(isinstance(v, torch.Tensor) for v in checkpoint_obj.values()):
            return checkpoint_obj
    raise RuntimeError(
        "Checkpoint non reconnu. "
        "Attendu: state dict direct ou dict contenant generator/state_dict."
    )


def _build_dummy_style(batch_size: int, style_dim: int, device: torch.device) -> torch.Tensor:
    return torch.zeros((batch_size, style_dim), dtype=torch.float32, device=device)


def main():
    parser = argparse.ArgumentParser(
        description="Exporte un générateur StarGAN v2 en TorchScript (.ts) pour TruthLens."
    )
    parser.add_argument(
        "--stargan-repo",
        required=True,
        help="Chemin local du repo StarGAN v2 (contenant core/model.py).",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Chemin du checkpoint générateur (.pt/.pth).",
    )
    parser.add_argument(
        "--output",
        default="models_saved/stargan_v2_generator.ts",
        help="Chemin du fichier TorchScript de sortie.",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=256,
        help="Taille d'entrée image attendue par le modèle.",
    )
    parser.add_argument(
        "--style-dim",
        type=int,
        default=64,
        help="Dimension style StarGAN v2 (souvent 64).",
    )
    parser.add_argument(
        "--max-conv-dim",
        type=int,
        default=512,
        help="Valeur max_conv_dim de l'architecture StarGAN v2.",
    )
    parser.add_argument(
        "--w-hpf",
        type=int,
        default=1,
        help="w_hpf utilise lors de l'entrainement (CelebA-HQ: 1, AFHQ: 0).",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force export sur CPU.",
    )
    args = parser.parse_args()

    stargan_repo_path = Path(args.stargan_repo).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    output_path = Path(args.output).resolve()

    if not stargan_repo_path.exists():
        raise FileNotFoundError(f"Repo introuvable: {stargan_repo_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint introuvable: {checkpoint_path}")

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    print(f"[INFO] Device export: {device}")

    Generator = _resolve_generator_model(stargan_repo_path)
    generator = Generator(
        img_size=args.img_size,
        style_dim=args.style_dim,
        max_conv_dim=args.max_conv_dim,
        w_hpf=args.w_hpf,
    ).to(device)

    ckpt_obj = torch.load(checkpoint_path, map_location=device)
    state_dict = _extract_generator_state_dict(ckpt_obj)
    missing, unexpected = generator.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[WARN] Missing keys: {len(missing)}")
    if unexpected:
        print(f"[WARN] Unexpected keys: {len(unexpected)}")

    generator.eval()

    dummy_x = torch.randn(1, 3, args.img_size, args.img_size, device=device)
    dummy_s = _build_dummy_style(1, args.style_dim, device)

    class WrappedGenerator(torch.nn.Module):
        def __init__(self, gen):
            super().__init__()
            self.gen = gen

        def forward(self, x, style_or_domain):
            # Maintains compatibility with TruthLens backend call signatures.
            if style_or_domain.ndim == 1:
                style = torch.zeros((x.shape[0], args.style_dim), device=x.device, dtype=x.dtype)
            else:
                style = style_or_domain
            return self.gen(x, style)

    wrapped = WrappedGenerator(generator).to(device).eval()

    print("[INFO] Tracing TorchScript...")
    traced = torch.jit.trace(wrapped, (dummy_x, dummy_s), strict=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(output_path))
    print(f"[OK] Export termine: {output_path}")


if __name__ == "__main__":
    main()
