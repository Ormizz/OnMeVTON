import os
import time
import argparse
import torch
from PIL import Image
from fashn_vton import TryOnPipeline

# ── Device auto-detection ──────────────────────────────────────────────
if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

print(f"🖥️  Device : {device}")

# ── Weights path ───────────────────────────────────────────────────────
WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "weights")

# ── Pipeline (chargé une seule fois) ──────────────────────────────────
pipeline = TryOnPipeline(weights_dir=WEIGHTS_DIR, device=device)


def run_tryon(
    person_path: str,
    garment_path: str,
    category: str = "tops",           # "tops" | "bottoms" | "one-pieces"
    garment_photo_type: str = "flat-lay",  # "flat-lay" | "model"
    num_timesteps: int = 20,           # 20 = bon compromis vitesse/qualité
    guidance_scale: float = 1.5,
    seed: int = 42,
    segmentation_free: bool = True,
    output_path: str = "output.png",
):
    person  = Image.open(person_path).convert("RGB")
    garment = Image.open(garment_path).convert("RGB")

    print(f"Catégorie     : {category}")
    print(f"Type vêtement : {garment_photo_type}")
    print(f"Timesteps     : {num_timesteps}")
    print("Inférence en cours...")

    start = time.time()

    result = pipeline(
        person_image=person,
        garment_image=garment,
        category=category,
        garment_photo_type=garment_photo_type,
        num_timesteps=num_timesteps,
        guidance_scale=guidance_scale,
        seed=seed,
        segmentation_free=segmentation_free,
    )

    elapsed = time.time() - start
    print(f"Généré en {elapsed:.1f}s")

    result.images[0].save(output_path)
    print(f"Résultat : {output_path}")
    return result.images[0]


# ── CLI ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FASHN VTON v1.5 - Virtual Try-On")
    parser.add_argument("--person",              required=True,          help="Chemin image personne")
    parser.add_argument("--garment",             required=True,          help="Chemin image vêtement")
    parser.add_argument("--category",            default="tops",         choices=["tops", "bottoms", "one-pieces"])
    parser.add_argument("--garment_photo_type",  default="flat-lay",     choices=["flat-lay", "model"])
    parser.add_argument("--num_timesteps",       default=20, type=int,   help="Nombre de steps (moins = plus rapide)")
    parser.add_argument("--guidance_scale",      default=1.5, type=float)
    parser.add_argument("--seed",                default=42, type=int)
    parser.add_argument("--output",              default="output.png",   help="Chemin image de sortie")
    args = parser.parse_args()

    run_tryon(
        person_path=args.person,
        garment_path=args.garment,
        category=args.category,
        garment_photo_type=args.garment_photo_type,
        num_timesteps=args.num_timesteps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
        output_path=args.output,
    )