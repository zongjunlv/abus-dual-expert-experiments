"""Run both experts and equal-weight fusion on a synthetic ABUS volume."""
import torch

from models import build_r2_model


def main() -> None:
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(42)
    volume = torch.rand(1, 1, 32, 32, 32, generator=generator)
    r3d = build_r2_model("R", seed=42, pretrained=False).eval()
    trimil = build_r2_model("T11", seed=1234, pretrained=False).eval()

    with torch.inference_mode():
        r3d_logits = r3d(volume)
        trimil_logits = trimil(volume)
        probabilities = ((r3d_logits + trimil_logits) * 0.5).softmax(dim=1)

    for scores in (r3d_logits, trimil_logits, probabilities):
        if scores.shape != (1, 2) or not torch.isfinite(scores).all():
            raise RuntimeError("Expected one finite score per class.")
    torch.testing.assert_close(probabilities.sum(dim=1), torch.ones(1))
    print("R3D logits", r3d_logits.tolist())
    print("TriMIL logits", trimil_logits.tolist())
    print("Fused probabilities", probabilities.tolist())


if __name__ == "__main__":
    main()
