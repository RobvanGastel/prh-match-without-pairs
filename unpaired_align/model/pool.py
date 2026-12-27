import torch

from ..ops import center, inverse_sqrt_covariance

POOLED = "pooled"


class EncoderPool:
    def __init__(self, features: dict[str, torch.Tensor], dim: int = 768, device: str = "cuda"):
        """Combine several encoders of the same items into one space (Yin et al., 2026).

        The centered embeddings are concatenated with equal weight and reduced with PCA. Every
        encoder also gets a rotation into the pooled space, so that a map fitted in the pool
        can be used with a single encoder afterwards.

        Args:
            features (dict[str, torch.Tensor]): Embeddings (N, D) of the same N items.
            dim (int, optional): Dimensions of the pooled space. Defaults to 768.
            device (str, optional): Device for the computation. Defaults to "cuda".
        """
        assert len({len(z) for z in features.values()}) == 1, "Encoders need the same items"
        self.device = device
        self.names = list(features)
        self.means = {k: z.mean(dim=0, keepdim=True) for k, z in features.items()}

        joint = self._concatenate(features)
        self.joint_mean = joint.mean(dim=0, keepdim=True)
        joint -= self.joint_mean
        axes = torch.linalg.eigh((joint.T @ joint).double()).eigenvectors
        self.axes = axes.flip(1)[:, :dim].float()
        latent = joint @ self.axes
        del joint
        self.means[POOLED] = latent.mean(dim=0, keepdim=True)
        self.latent = center(latent, self.means[POOLED])

        self.rotations = {POOLED: torch.eye(latent.shape[1], device=device)}
        self.whiteners = {POOLED: inverse_sqrt_covariance(self.latent)}
        for name in self.names:
            z = self(features, name)
            u, _, vh = torch.linalg.svd((z.T @ latent).double(), full_matrices=False)
            self.rotations[name] = (u @ vh).float()
            self.whiteners[name] = inverse_sqrt_covariance(z)

    def recenter(self, features: dict[str, torch.Tensor]):
        """Replace the means by those of `features`, which holds all encoders."""
        self.means |= {k: features[k].mean(dim=0, keepdim=True) for k in self.names}
        joint = self._concatenate(features)
        self.joint_mean = joint.mean(dim=0, keepdim=True)
        latent = (joint - self.joint_mean) @ self.axes
        self.means[POOLED] = latent.mean(dim=0, keepdim=True)

    def _concatenate(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        parts = [center(features[k], self.means[k]) for k in self.names]
        return torch.cat(parts, dim=1).to(self.device) / len(parts) ** 0.5

    def __call__(self, features: dict[str, torch.Tensor], name: str = POOLED) -> torch.Tensor:
        """Centered unit embeddings of one encoder, or of the pool when all are given."""
        if name != POOLED:
            return center(features[name], self.means[name]).to(self.device)
        latent = (self._concatenate(features) - self.joint_mean) @ self.axes
        return center(latent, self.means[POOLED])
