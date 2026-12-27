from copy import copy

import torch

from ..model import POOLED, EncoderPool
from ..ops import polar


class Alignment:
    def __init__(
        self,
        image_pool: EncoderPool,
        text_pool: EncoderPool,
        covariances: dict[tuple[str, str], torch.Tensor],
        weight: torch.Tensor | None = None,
        info: dict | None = None,
    ):
        """A fitted map between image and text encoders.

        Args:
            image_pool (EncoderPool): The pooled image encoders.
            text_pool (EncoderPool): The pooled text encoders.
            covariances (dict): Image-text covariance of matched items for every encoder pair.
            weight (torch.Tensor, optional): Rotation from the image pool to the text pool.
                Without it the rotations are fitted to the covariances.
            info (dict, optional): The candidates of the search with their held-out scores.
        """
        self.image_pool = image_pool
        self.text_pool = text_pool
        self.covariances = covariances
        self.weight = weight
        self.info = info or {}

    @torch.inference_mode()
    def embed(
        self,
        images: dict[str, torch.Tensor],
        texts: dict[str, torch.Tensor],
        image_encoder: str = POOLED,
        text_encoder: str = POOLED,
        readout: str = "cca",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bring images and texts into a shared space, compare them with cosine similarity.

        Args:
            images (dict[str, torch.Tensor]): Embeddings of new images. Contains at least
                `image_encoder`, or all image encoders of the fit for "pooled".
            texts (dict[str, torch.Tensor]): Embeddings of new texts, same as above.
            image_encoder (str, optional): Encoder to use. Defaults to "pooled".
            text_encoder (str, optional): Encoder to use. Defaults to "pooled".
            readout (str, optional): "cca" for retrieval, or "rotation", which preserves the
                distances between images. Defaults to "cca".

        Returns:
            tuple[torch.Tensor, torch.Tensor]: The image and text embeddings.
        """
        x = self.image_pool(images, image_encoder)
        y = self.text_pool(texts, text_encoder)
        if readout == "rotation":
            return x @ self._rotation(image_encoder, text_encoder), y
        if readout == "cca":
            proj_x, proj_y = self._cca(image_encoder, text_encoder)
            return (x.double() @ proj_x).float(), (y.double() @ proj_y).float()
        raise ValueError(f"Unknown readout: {readout}")

    def recenter(self, images: dict[str, torch.Tensor], texts: dict[str, torch.Tensor]):
        """Replace the means by those of other data, which does not have to be paired."""
        self.image_pool.recenter(images)
        self.text_pool.recenter(texts)
        return self

    def save(self, path: str):
        """Write the map without the embeddings of the items it was fitted on."""
        pools = copy(self.image_pool), copy(self.text_pool)
        for pool in pools:
            pool.latent, pool.device = None, "cpu"
        torch.save(Alignment(*pools, self.covariances, self.weight, self.info), path)

    @staticmethod
    def load(path: str) -> "Alignment":
        """Read a map written by `save`. It runs on the CPU, only open files you trust."""
        return torch.load(path, map_location="cpu", weights_only=False)

    def _rotation(self, image_encoder: str, text_encoder: str) -> torch.Tensor:
        if self.weight is None:
            return polar(self.covariances[image_encoder, text_encoder])
        rotation_x = self.image_pool.rotations[image_encoder]
        rotation_y = self.text_pool.rotations[text_encoder]
        return rotation_x @ self.weight @ rotation_y.T

    def _cca(self, image_encoder: str, text_encoder: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Canonical directions, each side weighted by the square root of the correlation."""
        white_x = self.image_pool.whiteners[image_encoder]
        white_y = self.text_pool.whiteners[text_encoder]
        cov = self.covariances[image_encoder, text_encoder].double()
        u, corr, vh = torch.linalg.svd(white_x @ cov @ white_y, full_matrices=False)
        scale = corr.clamp(0, 1).sqrt()
        return white_x @ u * scale, white_y @ vh.T * scale


@torch.inference_mode()
def fit_paired(
    images: dict[str, torch.Tensor],
    texts: dict[str, torch.Tensor],
    dim: int = 768,
    device: str = "cuda",
) -> Alignment:
    """The supervised reference, row i of the images belongs to row i of the texts."""
    image_pool, text_pool = EncoderPool(images, dim, device), EncoderPool(texts, dim, device)
    covariances = {}
    for text_name in [*texts, POOLED]:
        y = text_pool(texts, text_name)
        for image_name in [*images, POOLED]:
            covariances[image_name, text_name] = image_pool(images, image_name).T @ y / len(y)
    return Alignment(image_pool, text_pool, covariances)
