import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

# name: (torch hub repository, model, name of the register tokens, dtype)
# DINOv3 overflows in half precision on GPUs without bfloat16
IMAGE_ENCODERS = {
    "dinov2_b": ("facebookresearch/dinov2", "dinov2_vitb14", "x_norm_regtokens", torch.half),
    "dinov2_g": ("facebookresearch/dinov2", "dinov2_vitg14", "x_norm_regtokens", torch.half),
    "dinov3_l": ("facebookresearch/dinov3", "dinov3_vitl16", "x_storage_tokens", torch.float),
    "dinov3_h": ("facebookresearch/dinov3", "dinov3_vith16plus", "x_storage_tokens", torch.float),
}
TEXT_ENCODERS = {
    "mpnet": "sentence-transformers/all-mpnet-base-v2",
    "qwen3": "Qwen/Qwen3-Embedding-8B",
    "platonic_jepa": "galilai-group/platonic-jepa-wiki-bert-l",
}


class MeanToken(nn.Module):
    def __init__(self, encoder: nn.Module, register_key: str):
        """The mean over the class, register and patch tokens of a DINO encoder."""
        super().__init__()
        self.encoder = encoder
        self.register_key = register_key

    def forward(self, x, return_patches: bool = False):
        features = self.encoder.forward_features(x)
        tokens = [
            features["x_norm_clstoken"][:, None],
            features[self.register_key],
            features["x_norm_patchtokens"],
        ]
        embedding = torch.cat(tokens, dim=1).mean(dim=1)
        return (embedding, features["x_norm_patchtokens"]) if return_patches else embedding


def get_transform(size: int = 224) -> v2.Compose:
    return v2.Compose(
        [
            v2.ToImage(),
            v2.Resize((size, size), antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def load_image_encoder(name: str, weights: str | None = None, device: str = "cuda") -> MeanToken:
    """Load a frozen encoder.

    Args:
        name (str): One of `IMAGE_ENCODERS`.
        weights (str, optional): Path to the weights. Needed for DINOv3, for which access has
            to be requested. Defaults to None.
        device (str, optional): Defaults to "cuda".
    """
    repo, model, register_key, dtype = IMAGE_ENCODERS[name]
    kwargs = {"weights": weights} if weights else {}
    encoder = MeanToken(torch.hub.load(repo, model, **kwargs), register_key)
    return encoder.to(device, dtype if device == "cuda" else torch.float).eval()


@torch.inference_mode()
def encode_images(
    dataset: Dataset, name: str, weights: str | None = None, batch_size: int = 64
) -> torch.Tensor:
    """Embed all images of a dataset.

    Args:
        dataset (Dataset): Returns images transformed with `get_transform`.
        name (str): One of `IMAGE_ENCODERS`.
        weights (str, optional): Path to the weights, see `load_image_encoder`.
        batch_size (int, optional): Defaults to 64.

    Returns:
        torch.Tensor: The embeddings (N, D).
    """
    encoder = load_image_encoder(name, weights)
    dtype = IMAGE_ENCODERS[name][-1]
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=4, pin_memory=True)
    return torch.cat([encoder(x.to("cuda", dtype)).float().cpu() for x in loader])


@torch.inference_mode()
def encode_texts(
    captions: list[list[str]], name: str, batch_size: int = 32, device: str = "cuda"
) -> torch.Tensor:
    """Embed the captions of every image and average them.

    Args:
        captions (list[list[str]]): One or more captions for every image.
        name (str): One of `TEXT_ENCODERS`.
        batch_size (int, optional): Defaults to 32.
        device (str, optional): Defaults to "cuda".

    Returns:
        torch.Tensor: The embeddings (N, D).
    """
    texts = [caption for group in captions for caption in group]
    if name == "platonic_jepa":
        z = _encode_cls(texts, TEXT_ENCODERS[name], batch_size, device)
    else:
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(
            TEXT_ENCODERS[name],
            device=device,
            model_kwargs={"dtype": torch.half if device == "cuda" else torch.float},
        )
        encoder.max_seq_length = min(encoder.max_seq_length, 256)
        z = encoder.encode(
            texts, batch_size=batch_size, convert_to_tensor=True, show_progress_bar=True
        )
        z = z.float().cpu()
    image = torch.repeat_interleave(torch.tensor([len(group) for group in captions]))
    total = torch.zeros(len(captions), z.shape[-1])
    return F.normalize(total.index_add_(0, image, F.normalize(z, dim=-1)), dim=-1)


def _encode_cls(texts: list[str], model: str, batch_size: int, device: str) -> torch.Tensor:
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model)
    encoder = AutoModel.from_pretrained(model, add_pooling_layer=False).to(device).eval()
    out = []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer(
            texts[i : i + batch_size],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        out.append(encoder(**batch.to(device)).last_hidden_state[:, 0].float().cpu())
    return torch.cat(out)
