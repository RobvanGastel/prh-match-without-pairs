import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPTokenizerFast


class ClearCLIP:
    def __init__(self, name: str = "openai/clip-vit-base-patch16", device: str = "cuda"):
        """ClearCLIP (Lan et al., 2024), CLIP with a last layer that keeps patches apart.

        The last layer attends from query to query, and drops the residual and the MLP.

        Args:
            name (str, optional): The CLIP model on Hugging Face, or a local folder.
            device (str, optional): Defaults to "cuda".
        """
        self.device = device
        self.model = CLIPModel.from_pretrained(name).to(device).eval()
        self.tokenizer = CLIPTokenizerFast.from_pretrained(name)

    @torch.inference_mode()
    def encode_patches(self, images: torch.Tensor) -> torch.Tensor:
        """Embed the patches (B, P, D) of normalised images (B, 3, H, W)."""
        vision = self.model.vision_model
        layer, attention = vision.encoder.layers[-1], vision.encoder.layers[-1].self_attn
        output = vision(images.to(self.device), output_hidden_states=True)
        x = layer.layer_norm1(output.hidden_states[-2])

        def heads(z):
            return z.unflatten(-1, (attention.num_heads, -1)).transpose(1, 2)

        query, value = heads(attention.q_proj(x)), heads(attention.v_proj(x))
        x = F.scaled_dot_product_attention(query, query, value).transpose(1, 2).flatten(2)
        x = vision.post_layernorm(attention.out_proj(x))[:, 1:]
        return self.model.visual_projection(x)

    @torch.inference_mode()
    def encode_texts(self, texts: list[str]) -> torch.Tensor:
        tokens = self.tokenizer(texts, padding=True, return_tensors="pt").to(self.device)
        return self.model.text_projection(self.model.text_model(**tokens).pooler_output)
