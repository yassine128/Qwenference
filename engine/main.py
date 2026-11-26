
import os
import glob
import json
import torch

from safetensors.torch import load_file
from tokenizer import *
from modules import *


class engine:
    def __init__(self):
        self.path = "./model/Qwen2.5-0.5B-Instruct"
        self.weights = load_file(f"{self.path}/model.safetensors")
        self.config = json.loads(Path(f"{self.path}/config.json").read_text(encoding="utf-8"))
        self.tokenizer = tokenizer()
        self.path = "./model/Qwen2.5-0.5B-Instruct"

        self.weights = {
            name: tensor.to(torch.float16)
            for name, tensor in self.weights.items()
        }

        self.model = {}
        self.num_layers = self.config["num_hidden_layers"]
        self.build_model()

    def build_model(self):
        for weight_name, tensor in self.weights.items():

            match weight_name.split("."):

                case ["model", "embed_tokens", "weight"]:
                    self.model["embedding"] = Embedding(tensor)

                case ["model", "layers", layer_id, *components]:

                    layer = self.get_layer(layer_id)

                    match components:

                        case ["input_layernorm", "weight"]:
                            layer.input_norm = RMSNorm(tensor)

                        case ["post_attention_layernorm", "weight"]:
                            layer.post_attention_norm = RMSNorm(tensor)

                        case ["self_attn", projection, parameter]:
                            layer.attention.add_projection(
                                projection,
                                parameter,
                                tensor
                            )

                        case ["mlp", projection, "weight"]:
                            layer.mlp.add_projection(
                                projection,
                                tensor
                            )

                case ["model", "norm", "weight"]:
                    self.model["final_norm"] = RMSNorm(tensor)

                case ["lm_head", "weight"]:
                    self.model["lm_head"] = LMHead(tensor)

                case _:
                    print(f"Unknown weight: {weight_name}")

        if "embedding" not in self.model:
            raise RuntimeError("Missing embedding weights.")

        if "final_norm" not in self.model:
            raise RuntimeError(
                "Missing model.norm.weight. "
                "Your checkpoint is incomplete."
            )

        if "lm_head" not in self.model:

            if self.config.get("tie_word_embeddings", False):
                self.model["lm_head"] = LMHead(
                    self.model["embedding"].weight
                )
            else:
                raise RuntimeError(
                    "Missing lm_head.weight and embeddings are not tied."
                )
            
        for i in range(self.num_layers):
            layer_id = str(i)

            if layer_id not in self.model:
                raise RuntimeError(f"Missing transformer layer {i}.")

    def get_layer(self, layer_id):
        if layer_id not in self.model:
            self.model[layer_id] = TransformerBlock()

        return self.model[layer_id]

    def tokenize(self, sentence):
        return self.tokenizer.tokenize(sentence)

    def forward(self, input):
        input_ids = torch.tensor(
            [self.tokenizer.tokenize(input)],
            dtype=torch.long
        )
        x = self.model["embedding"].forward(input_ids)
        for layer_id in range(self.num_layers):
            x = self.model[str(layer_id)].forward(x)
        x = self.model["final_norm"].forward(x)
        logits = self.model["lm_head"].forward(x)
        return logits


e = engine()

logits = e.forward("Hello!")

print("Logits shape:", logits.shape)
