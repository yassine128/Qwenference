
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
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.weights = {
            name: tensor.to(
                device=self.device,
                dtype=torch.float16
            )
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


    @torch.inference_mode()
    def forward_ids(self, input_ids, past_key_values=None):
        x = self.model["embedding"].forward(input_ids)

        new_caches = []

        for layer_id in range(self.num_layers):

            past = (
                None
                if past_key_values is None
                else past_key_values[layer_id]
            )

            x, present = self.model[str(layer_id)].forward(x, past)

            new_caches.append(present)

        x = self.model["final_norm"].forward(x)
        logits = self.model["lm_head"].forward(x)

        return logits, new_caches


    @torch.inference_mode()
    def generate(self, prompt, max_new_tokens=100):
        input_ids = torch.tensor(
            [self.tokenizer.tokenize(prompt)],
            dtype=torch.long,
            device=self.device
        )

        logits, past_key_values = self.forward_ids(input_ids)

        generated_ids = []

        for _ in range(max_new_tokens):
            next_token = torch.argmax(
                logits[:, -1, :],
                dim=-1,
                keepdim=True
            )

            if next_token.item() == self.tokenizer.eos_token_id:
                break

            generated_ids.append(next_token.item())

            logits, past_key_values = self.forward_ids(
                next_token,
                past_key_values
            )

        return self.tokenizer.decode(generated_ids)




e = engine()
print("Running on:", e.device)
prompt = (
    "<|im_start|>user\n"
    "Is mars colder or hoter than earth?\n"
    "<|im_end|>\n"
    "<|im_start|>assistant\n"
)

print(e.generate(prompt))