from safetensors.torch import load_file
from tokenizer import * 

class engine:
    def __init__(self):
        self.path = "./model/Qwen2.5-0.5B-Instruct"
        self.weights = load_file(f"{self.path}/model.safetensors")
        self.tokenizer = tokenizer()

    def tokenize(self, sentence):
        return self.tokenizer.tokenize(sentence)

e = engine()
print(e.tokenize("Hello World."))