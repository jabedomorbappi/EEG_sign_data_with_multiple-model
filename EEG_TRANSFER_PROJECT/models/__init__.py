# models/__init__.py
from .transformer_eeg import EEGTransformerClassifier
from .neurollm import NeuroLLMClassifier  # ← just add when ready

# Easy selection
AVAILABLE_MODELS = {
    "transformer_eeg": EEGTransformerClassifier,
    "neurollm": NeuroLLMClassifier,
    # add more here: "cnn", "mamba", "rnn", ...
}

def get_model(name: str, pretrained: str = None):
    model_class = AVAILABLE_MODELS[name]
    model = model_class()
    if pretrained and Path(pretrained).exists():
        model.load_encoder(pretrained)
        print(f"Loaded pretrained weights for {name}")
    return model