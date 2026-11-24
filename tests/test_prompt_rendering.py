from types import SimpleNamespace

from lorapatch.generation import frozen_generation_config, render_prompt
from lorapatch.model_loader import ensure_padding_token


class FakeTokenizer:
    chat_template = "available"
    eos_token = "<EOS>"
    eos_token_id = 2
    pad_token = None
    pad_token_id = None
    padding_side = "right"

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        self.calls.append((messages, tokenize, add_generation_prompt))
        return f"USER:{messages[0]['content']}\nASSISTANT:"

    def add_special_tokens(self, value):
        assert value == {"pad_token": "<PAD>"}
        self.pad_token = "<PAD>"
        self.pad_token_id = 128256

    def __len__(self):
        return 128257


class FakeModel:
    def __init__(self):
        self.config = SimpleNamespace(pad_token_id=None)
        self.resized_to = None

    def resize_token_embeddings(self, size):
        self.resized_to = size


def test_apply_chat_template_adds_generation_prompt():
    tokenizer = FakeTokenizer()
    rendered = render_prompt(tokenizer, "hello")
    assert rendered == "USER:hello\nASSISTANT:"
    assert tokenizer.calls == [([{"role": "user", "content": "hello"}], False, True)]


def test_distinct_pad_token_and_left_padding_contract():
    tokenizer = FakeTokenizer()
    model = FakeModel()
    resized = ensure_padding_token(model, tokenizer)
    assert resized is True
    assert tokenizer.pad_token == "<PAD>"
    assert model.config.pad_token_id == tokenizer.pad_token_id
    assert model.resized_to == len(tokenizer)


def test_frozen_generation_is_greedy():
    config = frozen_generation_config(512)
    assert config.do_sample is False
    assert config.num_beams == 1
    assert config.max_new_tokens == 512
    assert config.top_p == 0.75
    assert config.top_k == 50
