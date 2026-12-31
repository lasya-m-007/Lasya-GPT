
from tokenizers import Tokenizer as HFTokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder


class Tokenizer:

    def __init__(self, num_merges=100):
        self.num_merges = num_merges
        self.tokenizer = None
        self.unk_token = "<unk>"
        self.eos_token = "<|endoftext|>"

    def _create_tokenizer(self):
        tokenizer = HFTokenizer(
            BPE(unk_token=self.unk_token)
        )

        tokenizer.pre_tokenizer = ByteLevel(
            add_prefix_space=False
        )

        tokenizer.decoder = ByteLevelDecoder()

        return tokenizer

    def fit(self, text):
        """Train on a small in-memory text sample."""

        self.tokenizer = self._create_tokenizer()

        trainer = BpeTrainer(
            vocab_size=max(300, self.num_merges + 256),
            min_frequency=2,
            special_tokens=[
                self.unk_token,
                self.eos_token
            ],
            initial_alphabet=ByteLevel.alphabet()
        )

        self.tokenizer.train_from_iterator(
            [text],
            trainer=trainer
        )

    def train(self, files, vocab_size=8000):
        """Train directly from text files."""

        self.tokenizer = self._create_tokenizer()

        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=[
                self.unk_token,
                self.eos_token
            ],
            initial_alphabet=ByteLevel.alphabet()
        )

        self.tokenizer.train(
            files=files,
            trainer=trainer
        )

    def encode(self, text):
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer has not been trained or loaded.")

        return self.tokenizer.encode(text).ids

    def decode(self, token_ids):
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer has not been trained or loaded.")

        return self.tokenizer.decode(token_ids)

    def vocab_size(self):
        if self.tokenizer is None:
            return 0

        return self.tokenizer.get_vocab_size()

    def save(self, path):
        if self.tokenizer is None:
            raise RuntimeError("No tokenizer to save.")

        self.tokenizer.save(path)

    def load(self, path):
        self.tokenizer = HFTokenizer.from_file(path)
        return self
