
class Tokenizer:
    def __init__(self):
        # Word -> token ID
        self.vocab = {}

        # Token ID -> word
        self.inverse_vocab = {}

    def fit(self, text):
        # Convert text to lowercase and split into words
        tokens = text.lower().split()

        # Remove duplicates and sort alphabetically
        unique_tokens = sorted(set(tokens))

        # Reserve ID 0 for unknown words
        self.vocab = {
            "<unk>": 0
        }

        # Assign an ID to every unique word
        for token in unique_tokens:
            if token not in self.vocab:
                self.vocab[token] = len(self.vocab)

        # Create the reverse vocabulary
        self.inverse_vocab = {
            index: token
            for token, index in self.vocab.items()
        }

    def encode(self, text):
        tokens = text.lower().split()

        return [
            self.vocab.get(token, self.vocab["<unk>"])
            for token in tokens
        ]

    def decode(self, token_ids):
        return " ".join(
            self.inverse_vocab.get(token_id, "<unk>")
            for token_id in token_ids
        )

    def vocab_size(self):
        return len(self.vocab)
