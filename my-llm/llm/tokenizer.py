
class Tokenizer:
    def __init__(self, num_merges=100):
        self.num_merges = num_merges
        self.vocab = {"<unk>": 0, "<space>": 1}
        self.inverse_vocab = {}
        self.merges = []

    def split_into_characters(self, word):
        return list(word)

    def get_pairs(self, tokens):
        return [
            (tokens[i], tokens[i + 1])
            for i in range(len(tokens) - 1)
        ]

    def count_pair_frequencies(self, words):
        frequencies = {}

        for word in words:
            for pair in self.get_pairs(word):
                frequencies[pair] = frequencies.get(pair, 0) + 1

        return frequencies

    def merge_pair(self, tokens, pair):
        merged = []
        i = 0

        while i < len(tokens):
            if (
                i + 1 < len(tokens)
                and tokens[i] == pair[0]
                and tokens[i + 1] == pair[1]
            ):
                merged.append(pair[0] + pair[1])
                i += 2
            else:
                merged.append(tokens[i])
                i += 1

        return merged

    def fit(self, text):
        words = text.lower().split()
        character_words = [
            self.split_into_characters(word)
            for word in words
        ]

        # Keep the original characters for vocabulary construction
        alphabet = set()
        for word in character_words:
            alphabet.update(word)

        self.merges = []

        for _ in range(self.num_merges):
            frequencies = self.count_pair_frequencies(character_words)

            if not frequencies:
                break

            most_frequent = max(frequencies, key=frequencies.get)

            character_words = [
                self.merge_pair(word, most_frequent)
                for word in character_words
            ]

            self.merges.append(most_frequent)

        # Build vocabulary from characters and merged tokens
        tokens = set(alphabet)

        for left, right in self.merges:
            tokens.add(left + right)

        self.vocab = {"<unk>": 0, "<space>": 1}

        for token in sorted(tokens):
            if token not in self.vocab:
                self.vocab[token] = len(self.vocab)

        self.inverse_vocab = {
            index: token
            for token, index in self.vocab.items()
        }

    def encode_word(self, word):
        tokens = self.split_into_characters(word)

        for merge in self.merges:
            tokens = self.merge_pair(tokens, merge)

        return tokens

    def encode(self, text):
        words = text.lower().split()
        token_ids = []

        for i, word in enumerate(words):
            if i > 0:
                token_ids.append(self.vocab["<space>"])

            for token in self.encode_word(word):
                token_ids.append(self.vocab.get(token, 0))

        return token_ids

    def decode(self, token_ids):
        decoded = []

        for token_id in token_ids:
            token = self.inverse_vocab.get(token_id, "<unk>")

            if token == "<space>":
                decoded.append(" ")
            else:
                decoded.append(token)

        return "".join(decoded)

    def vocab_size(self):
        return len(self.vocab)
