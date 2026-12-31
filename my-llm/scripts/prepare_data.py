
import os
import sys
import argparse

import numpy as np

sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

from llm.tokenizer import Tokenizer


def encode_file(tokenizer, input_path, output_path, batch_size=512):
    eos_id = tokenizer.tokenizer.token_to_id("<|endoftext|>")

    if eos_id is None:
        raise ValueError("EOS token missing from tokenizer.")

    count = 0
    batch = []

    with open(input_path, "r", encoding="utf-8") as source:
        with open(output_path, "wb") as output:

            for line in source:
                if not line.strip():
                    continue

                batch.append(line)

                if len(batch) >= batch_size:
                    count += write_batch(
                        tokenizer, batch, output, eos_id
                    )
                    batch.clear()

            if batch:
                count += write_batch(
                    tokenizer, batch, output, eos_id
                )

    print(f"Saved {count:,} tokens to {output_path}")


def write_batch(tokenizer, batch, output, eos_id):
    encodings = tokenizer.tokenizer.encode_batch(batch)

    token_ids = []

    for encoding in encodings:
        token_ids.extend(encoding.ids)
        token_ids.append(eos_id)

    array = np.asarray(token_ids, dtype=np.uint16)
    array.tofile(output)

    return len(array)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--vocab-size", type=int, default=8000)

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = Tokenizer()

    print("Training BPE tokenizer...")

    tokenizer.train(
        files=[args.train],
        vocab_size=args.vocab_size
    )

    tokenizer_path = os.path.join(
        args.output_dir, "tokenizer.json"
    )

    tokenizer.save(tokenizer_path)

    print("Vocabulary size:", tokenizer.vocab_size())

    print("Encoding training data...")
    encode_file(
        tokenizer,
        args.train,
        os.path.join(args.output_dir, "train.bin")
    )

    print("Encoding validation data...")
    encode_file(
        tokenizer,
        args.validation,
        os.path.join(args.output_dir, "validation.bin")
    )

    print("Preprocessing complete!")


if __name__ == "__main__":
    main()
