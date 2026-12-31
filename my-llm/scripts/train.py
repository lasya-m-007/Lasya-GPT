
import os
import sys
import csv
import argparse

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

from llm.model import GPT
from llm.config import GPTConfig
from llm.tokenizer import Tokenizer


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def get_batch(data, batch_size, block_size, device):
    if len(data) <= block_size + 1:
        raise ValueError("Dataset is too small for the context length.")

    indices = np.random.randint(
        0, len(data) - block_size - 1, size=batch_size
    )

    sequences = np.stack([
        data[i:i + block_size + 1]
        for i in indices
    ]).astype(np.int64)

    sequences = torch.from_numpy(sequences).to(device)

    x = sequences[:, :-1]
    y = sequences[:, 1:]

    return x, y


@torch.no_grad()
def estimate_loss(model, train_data, val_data, config, device):
    model.eval()

    results = {}

    for name, data in [
        ("train", train_data),
        ("validation", val_data)
    ]:
        losses = []

        for _ in range(config.eval_batches):
            x, y = get_batch(
                data,
                config.batch_size,
                config.max_sequence_length,
                device
            )

            logits = model(x)

            loss = F.cross_entropy(
                logits.reshape(-1, config.vocab_size),
                y.reshape(-1)
            )

            losses.append(loss.item())

        results[name] = float(np.mean(losses))

    model.train()

    return results


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train-bin", required=True)
    parser.add_argument("--val-bin", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out-dir", default="checkpoints")
    parser.add_argument("--max-steps", type=int, default=None)

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    torch.manual_seed(42)
    np.random.seed(42)

    device = get_device()

    print("Training device:", device)

    tokenizer = Tokenizer()
    tokenizer.load(args.tokenizer)

    config = GPTConfig(
        vocab_size=tokenizer.vocab_size()
    )

    if args.max_steps is not None:
        config.max_steps = args.max_steps

    config.validate()

    train_data = np.memmap(
        args.train_bin,
        dtype=np.uint16,
        mode="r"
    )

    val_data = np.memmap(
        args.val_bin,
        dtype=np.uint16,
        mode="r"
    )

    print("Training tokens:", len(train_data))
    print("Validation tokens:", len(val_data))
    print("Vocabulary:", config.vocab_size)

    model = GPT(
        vocab_size=config.vocab_size,
        embedding_dim=config.embedding_dim,
        num_heads=config.num_heads,
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        max_sequence_length=config.max_sequence_length
    ).to(device)

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters())
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    history_path = os.path.join(
        args.out_dir, "loss_history.csv"
    )

    best_val_loss = float("inf")

    with open(history_path, "w", newline="") as history_file:
        writer = csv.writer(history_file)
        writer.writerow(["step", "train_loss", "validation_loss"])

        model.train()

        for step in range(1, config.max_steps + 1):

            x, y = get_batch(
                train_data,
                config.batch_size,
                config.max_sequence_length,
                device
            )

            logits = model(x)

            loss = F.cross_entropy(
                logits.reshape(-1, config.vocab_size),
                y.reshape(-1)
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()

            if step % config.eval_interval == 0 or step == config.max_steps:

                losses = estimate_loss(
                    model,
                    train_data,
                    val_data,
                    config,
                    device
                )

                train_loss = losses["train"]
                val_loss = losses["validation"]

                print(
                    f"Step {step}/{config.max_steps} | "
                    f"Train: {train_loss:.4f} | "
                    f"Validation: {val_loss:.4f}"
                )

                writer.writerow([
                    step, train_loss, val_loss
                ])

                history_file.flush()

                checkpoint = {
                    "step": step,
                    "model_state": model.state_dict(),
                    "config": config.to_dict(),
                    "val_loss": val_loss
                }

                torch.save(
                    checkpoint,
                    os.path.join(args.out_dir, "last.pt")
                )

                if val_loss < best_val_loss:
                    best_val_loss = val_loss

                    torch.save(
                        checkpoint,
                        os.path.join(args.out_dir, "best.pt")
                    )

    print("Training completed.")
    print("Best validation loss:", best_val_loss)


if __name__ == "__main__":
    main()
