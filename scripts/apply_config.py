"""
Splices a queue config snippet into train.py's hyperparameter block.
Usage: python3 scripts/apply_config.py <config_path> [train_py_path]
"""
import ast
import sys

START_ANCHOR = "# Hyperparameters (edit these directly, no CLI flags needed)"
END_ANCHOR = "# Setup: tokenizer, model, optimizer, dataloader"
BANNER = "# " + "-" * 77


def main():
    if len(sys.argv) < 2:
        print("Usage: apply_config.py <config_path> [train_py_path]", file=sys.stderr)
        sys.exit(2)

    config_path = sys.argv[1]
    train_path = sys.argv[2] if len(sys.argv) > 2 else "train.py"

    with open(config_path) as f:
        config_lines = f.readlines()
    if config_lines and config_lines[0].lstrip().startswith("# desc:"):
        config_lines = config_lines[1:]
    config_body = "".join(config_lines).rstrip("\n") + "\n"

    with open(train_path) as f:
        lines = f.readlines()

    start_idx = next(i for i, line in enumerate(lines) if START_ANCHOR in line)
    end_idx = next(i for i, line in enumerate(lines) if END_ANCHOR in line)

    # start_idx points at the comment line itself; the block to replace begins
    # after the closing banner line that follows it.
    block_start = start_idx + 2  # skip the comment line + its closing banner
    # end_idx points at the comment line; the opening banner precedes it.
    block_end = end_idx - 1  # stop before that banner line

    if block_start > block_end:
        print(f"Could not locate hyperparameter block in {train_path}", file=sys.stderr)
        sys.exit(1)

    new_lines = lines[:block_start] + ["\n", config_body, "\n"] + lines[block_end:]
    new_text = "".join(new_lines)

    try:
        ast.parse(new_text)
    except SyntaxError as e:
        print(f"Config {config_path} produces invalid Python in {train_path}: {e}", file=sys.stderr)
        sys.exit(1)

    with open(train_path, "w") as f:
        f.write(new_text)


if __name__ == "__main__":
    main()
