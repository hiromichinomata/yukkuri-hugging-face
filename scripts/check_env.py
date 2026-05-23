import sys


def main() -> None:
    print("Python:", sys.version.replace("\n", " "))

    import torch

    print("torch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("CUDA device:", torch.cuda.get_device_name(0))

    import transformers
    import datasets
    import huggingface_hub

    print("transformers:", transformers.__version__)
    print("datasets:", datasets.__version__)
    print("huggingface_hub:", huggingface_hub.__version__)

    print("\nOK: 第0章の環境チェック完了")


if __name__ == "__main__":
    main()
