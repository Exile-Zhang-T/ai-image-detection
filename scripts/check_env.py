"""Report the runtime that experiments will use."""

import platform

import numpy as np
import sklearn
import torch
import transformers


def main() -> None:
    print("python     :", platform.python_version())
    print("platform   :", platform.platform())
    print("torch      :", torch.__version__)
    print("mps        :", torch.backends.mps.is_available())
    print("cuda       :", torch.cuda.is_available())
    print("numpy      :", np.__version__)
    print("sklearn    :", sklearn.__version__)
    print("transformers:", transformers.__version__)


if __name__ == "__main__":
    main()
