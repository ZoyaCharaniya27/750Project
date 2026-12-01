"""Dataset preparation: build a shared corpus (chunks) + gold questions per dataset."""

from hybridrag.datasets.loader import load_questions, prepare_dataset

__all__ = ["load_questions", "prepare_dataset"]
