"""Kept for existing code: use fast_OF_SLS(..., tube=MosekTube())."""

from vision_sls.solver.fast_OF_SLS import fast_OF_SLS as _fast_OF_SLS
from vision_sls.solver.tube import MosekTube


class fast_OF_SLS(_fast_OF_SLS):
    def __init__(self, *args, **options):
        super().__init__(*args, tube=MosekTube(), **options)
