"""Kept for existing code: use SCP_OF_SLS(..., tube=MosekTube())."""

from vision_sls.solver.SCP_OF_SLS import SCP_OF_SLS as _SCP_OF_SLS
from vision_sls.solver.tube import MosekTube


class SCP_OF_SLS(_SCP_OF_SLS):
    def __init__(self, *args, state_dependent=True, **options):
        super().__init__(*args, tube=MosekTube(), certainty_equivalent=not state_dependent, **options)
