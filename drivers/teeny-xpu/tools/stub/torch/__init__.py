"""Stands in for torch: Intel's Triton imports it only to ask whether a GPU is present."""


class _Xpu:
    @staticmethod
    def is_available():
        return False


xpu = _Xpu()
