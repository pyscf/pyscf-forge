"""FFT-based interpolative separable density fitting for periodic systems.

If you use FFTISDF, please cite

    Junjie Yang, Ning Zhang, Shunyue Yuan, Jincheng Yu, Hong-Zhou Ye, and
    Garnet Chan, "Ab initio many-body quantum embedding and local correlation
    in crystalline materials using interpolative separable density fitting,"
    J. Chem. Phys. 164, 154104 (2026). https://doi.org/10.1063/5.0324215
"""

from .isdf import FFTISDF, ISDF
__all__ = ["FFTISDF", "ISDF"]
