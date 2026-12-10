"""Load the public PCAWG mutation spectra and published signature assignments.

Source: the PCAWG7 R package (github.com/steverozen/PCAWG7), which repackages the
PCAWG Mutational Signatures Working Group files from Synapse (Alexandrov et al.,
Nature 2020). 2,780 whole cancer genomes, 37 cancer types.
"""

from __future__ import annotations

import hashlib
import urllib.request
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from mutsig_env.processes import NAMES, PROCESSES, THRESHOLD

PCAWG7_URL = "https://raw.githubusercontent.com/steverozen/PCAWG7/master/data/{name}.rda"
COSMIC_URL = (
    "https://raw.githubusercontent.com/AlexandrovLab/SigProfilerAssignment/main/"
    "SigProfilerAssignment/data/Reference_Signatures/GRCh37/COSMIC_v3.1_SBS_GRCh37.txt"
)
RAW_FILES = {
    "exposure.rda": PCAWG7_URL.format(name="exposure"),
    "spectra.rda": PCAWG7_URL.format(name="spectra"),
    "COSMIC_v3.1_SBS_GRCh37.txt": COSMIC_URL,
}
DEFAULT_RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# The 96 channels in COSMIC order: class blocks C>A, C>G, C>T, T>A, T>C, T>G,
# each with 16 contexts (5' base x 3' base).
_BASES = "ACGT"
SUBSTITUTIONS = ["C>A", "C>G", "C>T", "T>A", "T>C", "T>G"]
CHANNELS = [f"{a}[{s}]{b}" for s in SUBSTITUTIONS for a in _BASES for b in _BASES]


def icams_to_cosmic(channel: str) -> str:
    """PCAWG7 names a channel by context + alt base, e.g. 'ACAG' = A[C>G]A."""
    if len(channel) != 4:
        raise ValueError(f"not an ICAMS SBS96 channel: {channel!r}")
    five, ref, three, alt = channel
    return f"{five}[{ref}>{alt}]{three}"


def fetch(raw_dir: Path = DEFAULT_RAW_DIR) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, url in RAW_FILES.items():
        path = raw_dir / name
        if not path.exists():
            urllib.request.urlretrieve(url, path)
    return raw_dir


def _read_rda_matrix(path: Path, key: str) -> pd.DataFrame:
    import rdata

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        obj = rdata.conversion.convert(rdata.parser.parse_file(path), default_encoding="utf8")
    arr = obj[key]["PCAWG"]["SBS96"]
    rows = [str(x) for x in arr.coords[arr.dims[0]].values]
    cols = [str(x) for x in arr.coords[arr.dims[1]].values]
    return pd.DataFrame(np.asarray(arr.values, dtype=float), index=rows, columns=cols).T


@dataclass
class Dataset:
    spectra: pd.DataFrame  # tumors x 96 channels (COSMIC order), mutation counts
    exposures: pd.DataFrame  # tumors x 65 signatures, published mutation counts
    cancer_type: pd.Series  # tumor -> PCAWG histology, e.g. "Breast-AdenoCA"
    signatures: pd.DataFrame  # 96 channels x 65 COSMIC v3.1 signatures (same 65)

    @property
    def shares(self) -> pd.DataFrame:
        return process_shares(self.exposures)

    @property
    def labels(self) -> pd.DataFrame:
        return self.shares >= THRESHOLD

    def split(self) -> pd.Series:
        return pd.Series([split_of(t) for t in self.spectra.index], index=self.spectra.index)

    def subset(self, which: str) -> "Dataset":
        keep = self.split() == which
        return Dataset(
            self.spectra[keep], self.exposures[keep], self.cancer_type[keep], self.signatures
        )


def process_shares(exposures: pd.DataFrame) -> pd.DataFrame:
    total = exposures.sum(axis=1).replace(0, np.nan)
    out = {}
    for name in NAMES:
        sigs = [s for s in PROCESSES[name][0] if s in exposures.columns]
        out[name] = exposures[sigs].sum(axis=1) / total
    return pd.DataFrame(out).fillna(0.0)


def split_of(tumor_id: str, test_fraction: float = 0.3) -> str:
    """Stable train/test assignment from a hash of the tumor id."""
    h = int(hashlib.sha256(tumor_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test_fraction else "train"


def load(raw_dir: Path = DEFAULT_RAW_DIR, download: bool = True) -> Dataset:
    if download:
        fetch(raw_dir)
    spectra = _read_rda_matrix(raw_dir / "spectra.rda", "spectra")
    spectra.columns = [icams_to_cosmic(c) for c in spectra.columns]
    spectra = spectra[CHANNELS]
    exposures = _read_rda_matrix(raw_dir / "exposure.rda", "exposure")
    exposures = exposures.loc[spectra.index]
    keep = spectra.sum(axis=1) > 0
    spectra, exposures = spectra[keep], exposures[keep]
    cosmic = pd.read_csv(raw_dir / "COSMIC_v3.1_SBS_GRCh37.txt", sep="\t", index_col=0)
    signatures = cosmic.loc[CHANNELS, list(exposures.columns)]
    cancer_type = pd.Series([t.split("::")[0] for t in spectra.index], index=spectra.index)
    return Dataset(spectra, exposures, cancer_type, signatures)
