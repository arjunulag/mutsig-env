"""Download the public PCAWG7 spectra/exposures and the COSMIC v3.1 SBS signatures."""

from mutsig_env.data import DEFAULT_RAW_DIR, RAW_FILES, fetch

if __name__ == "__main__":
    fetch()
    for name in RAW_FILES:
        path = DEFAULT_RAW_DIR / name
        print(f"{path.stat().st_size:>10,} bytes  {path.name}")
