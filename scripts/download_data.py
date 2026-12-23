"""Fetch the source files (about 120 MB) and check them against recorded digests."""
import hashlib
import sys
import urllib.request

from synthpriv.paths import RAW

ACS = "https://www2.census.gov/programs-surveys/acs"
FILES = {
    "csv_pca.zip": (f"{ACS}/data/pums/2018/1-Year/csv_pca.zip",
                    "6194ade52892ddb0e41903f7d3b49399842f08eeebd42e6b19ee8e417affbf79"),
    "csv_ptx.zip": (f"{ACS}/data/pums/2018/1-Year/csv_ptx.zip",
                    "4a337dd96f2b54ece03934a0125c493627abe3b6e6a4de766f96ccc802e8dfa9"),
    "PUMS_Data_Dictionary_2018.csv": (f"{ACS}/tech_docs/pums/data_dict/PUMS_Data_Dictionary_2018.csv",
                                      "81186ab76bd469568549590d4da121bcf50c778a9c1b82f6d00d37b23142fec3"),
    "uci_credit_default.zip": (
        "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip",
        "56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602"),
}


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in FILES.items():
        path = RAW / name
        if not path.exists():
            part = path.with_suffix(".part")
            urllib.request.urlretrieve(url, part)
            part.rename(path)
        found = hashlib.sha256(path.read_bytes()).hexdigest()
        if found != digest:
            sys.exit(f"{name}: digest {found} does not match the recorded one")
        print(f"{name}: ok, {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
