"""
pull_nfl_data.py
================
Fetches the full nflverse contract table (all columns, including apy, guaranteed,
value, years, year_signed, and the per-year `cols` breakdown), refreshes your
contracts file with it, and computes a spending-based positional value index.

It prefers nfl_data_py (pandas, integrates with the rest of your pipeline) and
falls back to nflreadpy (Polars) if that is what you have installed.

    pip install nfl_data_py            # or: pip install nflreadpy

USAGE:
  python3 pull_nfl_data.py                 # contracts + positional index
  python3 pull_nfl_data.py --extras        # also snap counts, NGS, PFR advanced

OUTPUTS:
  Data/Raw/contracts/nflverse_contracts.csv          (drop-in for build_value_data.py)
  Data/Processed/positional_value_index.csv          (league spending index by position)
  Data/Raw/performance/*.csv                          (only with --extras)

The contracts file is the same name build_value_data.py reads, so after running this
you just re-run build_value_data.py and the apy_share / gtd_share columns appear.
If a contracts file already exists it is copied to nflverse_contracts.bak.csv first.
"""

import argparse
import shutil
from pathlib import Path
import pandas as pd

RAW = Path("Data/Raw")
PROCESSED = Path("Data/Processed")

# OTC position code -> your pos_group buckets
POS_MAP = {
    "QB": "QB",
    "RB": "RB_FB", "FB": "RB_FB",
    "WR": "WR_TE", "TE": "WR_TE",
    "LT": "OL", "LG": "OL", "C": "OL", "RG": "OL", "RT": "OL", "G": "OL", "T": "OL", "OL": "OL",
    "ED": "DL", "EDGE": "DL", "IDL": "DL", "DT": "DL", "DE": "DL", "DL": "DL",
    "LB": "LB", "ILB": "LB", "OLB": "LB", "MLB": "LB",
    "CB": "DB", "S": "DB", "FS": "DB", "SS": "DB", "DB": "DB",
    "K": "ST", "P": "ST", "LS": "ST",
}


def fetch_contracts():
    """Return the full contracts table as a pandas DataFrame."""
    try:
        import nfl_data_py as nfl
        print("  using nfl_data_py")
        return nfl.import_contracts()
    except Exception as e1:
        print(f"  nfl_data_py unavailable ({type(e1).__name__}); trying nflreadpy")
        import nflreadpy as nfl
        df = nfl.load_contracts()
        return df.to_pandas() if hasattr(df, "to_pandas") else df


def positional_index(contracts):
    """League spending-based positional value index: mean APY by pos_group,
    indexed to the cross-position mean. Mirrors the OTC positional-value idea."""
    df = contracts.copy()
    if "apy" not in df.columns or "position" not in df.columns:
        print("  positional index skipped (need apy and position columns)")
        return None
    df = df[pd.to_numeric(df["apy"], errors="coerce").notna()].copy()
    df["apy"] = pd.to_numeric(df["apy"], errors="coerce")
    if "is_active" in df.columns:
        df = df[df["is_active"] == True]  # current market
    df["pos_group"] = df["position"].map(POS_MAP).fillna("OTHER")
    df = df[df["pos_group"] != "OTHER"]
    spend = df.groupby("pos_group")["apy"].mean()
    idx = (spend / spend.mean()).sort_values(ascending=False)
    out = pd.DataFrame({"pos_group": idx.index,
                        "mean_apy": spend.reindex(idx.index).values,
                        "value_index": idx.values})
    nonqb = spend.drop("QB").mean() if "QB" in spend.index else spend.mean()
    if "QB" in spend.index:
        print(f"  QB value index vs non-QB average: {spend['QB']/nonqb:.2f}x")
    return out


def fetch_extras():
    import nfl_data_py as nfl
    out = RAW / "performance"; out.mkdir(parents=True, exist_ok=True)
    years = list(range(2011, 2025))
    jobs = [
        ("snap_counts", lambda: nfl.import_snap_counts(years)),
        ("ngs_passing", lambda: nfl.import_ngs_data("passing", years)),
        ("ngs_rushing", lambda: nfl.import_ngs_data("rushing", years)),
        ("ngs_receiving", lambda: nfl.import_ngs_data("receiving", years)),
        ("pfr_pass", lambda: nfl.import_seasonal_pfr("pass", years)),
        ("pfr_rush", lambda: nfl.import_seasonal_pfr("rush", years)),
        ("pfr_rec", lambda: nfl.import_seasonal_pfr("rec", years)),
    ]
    for name, fn in jobs:
        try:
            d = fn()
            d.to_csv(out / f"{name}.csv", index=False)
            print(f"    {name}: {len(d)} rows -> {out / (name + '.csv')}")
        except Exception as e:
            print(f"    {name}: skipped ({type(e).__name__}: {str(e)[:80]})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extras", action="store_true",
                    help="also pull snap counts, Next Gen Stats, and PFR advanced stats")
    args = ap.parse_args()

    print("Fetching contracts ...")
    contracts = fetch_contracts()
    print(f"  contracts: {len(contracts)} rows, {len(contracts.columns)} columns")
    print(f"  columns: {list(contracts.columns)}")

    dest = RAW / "contracts" / "nflverse_contracts.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        shutil.copy(dest, dest.with_name("nflverse_contracts.bak.csv"))
        print(f"  backed up existing file -> {dest.with_name('nflverse_contracts.bak.csv')}")
    contracts.to_csv(dest, index=False)
    print(f"  Saved: {dest}")

    idx = positional_index(contracts)
    if idx is not None:
        PROCESSED.mkdir(parents=True, exist_ok=True)
        idx.to_csv(PROCESSED / "positional_value_index.csv", index=False)
        print(f"  Saved: {PROCESSED / 'positional_value_index.csv'}")

    if args.extras:
        print("Fetching performance extras ...")
        fetch_extras()

    print("\n  Next: python3 build_value_data.py")


if __name__ == "__main__":
    main()
