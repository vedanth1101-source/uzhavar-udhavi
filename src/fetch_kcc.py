"""Download the Hugging Face copy of the Kisan Call Centre (KCC) transcripts and
keep only Tamil Nadu rows.

Source dataset (original publisher): Ministry of Agriculture and Farmers Welfare,
Open Government Data Platform India,
https://www.data.gov.in/resource/kisan-call-centre-kcc-transcripts-farmers-queries-answers
Mirror used for bulk download:
https://huggingface.co/datasets/Omegaindebt/Kisan_Call_Centre_Transcripts

Output: data/raw/kcc_tamilnadu.parquet plus a printed profile of the rows.
"""
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds
from huggingface_hub import snapshot_download

REPO_ID = "Omegaindebt/Kisan_Call_Centre_Transcripts"
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUT_FILE = RAW_DIR / "kcc_tamilnadu.parquet"


def download() -> Path:
    local = snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        allow_patterns=["*.parquet"],
        local_dir=RAW_DIR / "hf_kcc",
    )
    return Path(local)


def load_tamilnadu(local_dir: Path) -> pd.DataFrame:
    files = sorted(local_dir.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files under {local_dir}")
    dataset = ds.dataset([str(f) for f in files], format="parquet")
    states = dataset.to_table(columns=["StateName"]).column("StateName").unique().to_pylist()
    tn_names = [s for s in states if s and "TAMIL" in s.upper()]
    if not tn_names:
        raise ValueError(f"No Tamil Nadu state name found among: {sorted(map(str, states))}")
    table = dataset.to_table(filter=ds.field("StateName").isin(tn_names))
    return table.to_pandas()


def profile(df: pd.DataFrame) -> None:
    print(f"Tamil Nadu rows: {len(df):,}")
    for col in ["QueryType", "Category", "Sector", "year"]:
        print(f"\nTop {col}:")
        print(df[col].value_counts().head(15).to_string())


def main() -> None:
    local_dir = download()
    df = load_tamilnadu(local_dir)
    df.to_parquet(OUT_FILE, index=False)
    print(f"Saved {OUT_FILE}")
    profile(df)


if __name__ == "__main__":
    main()
