"""Download the open EEG datasets behind Ready's analysis. No accounts or data-use agreements needed.

- MPI-LEMON (Leipzig): preprocessed eyes-closed resting EEG (EEGLAB .set/.fdt, about 28 MB a person),
  the participant table and the cognitive test battery CSVs.
- SRM (OpenNeuro ds003775, Oslo, CC0): eyes-closed resting EEG (EDF), both sessions where recorded,
  and participants.tsv with the neuropsychological scores.

Usage: python download_data.py DATA_DIR [lemon] [srm]
Re-running skips files already downloaded at full size.
"""
import sys, re, os, urllib.request, urllib.parse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

DATA = Path(sys.argv[1]); which = set(sys.argv[2:]) or {"lemon", "srm"}
LEMON = "https://ftp.gwdg.de/pub/misc/MPI-Leipzig_Mind-Brain-Body-LEMON"
S3 = "https://s3.amazonaws.com/openneuro.org"


def get(url, dest, size=None):
    dest = Path(dest)
    if dest.exists() and (size is None or dest.stat().st_size == size):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for _ in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.rename(dest)
            return
        except Exception as e:
            err = e
    print("FAILED", url, err)


def listing(url):
    html = urllib.request.urlopen(url, timeout=60).read().decode()
    return [urllib.parse.unquote(h) for h in re.findall(r'href="([^"?/][^"]*)"', html)]


def s3_keys(prefix):
    keys, token = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix}
        if token:
            q["continuation-token"] = token
        x = urllib.request.urlopen(f"{S3}?{urllib.parse.urlencode(q)}", timeout=60).read().decode()
        keys += list(zip(re.findall(r"<Key>([^<]+)</Key>", x), map(int, re.findall(r"<Size>(\d+)</Size>", x))))
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", x)
        if not m:
            return keys
        token = m.group(1)


jobs = []
if "lemon" in which:
    beh = f"{LEMON}/Behavioural_Data_MPILMBB_LEMON"
    jobs.append((f"{beh}/META_File_IDs_Age_Gender_Education_Drug_Smoke_SKID_LEMON.csv", DATA / "lemon/META.csv", None))
    # LEMON's files use the original IDs (sub-010002); its INDI mirror and this repo use the BIDS IDs (sub-032301)
    jobs.append(("https://fcp-indi.s3.amazonaws.com/data/Projects/INDI/MPI-LEMON/name_match.csv", DATA / "lemon/name_match.csv", None))
    for test in ["TMT", "TAP_Alertness", "TAP_Working_Memory", "TAP_Incompatibility", "LPS", "WST", "RWT", "CVLT "]:
        for f in listing(f"{beh}/Cognitive_Test_Battery_LEMON/{urllib.parse.quote(test)}/"):
            jobs.append((f"{beh}/Cognitive_Test_Battery_LEMON/{urllib.parse.quote(test)}/{urllib.parse.quote(f)}",
                         DATA / "lemon/cognitive" / test.strip() / f, None))
    eeg = f"{LEMON}/EEG_MPILMBB_LEMON/EEG_Preprocessed_BIDS_ID/EEG_Preprocessed"
    for f in listing(eeg + "/"):
        if f.endswith(("_EC.set", "_EC.fdt")):
            jobs.append((f"{eeg}/{f}", DATA / "lemon/eeg" / f, None))
if "srm" in which:
    for key, size in s3_keys("ds003775/"):
        if key.count("/") == 1 and key.endswith((".tsv", ".json", "README")) or "task-resteyesc" in key:
            jobs.append((f"{S3}/{key}", DATA / "srm" / key.split("/", 1)[1], size))

print(len(jobs), "files")
with ThreadPoolExecutor(8) as pool:
    list(pool.map(lambda j: get(*j), jobs))
print("done")
