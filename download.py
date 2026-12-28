"""Download the two data files (38 MB) from Zenodo into the folder data."""
from pathlib import Path
from urllib.request import urlretrieve

URL = "https://zenodo.org/records/6807403/files/"

Path("data").mkdir(exist_ok=True)
for name in ["mimic_perform_af_data.mat", "mimic_perform_non_af_data.mat"]:
    file = Path("data") / name
    if not file.exists():
        print("downloading", name)
        unfinished = file.with_suffix(".part")  # a broken download must not look like a finished file
        urlretrieve(URL + name + "?download=1", unfinished)
        unfinished.rename(file)
print("done")
