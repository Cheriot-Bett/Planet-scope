"""Parse the Illinta field water-level record (Dimensions/Wado & illinta Water levels.xlsx, sheet 'Illinta').

Each reading is a pair of columns: 'Measurements' (top length, top width, depth, bottom L, bottom W,
A' top area, A'' bottom area, ...) and the next column (row 4 = volume, m3). Row 2 holds the date label.
Date labels were entered by hand and partly mis-parsed by Excel:
  - 'Jan.30' ... 'May.31'            text, no year
  - readings 92-189 (1 Jun - 5 Sep 2023): day stored in the year (2001 -> 1, 2023 -> 23, 1930 -> 30)
  - 2024-10-01 .. 2024-10-05 etc.    first days of a month with the wrong year
  - 2023-01-06 .. 2023-02-26         should be 2024
Readings are in chronological order, so: take month and day from each label (decoding the cases above),
start in 2023 (the baseline is 1 Aug 2022), and increase the year whenever the month goes backwards.
The baseline column (1 Aug 2022, design full-dam dimensions) is kept as date 2022-08-01.
Output: data/illinta_field.csv (published in the repository)
"""
import datetime as dt, re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MON = {m: i + 1 for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
d = pd.read_excel(ROOT / "Dimensions/Wado & illinta Water levels.xlsx", sheet_name="Illinta", header=None)
cols = [c for c in d.columns if str(d.iat[3, c]).strip() == "Measurements"]

rows, year, last_m = [], 2023, 0
for i, c in enumerate(cols):
    lab = d.iat[2, c]
    if i == 0:
        date = dt.date(2022, 8, 1)
    else:
        if isinstance(lab, str):
            m = re.match(r"\s*([A-Za-z]+)\.?\s*(\d+)", lab); mo, day = MON[m.group(1)[:3].lower()], int(m.group(2))
        else:
            mo = lab.month
            if 92 <= i <= 189:                        # 1 Jun - 5 Sep 2023: day stored in the year
                day = lab.year - 2000 if lab.year >= 2001 else lab.year - 1900
            else:
                day = lab.day
        if mo < last_m:
            year += 1
        last_m = mo
        date = dt.date(year, mo, day)
    g = lambda r: pd.to_numeric(d.iat[r, c], errors="coerce")
    rows.append(dict(date=date, label=str(lab), top_len_m=g(4), top_wid_m=g(5), depth_m=g(6), bot_len_m=g(7), bot_wid_m=g(8),
                     area_top_m2=g(9), area_bot_m2=g(10), volume_m3=pd.to_numeric(d.iat[4, c + 1], errors="coerce")))
df = pd.DataFrame(rows)
dd = pd.to_datetime(df.date); bad = dd.diff().dt.days
assert (bad.dropna() >= 0).all(), df[bad < 0]   # one duplicate label (8 Jun 2023 twice) is allowed
print("gaps (days) > 3:", bad[bad > 3].to_dict())
out = ROOT / "outputs/field"; out.mkdir(parents=True, exist_ok=True)
df.to_csv(ROOT / "data/illinta_field.csv", index=False)
print(df.iloc[[0, 1, 2, 91, 92, 120, 190, 215, 312, 364, 395, 396]].to_string())
print(len(df), "readings", df.date.min(), "->", df.date.max())
