"""人口から予測できない駅利用者数の分析(関東1都6県)
data/ に置くもの(zipは展開する):
  S12 : 駅別乗降客数2024の GeoJSON(UTF-8版) -> data/s12/
  N03 : 行政区域の GeoJSON(1都6県)          -> data/n03/
  人口: e-Stat 2020年国勢調査 500mメッシュ(人口及び世帯)のtxt -> data/mesh/
"""
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib_fontja  # noqa: F401 (日本語表示)
from scipy import stats
from scipy.spatial import cKDTree

RADIUS_M = 800
CRS_M = "EPSG:6677"            # 距離をmで測る座標系
POP_COL = "T001101001"         # 人口総数の列(txtの2行目の見出しで確認する)
KANTO = ["茨城県", "栃木県", "群馬県", "埼玉県", "千葉県", "東京都", "神奈川県"]
OUT = Path("output"); OUT.mkdir(exist_ok=True)

def read_geo(folder):
    files = sorted(Path(folder).rglob("*.geojson"))
    assert files, f"{folder} に GeoJSON がありません"
    return pd.concat([gpd.read_file(f) for f in files], ignore_index=True)

# ---- 1. 駅データ(同じグループの駅を合算) ----
s = read_geo("data/s12").to_crs(CRS_M)
pref = read_geo("data/n03").to_crs(CRS_M)
pref = pref[pref["N03_001"].isin(KANTO)]
s["geometry"] = s.geometry.centroid
s = s[s.index.isin(gpd.sjoin(s, pref[["geometry"]], predicate="within").index)].copy()

dup = pd.to_numeric(s["S12_058"], errors="coerce")    # 重複コード2024
flag = pd.to_numeric(s["S12_059"], errors="coerce")   # データ有無コード2024
s["riders"] = pd.to_numeric(s["S12_061"], errors="coerce").where((dup == 1) & (flag == 1), 0)
s["hidden"] = flag.isin([2, 3])
s["line"] = s["S12_002"] + " " + s["S12_003"]
s["x"], s["y"] = s.geometry.x, s.geometry.y
st = s.groupby("S12_001g").agg(name=("S12_001", "first"), riders=("riders", "sum"),
                               hidden=("hidden", "any"), lines=("line", "nunique"),
                               x=("x", "mean"), y=("y", "mean")).reset_index()

# ---- 2. 駅周辺800mの人口 ----
files = sorted(Path("data/mesh").rglob("*.txt"))
assert files, "data/mesh に人口データがありません"
m = pd.concat([pd.read_csv(f, encoding="cp932", skiprows=[1], dtype=str) for f in files])
m["pop"] = pd.to_numeric(m[POP_COL], errors="coerce").fillna(0)
# 県境のメッシュは県ごとに分かれて収録されているので足し合わせる
m = m.groupby("KEY_CODE", as_index=False)["pop"].sum()

def center(code):
    """9桁の500mメッシュコード -> 中心の緯度・経度"""
    p, u, q, v, r, w, h = (int(code[a:b]) for a, b in
                           [(0, 2), (2, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9)])
    lat = p / 1.5 + q / 12 + r / 120 + ((h - 1) // 2) / 240 + 1 / 480
    lon = 100 + u + v / 8 + w / 80 + ((h - 1) % 2) / 160 + 1 / 320
    return lat, lon

lat, lon = zip(*m["KEY_CODE"].map(center))
pts = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs="EPSG:6668").to_crs(CRS_M)
# 各駅から半径800m内にメッシュ中心がある人口を合計(駅どうしの重複は許す)
tree = cKDTree(np.c_[pts.x, pts.y])
people = m["pop"].to_numpy()
st["pop"] = [people[i].sum() for i in tree.query_ball_point(st[["x", "y"]].to_numpy(), RADIUS_M)]
print("関東の人口合計", int(people.sum()))

# ---- 3. 対数の単回帰 ----
ok = (st["riders"] > 0) & (st["pop"] > 0) & ~st["hidden"]
print(f"全{len(st)}駅 / 分析対象{ok.sum()}駅 (非公開など・人口0を除外)")
d = st[ok].copy()
d["log_pop"], d["log_riders"] = np.log10(d["pop"]), np.log10(d["riders"])
reg = stats.linregress(d["log_pop"], d["log_riders"])
d["pred"] = 10 ** (reg.intercept + reg.slope * d["log_pop"])
d["resid"] = d["log_riders"] - np.log10(d["pred"])
d["ratio"] = d["riders"] / d["pred"]                  # 実測は予測の何倍か
print(f"log10(利用者) = {reg.intercept:.3f} + {reg.slope:.3f} log10(人口)")
print(f"R^2 = {reg.rvalue**2:.3f}, p = {reg.pvalue:.3g}")
print(d[["pop", "riders"]].describe())

# ---- 4. 残差が μ±2σ の外の駅 ----
mu, sd = d["resid"].mean(), d["resid"].std()
d["group"] = np.select([d["resid"] > mu + 2 * sd, d["resid"] < mu - 2 * sd],
                       ["予測より多い", "予測より少ない"], "範囲内")
cols = ["name", "lines", "pop", "riders", "pred", "ratio", "group"]
d.sort_values("resid", ascending=False)[cols].to_csv(OUT / "stations.csv", index=False, encoding="utf-8-sig")
print(d["group"].value_counts())
print(d.nlargest(10, "resid")[cols], d.nsmallest(10, "resid")[cols], sep="\n")

# ---- 5. 乗換駅かどうかのオッズ比と、比率の差のz検定 ----
t, up = d["lines"] >= 2, d["resid"] > 0
a, b = (t & up).sum(), (t & ~up).sum()
c, e = (~t & up).sum(), (~t & ~up).sum()
assert min(a, b, c, e) > 0, "0の欄があるためオッズ比を計算できません"
OR = (a * e) / (b * c)
se = np.sqrt(1/a + 1/b + 1/c + 1/e)
p1, p2, p = a / (a + b), c / (c + e), (a + c) / len(d)
z = (p1 - p2) / np.sqrt(p * (1 - p) * (1/(a + b) + 1/(c + e)))
print(f"2x2表: 乗換 多{a} 少{b} / その他 多{c} 少{e}")
print(f"オッズ比 {OR:.2f} (95%CI {OR*np.exp(-1.96*se):.2f}-{OR*np.exp(1.96*se):.2f})")
print(f"割合 {p1:.3f} vs {p2:.3f}, z = {z:.2f}, p = {2*stats.norm.sf(abs(z)):.3g}")

# ---- 6. 図 ----
fig, ax = plt.subplots(1, 2, figsize=(8, 3))
ax[0].hist(d["riders"], bins=40); ax[0].set_xlabel("乗降客数(人/日)")
ax[1].hist(d["log_riders"], bins=40); ax[1].set_xlabel("log10(乗降客数)")
ax[0].set_ylabel("駅数"); fig.tight_layout(); fig.savefig(OUT / "hist.png", dpi=200)

fig, ax = plt.subplots(figsize=(6, 4.5))
for g, color in [("範囲内", "gray"), ("予測より多い", "tab:red"), ("予測より少ない", "tab:blue")]:
    k = d[d["group"] == g]
    ax.scatter(k["log_pop"], k["log_riders"], s=8, c=color, label=g)
x = np.linspace(d["log_pop"].min(), d["log_pop"].max(), 100)
ax.plot(x, reg.intercept + reg.slope * x, "k")
ax.set_xlabel("log10(駅周辺人口)"); ax.set_ylabel("log10(乗降客数)"); ax.legend()
fig.tight_layout(); fig.savefig(OUT / "scatter.png", dpi=200)
