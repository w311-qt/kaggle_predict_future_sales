import argparse
import gc
import json
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from .data import TEST_MONTH, build_grid, item_month_price, load_sales
from .evaluate import SLICES, md_table, rmse
from .features import add_features, add_hw2_features, lookup
from .run_hw2 import log, run_features, save_fig
from .train import CATEGORICAL
from .utils import item_bootstrap_rmse, load_config, reports_path

matplotlib.use("Agg")
import matplotlib.pyplot as plt

KEYS = ["date_block_num", "shop_id", "item_id"]
EXTRA = ["item_age", "pair_age", "cnt_lag_1", "item_mean_lag_1", "item_mean_lag_2", "item_mean_lag_3", "n_siblings", "name_ru", "name_en", "name_digital",
         "name_special", "shop_cat_mean_lag_1", "pair_last_sale_ago", "price_ratio_lag_1", "y_raw"]
TYPES = {
    "T1": "новинка в релизный месяц, недопрогноз (e < 0)",
    "T2": "новинка или 1-й месяц после релиза, перепрогноз (e > 0)",
    "T3": "известный товар, недопрогноз при всплеске продаж товара (разбор задним числом)",
    "T4": "прочие недопрогнозы (e < 0)",
    "T5": "прочие перепрогнозы и точные прогнозы (e >= 0), в основном y = 0"}
SLICE_COLS = {"S0": "slice", "S1": "age_group", "S2": "cat_top", "S3": "shop_q", "S4": "month"}
Q_LABELS = ["Q1 small", "Q2", "Q3", "Q4 large"]
CAL_BINS = [0, 0.05, 0.2, 0.5, 1, 2, 5, 10, 20.0001]
Y_BINS = {"0": (0, 1), "1": (1, 2), "2-4": (2, 5), "5-9": (5, 10), "10-19": (10, 20), "20": (20, 21)}


def save(cfg, name, table, title, note=""):
    table.to_csv(reports_path(cfg, f"{name}.csv"), index=False, encoding="utf-8")
    reports_path(cfg, f"{name}.md").write_text(f"# {title}\n\n{note}\n\n{md_table(table)}\n", encoding="utf-8")


def int_view(table, cols):
    return table.assign(**{c: table[c].round().astype("int64") for c in cols if c in table})


def lk(series, a, b, default=0):
    """Lookup in a series with a sorted (int, int) index; key = a * 100000 + b."""
    keys = series.index.get_level_values(0).to_numpy(np.int64) * 100000 + series.index.get_level_values(1).to_numpy(np.int64)
    return lookup(keys, series.to_numpy(), np.asarray(a, np.int64) * 100000 + np.asarray(b, np.int64), default)


def parse_bin(b):
    if b.endswith("+"):
        return int(b[:-1]), 10 ** 6
    lo, _, hi = b.partition("-")
    return int(lo), int(hi or lo)


def age_groups(item_age, bins):
    """Age groups from config; item_age -1 (new item) counts as age 0."""
    age = np.maximum(item_age.to_numpy(np.int64), 0)
    labels = ["new" if str(b) == "0" else str(b) for b in bins]
    codes = np.select([(age >= lo) & (age <= hi) for lo, hi in map(parse_bin, map(str, bins))], labels, "?")
    return pd.Categorical(codes, categories=labels, ordered=True)


def add_shop_size(d, shop_month):
    """Shop size = mean monthly sales over months < t, quartiles among shops of the fold."""
    parts = []
    for t in sorted(d.date_block_num.unique()):
        hist = shop_month[shop_month.index.get_level_values(0) < t].groupby(level=1).mean()
        shops = d.loc[d.date_block_num == t, "shop_id"].unique()
        size = hist.reindex(shops).fillna(0)
        parts.append(pd.DataFrame({
            "date_block_num": t, "shop_id": shops, "shop_size": size.to_numpy(),
            "shop_q": pd.qcut(size.rank(method="first"), 4, labels=Q_LABELS).to_numpy(),
            "top4": (size.rank(ascending=False, method="first") <= 4).to_numpy()}))
    return d.merge(pd.concat(parts), on=["date_block_num", "shop_id"], how="left")


def load_pred(cfg, run_id):
    return pd.read_csv(Path(cfg["hw3"]["preds_dir"]) / f"{run_id}.csv.gz", dtype={"slice": "category"})


def prepare(df, cfg):
    """Predictions of the analysed model with features of the validation months, error types and groups."""
    hw = cfg["hw3"]
    months = cfg["val_months"] + cfg["diag_months"]
    d, ref = load_pred(cfg, hw["model_run"]), load_pred(cfg, hw["reference_run"])
    for k in KEYS:
        assert (d[k].to_numpy() == ref[k].to_numpy()).all(), f"predictions are not aligned on {k}"
    d["pred_ref"] = ref.pred.to_numpy()
    d = d.merge(df.loc[df.date_block_num.isin(months), KEYS + EXTRA], on=KEYS, how="left", validate="one_to_one")
    assert d.item_age.notna().all()

    g = df[df.date_block_num < TEST_MONTH]
    item_total = g.groupby(["date_block_num", "item_id"]).y.sum()
    shop_month = g.groupby(["date_block_num", "shop_id"]).y.sum()
    pair_last = g[g.y > 0].groupby(["shop_id", "item_id"]).date_block_num.max()
    t, shop, item = (d[c].to_numpy(np.int64) for c in KEYS)

    d["e"] = d.pred - d.y
    d["se"] = d.e ** 2
    d["se_ref"] = (d.pred_ref - d.y) ** 2
    total, prev = lk(item_total, t, item), lk(item_total, t - 1, item)
    sp = hw["spike"]
    d["spike"] = (total >= sp["item_total_min"]) & (total >= sp["ratio"] * np.maximum(prev, 1))
    d["pair_last_pos"] = lk(pair_last, shop, item, default=-1)
    d = add_shop_size(d, shop_month)

    new = d.item_age == -1
    d["type"] = np.select([new & (d.e < 0), (new | (d.item_age == 1)) & (d.e > 0), ~new & (d.e < 0) & d.spike, d.e < 0],
                          ["T1", "T2", "T3", "T4"], "T5")
    d["age_group"] = age_groups(d.item_age, hw["age_bins"])
    cats = pd.read_csv(Path(cfg["data_dir"]) / "item_categories.csv")
    d["cat_top"] = d.item_category_id.map({i: n.split(" - ")[0] for i, n in zip(cats.item_category_id, cats.item_category_name)})
    d["month"] = d.date_block_num
    return d


# ---------- errors ----------

def errors_types(pool, cfg):
    rows = []
    for k, desc in TYPES.items():
        g = pool[pool.type == k]
        se = g.se.sum()
        rows.append({"type": k, "description": desc, "n_rows": len(g), "share_rows": len(g) / len(pool),
                     "share_se": se / pool.se.sum(), "rmse": float(np.sqrt(g.se.mean())) if len(g) else np.nan,
                     "mean_e": g.e.mean(), "share_y0": (g.y == 0).mean(),
                     "share_se_top4": g.se[g.top4].sum() / se if se else np.nan,
                     "share_y20": (g.y == cfg["clip"][1]).mean()})
    return pd.DataFrame(rows)


def error_examples(pool, cfg):
    data = Path(cfg["data_dir"])
    names = pd.read_csv(data / "items.csv").set_index("item_id").item_name
    cats = pd.read_csv(data / "item_categories.csv").set_index("item_category_id").item_category_name
    shops = pd.read_csv(data / "shops.csv").set_index("shop_id").shop_name
    tot = pool.assign(sold=pool.y_raw > 0).groupby(["date_block_num", "item_id"]).agg(
        n_shops_all=("y", "size"), sum_y_all=("y", "sum"), sum_y_raw=("y_raw", "sum"), n_shops_sold=("sold", "sum"),
        sum_pred_all=("pred", "sum"))
    rows = []
    for k in TYPES:
        g = pool[pool.type == k]
        top = (g.groupby(["date_block_num", "item_id"]).agg(
                   se_type=("se", "sum"), n_shops_type=("y", "size"), item_mean_lag_1=("item_mean_lag_1", "mean"),
                   item_mean_lag_2=("item_mean_lag_2", "mean"), item_mean_lag_3=("item_mean_lag_3", "mean"),
                   n_siblings=("n_siblings", "first"), item_age=("item_age", "first"),
                   category_id=("item_category_id", "first"))
                 .nlargest(3, "se_type").join(tot).reset_index())
        top["level"], top["type"] = "item", k
        rows.append(top)
        if len(g):
            r = g.loc[[g.se.idxmax()]]
            rows.append(pd.DataFrame({
                "level": "row", "type": k, "date_block_num": r.date_block_num, "item_id": r.item_id,
                "category_id": r.item_category_id, "item_mean_lag_1": r.item_mean_lag_1, "n_siblings": r.n_siblings,
                "item_age": r.item_age, "se_type": r.se, "shop_id": r.shop_id, "y": r.y, "y_raw": r.y_raw,
                "cnt_lag_1": r.cnt_lag_1, "pred": r.pred}))
    out = pd.concat(rows, ignore_index=True)
    out["item_name"] = out.item_id.map(names)
    out["category"] = out.category_id.map(cats)
    out["shop_name"] = out.shop_id.map(shops)
    cols = ["level", "type", "date_block_num", "item_id", "item_name", "category", "item_age", "n_siblings",
            "item_mean_lag_1", "item_mean_lag_2", "item_mean_lag_3", "n_shops_all", "n_shops_type", "n_shops_sold",
            "sum_y_all", "sum_y_raw", "sum_pred_all", "se_type", "shop_id", "shop_name", "y", "y_raw", "cnt_lag_1", "pred"]
    return out[cols]


def hypothesis_checks(pool, cfg):
    rows = []

    def add(typ, check, group, metric, value, n):
        rows.append({"type": typ, "check": check, "group": group, "n": int(n), "metric": metric, "value": float(value)})

    def add_stats(typ, check, group, g):
        add(typ, check, group, "bias", g.e.mean() if len(g) else np.nan, len(g))
        add(typ, check, group, "rmse", rmse(g.e.to_numpy()) if len(g) else np.nan, len(g))

    # T1
    new = pool[pool.item_age == -1]
    it = new.groupby(["date_block_num", "item_id"]).agg(y=("y", "mean"), pred=("pred", "mean"))
    add("T1", "new items, item-month level (mean over shops): Spearman pred vs y", "all", "spearman",
        it.y.rank().corr(it.pred.rank()), len(it))
    top = (it.y >= it.y.quantile(0.9)).to_numpy()
    for name, m in (("top 10% by y", top), ("other 90%", ~top)):
        add("T1", "new items: sum pred / sum y", name, "ratio", it.pred[m].sum() / it.y[m].sum(), m.sum())
    sib = np.minimum(new.n_siblings, 4)
    for k in (1, 2, 3, 4):
        add_stats("T1", "new items by n_siblings (4 = 4+)", str(k), new[sib == k])

    # T2
    known = pool[pool.item_age >= 1]
    q3 = known.item_mean_lag_1.quantile(0.75)
    age = np.maximum(pool.item_age, 0)
    for a in range(4):
        add_stats("T2", "bias and RMSE by item age (0 = new)", f"age {a}", pool[age == a])
        if a:
            add_stats("T2", f"same, items with item_mean_lag_1 >= {q3:.3f} (Q3 of known items; new items have no lag)",
                      f"age {a}", pool[(age == a) & (pool.item_mean_lag_1 >= q3)])
    a1 = (pool[(pool.item_age == 1) & (pool.item_mean_lag_1 > 0)].groupby(["date_block_num", "item_id"])
          .agg(y=("y", "mean"), pred=("pred", "mean"), lag=("item_mean_lag_1", "first")))
    for name, g in (("all age-1 items", a1), (f"lag >= {q3:.3f}", a1[a1.lag >= q3])):
        add("T2", "age 1, item level: median y_t / item_mean_lag_1", name, "median_ratio_y", (g.y / g.lag).median(), len(g))
        add("T2", "age 1, item level: median pred / item_mean_lag_1", name, "median_ratio_pred", (g.pred / g.lag).median(), len(g))

    t2 = pool.type == "T2"
    for name, m in (("y == 0", pool.y == 0), ("y > 0", pool.y > 0)):
        add("T2", f"share of rows with {name} that are type T2", name, "share_rows", t2[m].mean(), t2[m].sum())
        add("T2", f"share of SE of rows with {name} that comes from type T2", name, "share_se",
            pool.se[m & t2].sum() / pool.se[m].sum(), t2[m].sum())
    add("T2", "age 1 items with item_mean_lag_1 > 0: number of items with lag >= Q3 (value) among all such items (n)",
        "age 1", "n_items_above_q3", len(a1[a1.lag >= q3]), len(a1))
    new_items = pool.loc[pool.item_age == -1, ["date_block_num", "item_id"]].drop_duplicates()
    first = first_sale(cfg)
    new_items["first_block"] = new_items.item_id.map(first.block)
    day = new_items.item_id.map(first.day)[new_items.first_block == new_items.date_block_num]
    add("T2", "new items first sold in their release month: median day of month of first sale", "new items",
        "median_day", day.median(), len(day))
    add("T2", "new items first sold in their release month: share with first sale after the 10th", "new items",
        "share_after_10", (day > 10).mean(), len(day))
    # age 1, split by the day of first sale in the release month (only items whose first sale is in that month)
    a1d = a1.reset_index()
    rel = a1d.date_block_num - 1
    a1d["day"] = a1d.item_id.map(first.day).where(a1d.item_id.map(first.block) == rel)
    a1d = a1d[a1d.day.notna()]
    for name, g in (("first sale day <= 10", a1d[a1d.day <= 10]), ("first sale day > 10", a1d[a1d.day > 10])):
        add("T2", "age 1, item level, by day of first sale in the release month: median y_t / item_mean_lag_1", name,
            "median_ratio_y", (g.y / g.lag).median(), len(g))
        add("T2", "age 1, item level, by day of first sale in the release month: median pred / item_mean_lag_1", name,
            "median_ratio_pred", (g.pred / g.lag).median(), len(g))
    # item level: new items where the T2 (overprediction) SE exceeds the T1 SE (nearly every new item has rows of both types)
    nw = pool[pool.item_age == -1]
    se_t = nw.pivot_table(index=["date_block_num", "item_id"], columns="type", values="se", aggfunc="sum", fill_value=0)
    t2_new = se_t[se_t.get("T2", 0) > se_t.get("T1", 0)].reset_index()[["date_block_num", "item_id"]]
    d2 = t2_new.item_id.map(first.day)[t2_new.item_id.map(first.block) == t2_new.date_block_num]
    add("T2", "new items with T2 SE > T1 SE (item level): share with first sale after the 25th of the release month", "new items, T2 SE > T1 SE",
        "share_after_25", (d2 > 25).mean(), len(d2))
    add("T2", "all new items (item level): share with first sale after the 25th of the release month", "new items",
        "share_after_25", (day > 25).mean(), len(day))
    add("T2", "item 4719 (Mad Max PC): day of month of first sale", "item 4719", "day", first.day[4719], 1)
    add("T2", "item 4719 (Mad Max PC): month (date_block_num) of first sale", "item 4719", "date_block_num",
        first.block[4719], 1)

    # T3 (hindsight: price of month t and total sales of the item in t are not known at forecast time)
    price = item_month_price(load_sales(cfg)).set_index(["date_block_num", "item_id"]).price.sort_index()
    kn = (known.assign(is_t3=known.type == "T3").groupby(["date_block_num", "item_id"])
               .agg(spike=("spike", "first"), is_t3=("is_t3", "max")).reset_index())
    t, i = kn.date_block_num.to_numpy(np.int64), kn.item_id.to_numpy(np.int64)
    p_t, p_prev = lk(price, t, i, default=np.nan), lk(price, t - 1, i, default=np.nan)
    ok = ~np.isnan(p_t) & ~np.isnan(p_prev)
    drop = p_t <= 0.9 * p_prev
    for name, m in (("items with T3 rows", kn.is_t3.to_numpy(bool)), ("known items without spike", ~kn.spike.to_numpy(bool))):
        m = m & ok
        add("T3", "share of items whose mean price in t is >= 10% below t-1 (hindsight: price of month t)", name,
            "share_price_drop", drop[m].mean(), m.sum())

    # T4
    for q, g in pool.groupby("shop_q", observed=True):
        add_stats("T4", "all rows by shop-size quartile", q, g)
    t4 = pool[pool.type == "T4"]
    for q, g in t4.groupby("shop_q", observed=True):
        add("T4", "share of T4 SE by shop-size quartile", q, "share_se", g.se.sum() / t4.se.sum(), len(g))
    y20 = pool[pool.y == cfg["clip"][1]]
    add_stats("T4", "rows with y == 20 (clip)", "y == 20", y20)
    add("T4", "share of T4 SE from rows with y == 20", "y == 20", "share_se", t4.se[t4.y == cfg["clip"][1]].sum() / t4.se.sum(),
        (t4.y == cfg["clip"][1]).sum())

    for k, n in y20.type.value_counts().reindex(list(TYPES), fill_value=0).items():
        add("T4", "rows with y == 20 by error type", k, "rows", n, n)

    # T5
    t5 = pool[pool.type == "T5"]
    z = t5[t5.y == 0]
    add("T5", "share of T5 rows with y == 0", "T5", "share", (t5.y == 0).mean(), len(t5))
    add("T5", "T5 rows with y == 0: pair never sold before (pair_age == -1)", "y == 0", "share", (z.pair_age == -1).mean(), len(z))
    add("T5", "T5 rows with y == 0: pair_last_sale_ago > 6", "y == 0", "share", (z.pair_last_sale_ago > 6).mean(), len(z))
    # the last validation month has no future months, so it is left out
    zf = z[z.date_block_num < z.date_block_num.max()]
    add("T5", "T5 rows with y == 0, months before the last one: pair has no sales in months t+1..33 (hindsight)",
        "y == 0", "share", (zf.pair_last_pos < zf.date_block_num).mean(), len(zf))
    return pd.DataFrame(rows)


def first_sale(cfg):
    """Month and day of month of the first sale (item_cnt_day > 0) per item."""
    s = pd.read_csv(Path(cfg["data_dir"]) / "sales_train.csv", usecols=["date", "date_block_num", "item_id", "item_cnt_day"])
    s = s[s.item_cnt_day > 0]
    key = (s.date_block_num * 100 + s.date.str[:2].astype(int)).groupby(s.item_id).min()
    return pd.DataFrame({"block": key // 100, "day": key % 100})


def raw_history(ex, cfg):
    """Raw sales (no cleaning, all shops, item_cnt_day sum) around the item examples and for the T5 row examples."""
    s = pd.read_csv(Path(cfg["data_dir"]) / "sales_train.csv", usecols=["date", "date_block_num", "shop_id", "item_id", "item_cnt_day"])
    s["day"] = pd.to_datetime(s.date, format="%d.%m.%Y")
    names = pd.read_csv(Path(cfg["data_dir"]) / "items.csv").set_index("item_id").item_name
    items = ex[ex.level == "item"]
    pairs = items[["type", "date_block_num", "item_id"]].drop_duplicates(["date_block_num", "item_id"])
    pos = s[s.item_cnt_day > 0]
    first_ever = pos.groupby("item_id").day.min()
    by_month = s[s.item_id.isin(pairs.item_id)].groupby(["item_id", "date_block_num"]).agg(
        raw=("item_cnt_day", "sum"), shops=("shop_id", "nunique"))
    in_t = pos[pos.item_id.isin(pairs.item_id)].groupby(["item_id", "date_block_num"]).day.agg(["min", "max"])
    shops_pos = pos[pos.item_id.isin(pairs.item_id)].groupby(["item_id", "date_block_num", "shop_id"]).item_cnt_day.sum()
    shops_pos = shops_pos[shops_pos > 0].groupby(level=[0, 1]).size()
    rows = []
    for r in pairs.itertuples():
        row = {"type": r.type, "date_block_num": r.date_block_num, "item_id": r.item_id, "item_name": names[r.item_id],
               "first_sale_ever": first_ever.get(r.item_id), "first_sale_in_t": in_t["min"].get((r.item_id, r.date_block_num)),
               "last_sale_in_t": in_t["max"].get((r.item_id, r.date_block_num))}
        for k in (-2, -1, 0, 1, 2):
            m = r.date_block_num + k
            ok = 0 <= m <= 33
            row[f"raw_m{k:+d}" if k else "raw_m0"] = by_month.raw.get((r.item_id, m), 0.0) if ok else np.nan
            row[f"shops_m{k:+d}" if k else "shops_m0"] = shops_pos.get((r.item_id, m), 0) if ok else np.nan
        rows.append(row)
    hist = pd.DataFrame(rows)
    for c in ("first_sale_ever", "first_sale_in_t", "last_sale_in_t"):
        hist[c] = hist[c].dt.strftime("%Y-%m-%d").fillna("-")
    num = [c for c in hist if c.startswith(("raw_", "shops_"))]
    hist[num] = hist[num].round(0).astype("Int64")

    rws = ex[(ex.level == "row") & (ex.type == "T5")]
    out = []
    for r in rws.itertuples():
        mine = s[(s.shop_id == r.shop_id) & (s.date_block_num.between(23, 33))]
        item = mine[mine.item_id == r.item_id].groupby("date_block_num").item_cnt_day.sum()
        shop = mine.groupby("date_block_num").item_cnt_day.sum()
        out.append(pd.DataFrame({"type": r.type, "shop_id": r.shop_id, "item_id": r.item_id, "date_block_num": range(23, 34),
                                 "item_raw": item.reindex(range(23, 34), fill_value=0.0).to_numpy(),
                                 "shop_raw_all_items": shop.reindex(range(23, 34), fill_value=0.0).to_numpy()}))
    shop_hist = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    return hist, shop_hist.astype({c: "int64" for c in shop_hist if c != "type"})


def calibration_by_y(pool):
    rows = []
    for name in ["all"] + SLICES:
        sub = pool if name == "all" else pool[pool.slice == name]
        for label, (lo, hi) in Y_BINS.items():
            g = sub[(sub.y >= lo) & (sub.y < hi)]
            rows.append({"slice": name, "y_bin": label, "n": len(g), "mean_y": g.y.mean(), "mean_pred": g.pred.mean(),
                         "mean_pred/mean_y": g.pred.mean() / g.y.mean() if g.y.mean() > 0 else np.nan})
    return pd.DataFrame(rows)


def month_breakdown(pool):
    rows = []
    for t, f in pool.groupby("date_block_num"):
        per_item = f.groupby("item_id").se.sum()
        top = per_item.nlargest(10).index
        rows.append({"fold": t, "n_rows": len(f), "rmse": rmse(f.e.to_numpy()), "n_new_items": f.item_id[f.slice == "C"].nunique(),
                     "share_se_C": f.se[f.slice == "C"].sum() / f.se.sum(), "share_se_top10": per_item[top].sum() / f.se.sum(),
                     "rmse_wo_top10": rmse(f.e[~f.item_id.isin(top)].to_numpy())})
    return pd.DataFrame(rows)


def calibration(pool):
    rows = []
    for name in ["all"] + SLICES:
        sub = pool if name == "all" else pool[pool.slice == name]
        g = (sub.groupby(pd.cut(sub.pred, CAL_BINS, right=False), observed=True)
                .agg(n=("y", "size"), mean_pred=("pred", "mean"), mean_y=("y", "mean")).reset_index())
        g.insert(0, "slice", name)
        g["pred"] = g.pred.astype(str)
        rows.append(g.rename(columns={"pred": "pred_bin"}))
    return pd.concat(rows, ignore_index=True)


def errors_figures(pool, cal, cal_y, types, cfg):
    _, (ax, ax_y) = plt.subplots(1, 2, figsize=(11, 5))
    for s in SLICES:
        g = cal[(cal.slice == s) & (cal.n >= 30)]
        ax.plot(g.mean_pred, g.mean_y, "o-", label=f"{s} (n bins {len(g)})")
        g = cal_y[(cal_y.slice == s) & (cal_y.n >= 30)]
        ax_y.plot(g.mean_y, g.mean_pred, "o-", label=s)
    ax.plot([0, 20], [0, 20], "k--", lw=1, label="ideal")
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_xlabel("mean pred in bin")
    ax.set_ylabel("mean y in bin")
    ax.set_title("By pred bins (bins with n >= 30)")
    ax_y.plot([0, 20], [0, 20], "k--", lw=1, label="ideal")
    ax_y.set_xlabel("mean y in y bin (0, 1, 2-4, 5-9, 10-19, 20)")
    ax_y.set_ylabel("mean pred in y bin")
    ax_y.set_title("By y bins (hindsight: bins use true y)")
    for a in (ax, ax_y):
        a.legend()
    save_fig(cfg, "calibration.png")

    groups = [(g, pool.e[pool.age_group == g].to_numpy()) for g in pool.age_group.cat.categories]
    groups = [(g, e) for g, e in groups if len(e)]
    plt.figure(figsize=(6.5, 4))
    plt.boxplot([e for _, e in groups], showfliers=False, whis=(5, 95))
    plt.xticks(range(1, len(groups) + 1), [g for g, _ in groups])
    plt.axhline(0, color="gray", lw=1)
    plt.xlabel("item age, months (new = release month)")
    plt.ylabel("e = pred - y (whiskers 5-95%)")
    plt.title("Residuals by item age")
    save_fig(cfg, "residuals_by_age.png")

    x = np.arange(len(types))
    plt.figure(figsize=(6.5, 4))
    plt.bar(x - 0.2, types.share_rows, 0.4, label="share of rows")
    plt.bar(x + 0.2, types.share_se, 0.4, label="share of squared error")
    plt.xticks(x, types.type)
    plt.title("Rows vs squared error by error type")
    plt.legend()
    save_fig(cfg, "se_share_by_type.png")


def errors_part(d, cfg, start):
    pool = d[d.date_block_num.isin(cfg["val_months"])]
    types = errors_types(pool, cfg)
    note = (f"Пул фолдов {cfg['val_months']}, {len(pool)} строк, модель {cfg['hw3']['model_run']}, e = pred - y. "
            f"Типы не пересекаются, приоритет T1 > T2 > T3 > T4 > T5. Общий RMSE {rmse(pool.e.to_numpy()):.4f}. "
            f"T3 определяется по y других магазинов (разбор задним числом).")
    save(cfg, "errors_types", types, "Типы ошибок", note)
    save(cfg, "error_examples", ex := error_examples(pool, cfg), "Примеры ошибок")
    lvl = ex.level == "item"
    int_cols = ["item_id", "n_siblings", "item_age", "date_block_num", "n_shops_all", "n_shops_type", "n_shops_sold",
                "sum_y_all", "sum_y_raw", "y_raw", "cnt_lag_1", "shop_id"]
    item_cols = ["type", "date_block_num", "item_id", "item_name", "category", "item_age", "n_siblings", "item_mean_lag_1",
                 "item_mean_lag_2", "item_mean_lag_3", "n_shops_all", "n_shops_type", "n_shops_sold", "sum_y_all",
                 "sum_y_raw", "sum_pred_all", "se_type"]
    row_cols = ["type", "date_block_num", "item_id", "item_name", "shop_id", "shop_name", "y", "y_raw", "pred", "item_age",
                "n_siblings", "item_mean_lag_1", "cnt_lag_1"]
    reports_path(cfg, "error_examples.md").write_text(
        "# Примеры ошибок\n\nТоп-3 пары (месяц, товар) по сумме SE внутри типа (суммы по всем магазинам товара в месяце), "
        "затем строка (магазин) с наибольшей ошибкой в типе. sum_y_all: сумма клипнутого y (до 20 на пару "
        "магазин-товар), sum_y_raw: сумма сырых продаж без клипа, n_shops_sold: магазинов с сырыми продажами > 0; "
        "y_raw: сырые продажи строки, cnt_lag_1: клипнутый y пары в предыдущем месяце.\n\n"
        f"{md_table(int_view(ex[lvl][item_cols], int_cols))}\n\n{md_table(int_view(ex[~lvl][row_cols], int_cols))}\n",
        encoding="utf-8")
    hyp = hypothesis_checks(pool, cfg)
    save(cfg, "hypothesis_checks", hyp, "Проверки гипотез по типам ошибок",
         "Проверки с пометкой hindsight используют информацию из месяца t, недоступную на момент прогноза. "
         "День первой продажи берётся из sales_train.csv (первая запись с item_cnt_day > 0).")
    hist, shop_hist = raw_history(ex, cfg)
    save(cfg, "example_history", hist, "История продаж товаров из примеров ошибок",
         "Сырые продажи по всем магазинам, включая магазины вне сетки; sum_y_raw в error_examples - только магазины сетки. "
         "Без очистки load_sales (дубли, выбросы, слияние магазинов не применяются). raw_m+k: сумма item_cnt_day в месяце t+k "
         "(пусто вне 0..33), shops_m+k: число магазинов с суммой продаж > 0. Даты первой и последней продажи - по записям "
         "с item_cnt_day > 0.")
    save(cfg, "shop_item_history", shop_hist, "История пары магазин-товар для row-примеров T5",
         "Сырые продажи без очистки: item_raw - товар в этом магазине, shop_raw_all_items - все товары магазина, по месяцам 23..33.")
    cal, cal_y = calibration(pool), calibration_by_y(pool)
    save(cfg, "calibration", cal, "Калибровка прогноза по корзинам pred")
    save(cfg, "calibration_by_y", cal_y, "Калибровка по корзинам фактического y",
         "Корзины по y (разбор задним числом, y неизвестен на момент прогноза): отношение mean_pred / mean_y показывает, "
         "где прогноз занижен или завышен. y в корзине 20 клипнут (сырые продажи >= 20).")
    month = month_breakdown(pool)
    save(cfg, "month_breakdown", month, "Разбор фолдов по месяцам",
         "n_new_items: уникальные товары среза C фолда. share_se_C: доля SE фолда от строк среза C. share_se_top10: доля SE "
         "фолда от 10 пар (месяц, товар) с наибольшей суммой SE внутри фолда; rmse_wo_top10: RMSE фолда без строк этих "
         "10 товаров.")
    errors_figures(pool, cal, cal_y, types, cfg)
    log(start, "errors done")


# ---------- slices ----------

def group_row(sub, pool, name, group, cfg):
    hw = cfg["hw3"]
    ref = hw["reference_run"]
    e, e_ref = sub.e.to_numpy(), (sub.pred_ref - sub.y).to_numpy()
    n_items = sub.item_id.nunique()
    share_rows = len(sub) / len(pool) if pool is not None else np.nan
    small = bool(pool is not None and (n_items < hw["small_group"]["min_items"]
                                       or share_rows < hw["small_group"]["min_share_rows"]))
    row = {"slice": name, "group": group, "n_rows": len(sub), "n_items": n_items, "share_rows": share_rows,
           "mean_y": sub.y.mean(), "mean_pred": sub.pred.mean(), "bias": e.mean(), "rmse": rmse(e),
           "ci_low": np.nan, "ci_high": np.nan, "ci_shop_low": np.nan, "ci_shop_high": np.nan,
           "share_se": sub.se.sum() / pool.se.sum() if pool is not None else np.nan,
           f"rmse_{ref}": rmse(e_ref), f"delta_vs_{ref}": rmse(e) - rmse(e_ref),
           "delta_ci_low": np.nan, "delta_ci_high": np.nan, "small": small}
    if not small:
        boot = item_bootstrap_rmse(sub.item_id.to_numpy(), {"a": e, "b": e_ref}, cfg["n_boot"], cfg["seed"])
        delta = boot["a"] - boot["b"]
        row.update({"ci_low": np.percentile(boot["a"], 2.5), "ci_high": np.percentile(boot["a"], 97.5),
                    "delta_ci_low": np.percentile(delta, 2.5), "delta_ci_high": np.percentile(delta, 97.5)})
        if name == "S3":
            boot = item_bootstrap_rmse(sub.shop_id.to_numpy(), {"a": e}, cfg["n_boot"], cfg["seed"])["a"]
            row.update({"ci_shop_low": np.percentile(boot, 2.5), "ci_shop_high": np.percentile(boot, 97.5)})
    return row


def stability(pool, table, cfg):
    rows = []
    months = cfg["val_months"]
    for name, col in list(SLICE_COLS.items())[:4]:
        g = pool.groupby([col, "date_block_num"], observed=True)[["se", "se_ref"]].mean().pipe(np.sqrt)
        per, per_ref = (g[c].unstack("date_block_num").reindex(columns=months) for c in ("se", "se_ref"))
        per.index, per_ref.index = per.index.astype(str), per_ref.index.astype(str)
        tab = table[table.slice == name].set_index("group")
        keep = tab.index[~tab.small.to_numpy(bool)]
        ranks = per.loc[per.index.intersection(keep)].rank(method="min")
        pool_rank = tab.rmse[keep].rank(method="min")
        for grp in tab.index:
            rec = {"slice": name, "group": grp}
            rec.update({f"rmse_{t}": per.loc[grp, t] for t in months})
            rec.update({f"rank_{t}": ranks.loc[grp, t] if grp in ranks.index else np.nan for t in months})
            rec["rank_pool"] = pool_rank.get(grp, np.nan)
            rec["folds_same_rank"] = sum(rec[f"rank_{t}"] == rec["rank_pool"] for t in months) if grp in keep else np.nan
            rec["folds_e3_better"] = int((per.loc[grp] < per_ref.loc[grp]).sum())
            rows.append(rec)
    ranks = [c for c in rows[0] if c.startswith("rank") or c == "folds_same_rank"]
    return pd.DataFrame(rows).astype({c: "Int64" for c in ranks})


def plot_slices(table, total_rmse, cfg):
    names = ["S1", "S2", "S3"]
    counts = [int((table.slice == n).sum()) for n in names]
    fig, axes = plt.subplots(3, 1, figsize=(8, 2 + 0.28 * sum(counts)), gridspec_kw={"height_ratios": counts})
    for ax, n in zip(axes, names):
        s = table[table.slice == n].iloc[::-1]
        small = s.small.to_numpy(bool)
        pos, ok = np.arange(len(s)), ~small
        ax.barh(pos, s.rmse, color=np.where(small, "lightgray", "C0"),
                tick_label=[g + (" (small)" if m else "") for g, m in zip(s.group, small)])
        ax.errorbar(s.rmse[ok], pos[ok], xerr=np.array([s.rmse - s.ci_low, s.ci_high - s.rmse])[:, ok].clip(0),
                    fmt="none", ecolor="k", capsize=3, label="CI by items")
        if n == "S3":
            ax.errorbar(s.rmse[ok], pos[ok] + 0.25, xerr=np.array([s.rmse - s.ci_shop_low, s.ci_shop_high - s.rmse])[:, ok].clip(0),
                        fmt="none", ecolor="C1", capsize=3, label="CI by shops")
            ax.legend(fontsize=7)
        ax.axvline(total_rmse, color="red", ls="--", lw=1)
        ax.set_title(f"{n}: RMSE with 95% CI (red: pooled RMSE; gray: small group, no CI)", fontsize=9)
    save_fig(cfg, "slices.png")


def slices_part(d, cfg, start):
    hw = cfg["hw3"]
    pool = d[d.date_block_num.isin(cfg["val_months"])]
    rows = [group_row(sub, pool, name, str(g), cfg)
            for name, col in SLICE_COLS.items() for g, sub in pool.groupby(col, observed=True)]
    for t in cfg["diag_months"]:
        rows.append(group_row(d[d.date_block_num == t], None, "S4",
                              f"{t} (diagnostic, {t - cfg['first_train_month']} mo train, 1 seed)", cfg))
    table = pd.DataFrame(rows)
    note = (f"Пул фолдов {cfg['val_months']}, модель {hw['model_run']}, сравнение с {hw['reference_run']}. "
            f"S0: срезы A/B/C, S1: возраст товара (new = новинка), S2: верхний уровень категории, S3: квартиль размера "
            f"магазина, S4: месяц. small: n_items < {hw['small_group']['min_items']} или доля строк < "
            f"{hw['small_group']['min_share_rows']}, CI не считается. Доверительные интервалы: bootstrap по товарам, "
            f"{cfg['n_boot']} повторов; для S3 дополнительно ci_shop_*: bootstrap по магазинам (для остальных срезов NaN).")
    save(cfg, "slices", table, "Диагностика по срезам", note)
    stab = stability(pool, table, cfg)
    save(cfg, "slice_stability", stab, "Стабильность срезов по фолдам",
         "rank: 1 = наименьший RMSE среди не малых групп среза; folds_e3_better: число фолдов, где модель лучше референса.")
    plot_slices(table, rmse(pool.e.to_numpy()), cfg)
    log(start, "slices done")


# ---------- robustness ----------

def noisy_frame(base, sigma, seed, cfg, month=None):
    """Copy of the grid with multiplicative lognormal noise (mean 1) on positive raw sales (of one month if given),
    features recomputed."""
    g = base.copy()
    y = g.y_raw.to_numpy().copy()
    pos = y > 0
    if month is not None:
        pos &= g.date_block_num.to_numpy() == month
    if sigma > 0:
        z = np.random.default_rng(seed).standard_normal(pos.sum())
        y[pos] *= np.exp(sigma * z - sigma ** 2 / 2)
        y[pos] = np.clip(y[pos], 0, None)
    g["y_raw"] = y
    g["y"] = np.clip(y, *cfg["clip"]).astype("float32")
    return add_hw2_features(add_features(g, cfg), cfg)


def robustness_part(df, base, cfg, start):
    rb = cfg["hw3"]["robustness"]
    run = next(r for r in cfg["runs"] if r["id"] == cfg["hw3"]["model_run"])
    features = run_features(cfg, run)
    first, folds = cfg["first_train_month"], cfg["val_months"]
    months = df.date_block_num.to_numpy()
    rows = {m: np.searchsorted(months, m) for m in range(first, 36)}
    records, models, full = [], {}, {}

    def score(check, cond, seed, t, pred, n_train, new_share):
        val = df.iloc[rows[t]:rows[t + 1]]
        err = np.clip(pred, *cfg["clip"]) - val.y.to_numpy()
        rec = {"check": check, "condition": cond, "seed": seed, "fold": t, "rmse": rmse(err)}
        for s in SLICES:
            m = (val.slice == s).to_numpy()
            rec[f"rmse_{s}"] = rmse(err[m]) if m.any() else np.nan
        records.append({**rec, "n_train_rows": n_train, "new_share": new_share})

    items = np.unique(df.item_id.iloc[rows[first]:rows[folds[-1]]].to_numpy())
    for frac in rb["train_fracs"]:
        for seed in ([-1] if frac == 1 else rb["subsample_seeds"]):
            chosen = None if frac == 1 else np.random.default_rng(seed).choice(items, int(frac * len(items)), replace=False)
            for t in folds:
                train = df.iloc[rows[first]:rows[t]]
                if chosen is not None:
                    train = train[train.item_id.isin(chosen)]
                model = LGBMRegressor(**cfg["lgbm"], random_state=rb["model_seed"])
                model.fit(train[features], train.y, categorical_feature=CATEGORICAL)
                n_train, new_share = len(train), float((train.item_age == -1).mean())
                if frac == 1:
                    models[t], full[t] = model, (n_train, new_share)
                score("R1_train_size", f"frac={float(frac)}", seed, t, model.predict(df.iloc[rows[t]:rows[t + 1]][features]),
                      n_train, new_share)
            log(start, f"R1 frac {frac} seed {seed} done")
            gc.collect()

    clean = {r["fold"]: r["rmse"] for r in records if r["condition"] == "frac=1.0"}
    checks, sigma0_diff = [], 0.0
    for sigma in rb["noise_sigmas"]:
        for seed in (rb["noise_seeds"][:1] if sigma == 0 else rb["noise_seeds"]):
            noisy = noisy_frame(base, sigma, seed, cfg)
            assert (noisy.date_block_num.to_numpy() == months).all()
            for t in folds:
                pred = models[t].predict(noisy.iloc[rows[t]:rows[t + 1]][features])
                score("R2_noise", f"sigma={float(sigma)}", seed, t, pred, *full[t])
                if sigma == 0:
                    sigma0_diff = max(sigma0_diff, abs(records[-1]["rmse"] - clean[t]))
                    assert sigma0_diff < 1e-5, "sigma=0 does not reproduce the clean metric"
            del noisy
            gc.collect()
            log(start, f"R2 sigma {sigma} seed {seed} done")

    # leak check: noise only in the last validation month must not change any model feature of that month
    last, sigma, seed = folds[-1], max(rb["noise_sigmas"]), rb["noise_seeds"][0]
    noisy = noisy_frame(base, sigma, seed, cfg, month=last)
    a, b = (x[features].iloc[rows[last]:rows[last + 1]].to_numpy(np.float64) for x in (noisy, df))
    leak = {"rows": len(a), "max_abs_diff": float(np.nanmax(np.abs(a - b))), "ok": bool(np.allclose(a, b, equal_nan=True))}
    del noisy
    assert leak["ok"], f"features of month {last} changed when only month {last} was noised: {leak}"
    log(start, f"leak check month {last}, sigma {sigma}: {leak}")

    res = pd.DataFrame(records)
    res.to_csv(reports_path(cfg, "robustness.csv"), index=False)
    summary = robustness_summary(res)
    ref = e3_reference(cfg, summary, leak, sigma0_diff, (last, sigma, seed))
    note = (f"Модель {cfg['hw3']['model_run']}, гиперпараметры без изменений, сид модели {rb['model_seed']}, фолды {folds}. "
            "RMSE: среднее по фолдам, затем среднее и std по сидам (seed -1: без подвыборки). R1: признаки посчитаны на "
            "полной истории, меняется число обучающих строк. R2: модели обучены на чистых данных, шум в сырых продажах "
            "всех месяцев, метрика против чистого y. ΔX: разность с чистым условием (frac=1.0 / sigma=0.0). "
            "rmse_std: std по сидам (ddof=1) от среднего по фолдам RMSE; в справке ниже сопоставимая величина для "
            "модели из ДЗ2 (сиды модели). Проверка утечки: шум (sigma = max, первый сид шума) только в строках последнего "
            "фолда, признаки модели в этих строках должны совпасть с чистыми.")
    summary.to_csv(reports_path(cfg, "robustness_summary.csv"), index=False)
    ref.to_csv(reports_path(cfg, "robustness_reference.csv"), index=False)
    reports_path(cfg, "robustness_summary.md").write_text(
        f"# Проверки устойчивости\n\n{note}\n\n{md_table(summary)}\n\n## Справка: разброс из ДЗ2\n\n{md_table(ref)}\n",
        encoding="utf-8")
    plot_sweep(res, summary, "R1_train_size", "share of training items", "rmse_vs_train_frac.png", cfg)
    plot_sweep(res, summary, "R2_noise", "noise sigma", "rmse_vs_noise.png", cfg)
    log(start, "robustness done")


def robustness_summary(res):
    cols = ["rmse", "rmse_A", "rmse_B", "rmse_C", "n_train_rows", "new_share"]
    per_seed = res.groupby(["check", "condition", "seed"], sort=False)[cols].mean().reset_index()
    rows = []
    for (check, cond), g in per_seed.groupby(["check", "condition"], sort=False):
        rows.append({"check": check, "condition": cond, "n_seeds": len(g), "rmse_mean": g.rmse.mean(),
                     "rmse_std": g.rmse.std(), "rmse_min": g.rmse.min(), "rmse_max": g.rmse.max(),
                     "rmse_A": g.rmse_A.mean(), "rmse_B": g.rmse_B.mean(), "rmse_C": g.rmse_C.mean(),
                     "n_train_rows": round(g.n_train_rows.mean()), "new_share": g.new_share.mean()})
    out = pd.DataFrame(rows).astype({"n_train_rows": "int64"})
    base = out[out.condition.isin(["frac=1.0", "sigma=0.0"])].set_index("check")
    for col in ("rmse", "rmse_A", "rmse_B", "rmse_C"):
        key = "rmse_mean" if col == "rmse" else col
        out[f"delta_{col}"] = out[key] - out.check.map(base[key])
    return out


def e3_reference(cfg, summary, leak, sigma0_diff, noise):
    hw = cfg["hw3"]
    with open(Path(hw["preds_dir"]).parent / "runs" / f"{hw['model_run']}.json", encoding="utf-8") as f:
        ps = pd.DataFrame(json.load(f)["per_seed"])
    ps = ps[ps.fold.isin(cfg["val_months"])]
    fold_mean = ps.groupby("fold").rmse.mean()
    seed0 = ps[ps.seed == ps.seed.min()].groupby("fold").rmse.mean().mean()
    r1 = summary[summary.condition == "frac=1.0"].rmse_mean.iloc[0]
    last, sigma, seed = noise
    return pd.DataFrame([
        {"metric": f"HW2 {hw['model_run']}: std over seeds of mean-over-folds RMSE (ddof=1), comparable to rmse_std in R1/R2",
         "value": ps.groupby("seed").rmse.mean().std()},
        {"metric": f"HW2 {hw['model_run']}: n model seeds", "value": ps.seed.nunique()},
        {"metric": "HW2: std over seeds of per-fold RMSE, averaged over folds", "value": ps.groupby("fold").rmse.std().mean()},
        {"metric": "HW2: std over folds of seed-mean RMSE", "value": fold_mean.std()},
        {"metric": f"{hw['model_run']} HW2 mean RMSE, seed {ps.seed.min()}", "value": seed0},
        {"metric": "R1 frac=1.0 mean RMSE (model_seed)", "value": r1},
        {"metric": "R2 sigma=0 recompute: max abs diff of fold RMSE vs clean (determinism of feature recompute)",
         "value": sigma0_diff},
        {"metric": f"R2 leak check (noise sigma={sigma}, seed {seed}, only month {last}): rows of month {last}",
         "value": leak["rows"]},
        {"metric": "R2 leak check: max abs diff of model features in month " f"{last} vs clean", "value": leak["max_abs_diff"]},
        {"metric": "R2 leak check: np.allclose(equal_nan=True), 1 = True", "value": int(leak["ok"])}])


def plot_sweep(res, summary, check, xlabel, name, cfg):
    r, s = res[res.check == check], summary[summary.check == check].copy()
    s["x"] = s.condition.str.split("=").str[1].astype(float)
    seeds = r.groupby(["condition", "seed"])[["rmse", "rmse_A", "rmse_B", "rmse_C"]].mean().reset_index()
    seeds["x"] = seeds.condition.str.split("=").str[1].astype(float)
    clean = seeds[seeds.condition.isin(["frac=1.0", "sigma=0.0"])][["rmse_A", "rmse_B", "rmse_C"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].errorbar(s.x, s.rmse_mean, yerr=s.rmse_std.fillna(0), fmt="o-", capsize=4, label="mean +- std over seeds")
    axes[0].scatter(seeds.x, seeds.rmse, s=10, color="gray", label="single seeds")
    axes[0].set_title("RMSE (mean over folds)")
    for col, ax_label in (("rmse_A", "A"), ("rmse_B", "B"), ("rmse_C", "C")):
        g = (seeds[col] - clean[col]).groupby(seeds.x).agg(["mean", "std"]).fillna(0)
        axes[1].errorbar(g.index, g["mean"], yerr=g["std"], fmt="o-", capsize=4, label=f"slice {ax_label}")
    axes[1].axhline(0, color="gray", lw=1)
    axes[1].set_title("Delta RMSE vs clean, by slice (+- std over seeds)")
    axes[1].set_ylabel("delta RMSE")
    axes[0].set_ylabel("RMSE")
    for ax in axes:
        ax.set_xlabel(xlabel)
        ax.legend()
    save_fig(cfg, name)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--part", default="errors,slices,robustness")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config, args.smoke)
    parts = set(args.part.split(","))
    if args.smoke:
        rb = cfg["hw3"]["robustness"]
        cfg["n_boot"] = 50
        cfg["hw3"]["preds_dir"] = "reports/hw2/smoke/preds"
        rb.update({"train_fracs": [1.0, 0.5], "subsample_seeds": rb["subsample_seeds"][:1], "noise_sigmas": [0, 0.25],
                   "noise_seeds": rb["noise_seeds"][:1]})
    start = time.time()

    base = build_grid(cfg)
    df = add_hw2_features(add_features(base.copy() if "robustness" in parts else base, cfg), cfg)
    log(start, f"frame {df.shape}, memory {df.memory_usage().sum() / 1e9:.2f} GB")
    if parts & {"errors", "slices"}:
        d = prepare(df, cfg)
        if "errors" in parts:
            errors_part(d, cfg, start)
        if "slices" in parts:
            slices_part(d, cfg, start)
        del d
    if "robustness" in parts:
        robustness_part(df, base, cfg, start)
    log(start, f"wrote results to {cfg['reports_dir']}")


if __name__ == "__main__":
    main()
