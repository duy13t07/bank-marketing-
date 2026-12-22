"""Thí nghiệm bổ sung: chia ngẫu nhiên so với chia theo thời gian (Phụ lục E của báo cáo).

Chạy:  python temporal_split.py            (cần bank-additional-full.csv cạnh tệp này, hoặc tải từ UCI)
Chỉ dùng hồi quy logistic và Random Forest với siêu tham số tốt nhất đã tìm ở notebook (không tìm lại),
để kết quả lặp lại được và không cần XGBoost. Kết quả lưu ở tables/temporal_split.csv.
"""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
HERE = os.path.dirname(os.path.abspath(sys.argv[0]))
path = os.path.join(HERE, "bank-additional-full.csv")
if not os.path.exists(path):
    import io, urllib.request, zipfile
    url = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
    z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url).read()))
    inner = zipfile.ZipFile(io.BytesIO(z.read("bank-additional.zip")))
    pd.read_csv(inner.open("bank-additional/bank-additional-full.csv"), sep=";").to_csv(path, sep=";", index=False)

df = pd.read_csv(path, sep=";").drop_duplicates().reset_index(drop=True)   # giữ nguyên thứ tự thời gian của tệp
df["y"] = (df["y"] == "yes").astype(int)
df["pdays_contacted"] = (df["pdays"] != 999).astype(int)
df["pdays"] = df["pdays"].replace(999, 0)
MACRO = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
cat_all = [c for c in df.select_dtypes(exclude="number").columns]
num_all = [c for c in df.select_dtypes(include="number").columns if c not in ("y", "duration")]


def make(model, cat, num):
    pre = ColumnTransformer([("num", StandardScaler(), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])
    if model == "LogReg":
        clf = LogisticRegression(max_iter=2000, C=10)
    else:
        clf = RandomForestClassifier(n_estimators=500, max_depth=16, min_samples_leaf=10, max_features="sqrt",
                                     n_jobs=-1, random_state=SEED)
    return Pipeline([("pre", pre), ("clf", clf)])


def evaluate(split, feats_name, drop_macro):
    num = [c for c in num_all if not (drop_macro and c in MACRO)]
    cat = cat_all
    feats = cat + num
    X, y = df[feats], df["y"]
    if split == "ngẫu nhiên":
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    else:
        k = int(len(df) * 0.8)
        Xtr, Xte, ytr, yte = X.iloc[:k], X.iloc[k:], y.iloc[:k], y.iloc[k:]
    rows = []
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    ths = np.linspace(0.05, 0.95, 91)
    for m in ["LogReg", "RandomForest"]:
        pipe = make(m, cat, num)
        oof = cross_val_predict(pipe, Xtr, ytr, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
        th = float(ths[int(np.argmax([f1_score(ytr, oof >= t) for t in ths]))])
        pipe.fit(Xtr, ytr)
        p = pipe.predict_proba(Xte)[:, 1]
        pred = (p >= th).astype(int)
        rows.append(dict(split=split, features=feats_name, model=m, n_train=len(ytr), n_test=len(yte),
                         pos_rate_train=ytr.mean(), pos_rate_test=yte.mean(), threshold=th,
                         roc_auc=roc_auc_score(yte, p), pr_auc=average_precision_score(yte, p),
                         precision=precision_score(yte, pred, zero_division=0), recall=recall_score(yte, pred),
                         f1=f1_score(yte, pred)))
        print(rows[-1], flush=True)
    return rows


out = []
for split in ["ngẫu nhiên", "theo thời gian"]:
    for name, drop in [("đủ đặc trưng", False), ("bỏ 5 chỉ số kinh tế", True)]:
        out += evaluate(split, name, drop)
res = pd.DataFrame(out)
os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)
res.to_csv(os.path.join(HERE, "tables", "temporal_split.csv"), index=False)
print(res.round(4).to_string())
