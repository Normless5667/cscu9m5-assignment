# -*- coding: utf-8 -*-
"""
CSCU9M5 Urban Infrastructure Failure Risk
跑 18 组实验，输出海报要用的两个表 + 混淆矩阵 + 特征重要性。
"""
import io
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.stdout.reconfigure(encoding="utf-8")

CSV = r"C:\Users\33239\Downloads\urbandata.csv"
OUT = r"C:\Users\33239\Documents\deepseek-harness\default-workspace\ml-assignment"

df = pd.read_csv(CSV)

# ---------- 特征 / 目标 ----------
y = df["failure"].astype(int)
inspector = df["inspector_id"]          # 只留作事后分组，不进模型
X = df.drop(columns=["failure", "inspector_id"])

num_cols = ["material_flexibility", "structural_mass_ratio", "recent_precipitation",
            "infrastructure_age", "surface_debris", "vibration_exposure",
            "asset_density", "moisture_stress"]
cat_cols = ["inspection_season", "inspection_window"]

# material_flexibility 截断到 40（离群值处理）
X["material_flexibility"] = X["material_flexibility"].clip(upper=40.0)

# 修正两个类别拼写错误（数据录入错误）
X["inspection_season"] = X["inspection_season"].replace({"sumer": "summer"})
X["inspection_window"] = X["inspection_window"].replace({"morni7ng": "morning"})

# ---------- 分层切分 70/15/15 ----------
X_tr, X_tmp, y_tr, y_tmp, insp_tr, insp_tmp = train_test_split(
    X, y, inspector, test_size=0.30, stratify=y, random_state=42)
X_val, X_te, y_val, y_te, insp_val, insp_te = train_test_split(
    X_tmp, y_tmp, insp_tmp, test_size=0.50, stratify=y_tmp, random_state=42)

print(f"train={len(X_tr)}  val={len(X_val)}  test={len(X_te)}")
print(f"正例比例  train={y_tr.mean():.3f}  val={y_val.mean():.3f}  test={y_te.mean():.3f}")

numeric_tf = Pipeline([
    ("imp", SimpleImputer(strategy="median")),
    ("sc", StandardScaler()),
])
categorical_tf = Pipeline([
    ("imp", SimpleImputer(strategy="most_frequent")),
    ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

pre = ColumnTransformer([
    ("num", numeric_tf, num_cols),
    ("cat", categorical_tf, cat_cols),
])


def make_pipe(clf):
    return Pipeline([("pre", pre), ("clf", clf)])


# ---------- 18 组配置 ----------
configs = []

for C in [0.01, 0.1, 1, 10]:
    configs.append(("LR", f"C={C}, l2",
                    make_pipe(LogisticRegression(C=C, penalty="l2", solver="lbfgs",
                                                 max_iter=3000))))
for C in [1, 0.1]:
    configs.append(("LR", f"C={C}, l1",
                    make_pipe(LogisticRegression(C=C, penalty="l1", solver="liblinear",
                                                 max_iter=3000))))

configs += [
    ("DT", "depth=3, leaf=5",
     make_pipe(DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=42))),
    ("DT", "depth=5, leaf=5",
     make_pipe(DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, random_state=42))),
    ("DT", "depth=7, leaf=2",
     make_pipe(DecisionTreeClassifier(max_depth=7, min_samples_leaf=2, random_state=42))),
    ("DT", "depth=None, leaf=1",
     make_pipe(DecisionTreeClassifier(max_depth=None, min_samples_leaf=1, random_state=42))),
    ("DT", "depth=5, leaf=10",
     make_pipe(DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, random_state=42))),
    ("DT", "depth=5, leaf=5, ccp=0.01",
     make_pipe(DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, ccp_alpha=0.01,
                                      random_state=42))),
]

nn_sets = [((8,), 1e-4, 0.001), ((16, 8), 1e-4, 0.001), ((16, 8), 1e-3, 0.001),
           ((32, 16), 1e-4, 0.001), ((32, 16), 1e-3, 0.01), ((64, 32), 1e-4, 0.001)]
for hl, alpha, lr in nn_sets:
    configs.append(("NN", f"hidden={hl}, alpha={alpha}, lr={lr}",
                    make_pipe(MLPClassifier(hidden_layer_sizes=hl, alpha=alpha,
                                            learning_rate_init=lr, max_iter=2000,
                                            early_stopping=True, n_iter_no_change=30,
                                            random_state=42))))

# ---------- 跑验证集 ----------
rows = []
best = None
for i, (fam, desc, pipe) in enumerate(configs, 1):
    pipe.fit(X_tr, y_tr)
    p = pipe.predict(X_val)
    proba = pipe.predict_proba(X_val)[:, 1]
    m = {
        "模型": fam, "配置": desc,
        "accuracy": accuracy_score(y_val, p),
        "precision": precision_score(y_val, p, zero_division=0),
        "recall": recall_score(y_val, p, zero_division=0),
        "F1": f1_score(y_val, p, zero_division=0),
        "ROC-AUC": roc_auc_score(y_val, proba),
    }
    rows.append(m)
    if best is None or m["F1"] > best[0]["F1"]:
        best = (m, pipe)
    print(f"{i:2d} {fam:3s} {desc:34s} F1={m['F1']:.3f} AUC={m['ROC-AUC']:.3f}")

val_df = pd.DataFrame(rows)
val_df.to_csv(f"{OUT}/table_hyperparams.csv", index=False, encoding="utf-8-sig")

# ---------- 冠军用 train+val 重训，测一次 ----------
best_m, best_pipe = best
# 重新构建一个干净的同配置模型（避免复用已 fit 的对象）
best_fam, best_desc = best_m["模型"], best_m["配置"]
champion = None
for fam, desc, pipe in configs:
    if fam == best_fam and desc == best_desc:
        champion = pipe
        break

X_trval = pd.concat([X_tr, X_val])
y_trval = pd.concat([y_tr, y_val])
champion.fit(X_trval, y_trval)

p_te = champion.predict(X_te)
proba_te = champion.predict_proba(X_te)[:, 1]
cm = confusion_matrix(y_te, p_te)
final = {
    "模型": best_fam, "配置": best_desc,
    "accuracy": accuracy_score(y_te, p_te),
    "precision": precision_score(y_te, p_te, zero_division=0),
    "recall": recall_score(y_te, p_te, zero_division=0),
    "F1": f1_score(y_te, p_te, zero_division=0),
    "ROC-AUC": roc_auc_score(y_te, proba_te),
    "TN": int(cm[0, 0]), "FP": int(cm[0, 1]),
    "FN": int(cm[1, 0]), "TP": int(cm[1, 1]),
}
print("\n=== 最终模型 ===")
for k, v in final.items():
    print(f"  {k}: {v}")

# ---------- 特征重要性 ----------
feature_names = None
try:
    feature_names = list(champion.named_steps["pre"].get_feature_names_out())
except Exception:
    pass

imp_rows = []
clf = champion.named_steps["clf"]
if hasattr(clf, "coef_"):
    coefs = clf.coef_[0]
    for n, c in zip(feature_names or range(len(coefs)), coefs):
        imp_rows.append({"特征": n, "LR系数": round(float(c), 4)})
elif hasattr(clf, "feature_importances_"):
    for n, c in zip(feature_names or range(len(clf.feature_importances_)),
                    clf.feature_importances_):
        imp_rows.append({"特征": n, "重要性": round(float(c), 4)})
if imp_rows:
    pd.DataFrame(imp_rows).to_csv(f"{OUT}/table_importance.csv",
                                 index=False, encoding="utf-8-sig")

# ---------- 检验员分组准确率 ----------
insp_te = insp_te.reset_index(drop=True)
pred_te = pd.Series(p_te)
grp = pd.DataFrame({"inspector": insp_te, "correct": (pred_te.values == y_te.values)})
by_ins = grp.groupby("inspector")["correct"].agg(["mean", "count"]).sort_values("count", ascending=False)
by_ins.to_csv(f"{OUT}/table_inspector_bias.csv", encoding="utf-8-sig")
print("\n=== 按检验员分组的准确率（前 5）===")
print(by_ins.head().to_string())

# ---------- 写汇总 ----------
with io.open(f"{OUT}/results.md", "w", encoding="utf-8") as f:
    f.write("# 实验结果\n\n")
    f.write(f"train={len(X_tr)}  val={len(X_val)}  test={len(X_te)}\n\n")
    f.write("## 验证集 18 组\n\n")
    cols = list(val_df.columns)
    f.write("| " + " | ".join(cols) + " |\n")
    f.write("|" + "---|" * len(cols) + "\n")
    for _, r in val_df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f"{v:.3f}" if isinstance(v, float) else str(v))
        f.write("| " + " | ".join(cells) + " |\n")
    f.write("\n\n## 最终模型（train+val 重训，test 一次）\n\n")
    for k, v in final.items():
        f.write(f"- {k}: {v}\n")
    f.write("\n## 混淆矩阵\n\n")
    f.write(f"| | 预测 0 | 预测 1 |\n|---|---|---|\n")
    f.write(f"| 实际 0 | {cm[0,0]} | {cm[0,1]} |\n")
    f.write(f"| 实际 1 | {cm[1,0]} | {cm[1,1]} |\n")

print("\n输出：table_hyperparams.csv / table_importance.csv / "
      "table_inspector_bias.csv / results.md")
