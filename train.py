import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb

# =====================
# データ読み込み
# =====================
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

# 目的変数変換
train['Heart Disease'] = train['Heart Disease'].map({
    'Presence': 1,
    'Absence': 0
})

X = train.drop(['id', 'Heart Disease'], axis=1)
y = train['Heart Disease']

X_test = test.drop(['id'], axis=1)

# =====================
# KFold設定
# =====================
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# OOF保存
oof_pred = np.zeros(len(train))
test_pred = np.zeros(len(test))

# =====================
# モデルループ
# =====================
for fold, (train_idx, valid_idx) in enumerate(skf.split(X, y)):
    print(f'Fold {fold+1}')

    X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
    y_train, y_valid = y.iloc[train_idx], y.iloc[valid_idx]

    # モデル定義
    rf = RandomForestClassifier(random_state=42)
    lr = LogisticRegression(max_iter=1000)
    lgbm = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        random_state=42
    )

    # 学習
    rf.fit(X_train, y_train)
    lr.fit(X_train, y_train)
    lgbm.fit(X_train, y_train)

    # 予測
    pred_rf = rf.predict_proba(X_valid)[:, 1]
    pred_lr = lr.predict_proba(X_valid)[:, 1]
    pred_lgb = lgbm.predict_proba(X_valid)[:, 1]

    # アンサンブル
    pred = (pred_rf + pred_lr + pred_lgb) / 3

    oof_pred[valid_idx] = pred

    # testも平均
    test_rf = rf.predict_proba(X_test)[:, 1]
    test_lr = lr.predict_proba(X_test)[:, 1]
    test_lgb = lgbm.predict_proba(X_test)[:, 1]

    test_pred += (test_rf + test_lr + test_lgb) / 3 / skf.n_splits

    # foldごとの精度
    score = roc_auc_score(y_valid, pred)
    print(f'AUC: {score}')

# =====================
# 全体スコア
# =====================
overall_score = roc_auc_score(y, oof_pred)
print("OOF AUC:", overall_score)

# =====================
# 提出ファイル
# =====================
submission = pd.DataFrame({
    'id': test['id'],
    'Heart Disease': test_pred
})

submission.to_csv('submission.csv', index=False)

print("Submission saved.")
