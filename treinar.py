"""Reproduz a MLP escolhida na Avaliação 2 e gera os artefatos do agente."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

DATA = Path(__file__).with_name("data")
CAT = ["Geography", "Gender"]
NUM = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
       "HasCrCard", "IsActiveMember", "EstimatedSalary"]
FEATURES = ["CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
            "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]
TARGET = "Exited"
SEED = 42


def gravar(nome, valor):
    (DATA / nome).write_text(json.dumps(valor, indent=2, ensure_ascii=False), encoding="utf-8")


def treinar(csv):
    base = pd.read_csv(csv).dropna(subset=[TARGET]).drop_duplicates()[FEATURES + [TARGET]]
    X, y = base[FEATURES], base[TARGET].astype(int)
    xtr, xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=SEED)
    transformador = ColumnTransformer([
        ("numericas", Pipeline([("imputer", SimpleImputer(strategy="median")),
                               ("scaler", StandardScaler())]), NUM),
        ("categoricas", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("encoder", OneHotEncoder(handle_unknown="ignore"))]), CAT),
    ])
    pipeline = Pipeline([("preprocessamento", transformador), ("modelo",
        MLPClassifier(max_iter=500, early_stopping=True, n_iter_no_change=20, random_state=SEED))])
    busca = GridSearchCV(pipeline, {
        "modelo__hidden_layer_sizes": [(32,), (64,)],
        "modelo__activation": ["relu", "tanh"], "modelo__alpha": [.0001, .01],
    }, scoring="f1", cv=StratifiedKFold(5, shuffle=True, random_state=SEED), error_score="raise")
    with threadpool_limits(limits=1):
        busca.fit(xtr, ytr)
        modelo = busca.best_estimator_
        previsto, prob = modelo.predict(xte), modelo.predict_proba(xte)[:, 1]
    tn, fp, fn, tp = map(int, confusion_matrix(yte, previsto, labels=[0, 1]).ravel())
    metricas = dict(modelo="MLP", versao_sklearn=sklearn.__version__, linhas=int(len(base)),
        treino=len(xtr), teste=len(xte), cv_f1=busca.best_score_, parametros=busca.best_params_,
        acuracia=accuracy_score(yte, previsto), precisao=precision_score(yte, previsto),
        recall=recall_score(yte, previsto), f1=f1_score(yte, previsto),
        auc=roc_auc_score(yte, prob), especificidade=tn/(tn+fp), tn=tn, fp=fp, fn=fn, tp=tp)
    DATA.mkdir(exist_ok=True)
    base.to_csv(DATA / "dataset_legivel.csv", index=False)
    joblib.dump(modelo, DATA / "modelo.joblib", compress=3)
    gravar("metricas.json", metricas)
    amostra = xte.iloc[:5]
    gravar("amostra_conferencia.json", [
        dict(entrada=entrada, transformada=linha, probabilidade=float(p), classe=int(c))
        for entrada, linha, p, c in zip(amostra.to_dict("records"),
            modelo["preprocessamento"].transform(amostra).tolist(), prob[:5], previsto[:5])
    ])
    print(json.dumps(metricas, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="Caminho para o Churn_Modelling.csv original")
    treinar(parser.parse_args().csv)
