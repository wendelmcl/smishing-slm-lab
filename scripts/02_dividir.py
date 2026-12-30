"""Fase 2: remover duplicatas e dividir em treino, validacao e teste."""
import csv
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ARQUIVO = "data/SMSSpamCollection"
SAIDA = Path("data/splits")
SEMENTE = 42

df = pd.read_csv(ARQUIVO, sep="\t", header=None, names=["rotulo", "texto"],
                 quoting=csv.QUOTE_NONE, encoding="utf-8")
print("Mensagens na base:", len(df))

# 1. Chave de comparacao: minusculas e espacos simples.
#    Assim "WIN now" e "win  now" contam como a mesma mensagem.
df["chave"] = df["texto"].str.lower().str.split().str.join(" ")

# 2. Remover duplicatas ANTES de dividir (fica a primeira ocorrencia).
exatas = df.duplicated(subset="texto").sum()
df = df.drop_duplicates(subset="chave").reset_index(drop=True)
print("Duplicatas exatas:", exatas)
print("Mensagens unicas (apos normalizar):", len(df))

# 3. Separar 70% para treino e 30% para o resto, mantendo a proporcao das classes.
treino, resto = train_test_split(df, test_size=0.30, stratify=df["rotulo"],
                                 random_state=SEMENTE)

# 4. Dividir o resto ao meio: 15% validacao e 15% teste.
validacao, teste = train_test_split(resto, test_size=0.50,
                                    stratify=resto["rotulo"],
                                    random_state=SEMENTE)
conjuntos = {"treino": treino, "validacao": validacao, "teste": teste}

# 5. Verificar: nenhuma mensagem pode estar em dois conjuntos.
chaves = {nome: set(c["chave"]) for nome, c in conjuntos.items()}
assert not chaves["treino"] & chaves["validacao"], "vazamento treino/validacao"
assert not chaves["treino"] & chaves["teste"], "vazamento treino/teste"
assert not chaves["validacao"] & chaves["teste"], "vazamento validacao/teste"
print("Verificacao de vazamento: OK")

# 6. Salvar os conjuntos e um resumo com contagens e SHA-256.
SAIDA.mkdir(parents=True, exist_ok=True)
resumo = {"semente": SEMENTE, "conjuntos": {}}
print("\n== Conjuntos ==")
for nome, c in conjuntos.items():
    caminho = SAIDA / f"{nome}.csv"
    c[["rotulo", "texto"]].to_csv(caminho, index=False)
    sha = hashlib.sha256(caminho.read_bytes()).hexdigest()
    spam = int((c["rotulo"] == "spam").sum())
    resumo["conjuntos"][nome] = {"mensagens": len(c), "spam": spam,
                                 "ham": len(c) - spam, "sha256": sha}
    print(f"{nome:10s} {len(c):5d} mensagens | spam: {spam:4d} ({spam / len(c):.1%})")

Path("results").mkdir(exist_ok=True)
with open("results/02_resumo_divisao.json", "w", encoding="utf-8") as f:
    json.dump(resumo, f, indent=2, ensure_ascii=False)
print("\nResumo salvo em results/02_resumo_divisao.json")