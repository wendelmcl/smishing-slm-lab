"""Fase 1: exploracao da SMS Spam Collection."""
import csv

import pandas as pd

ARQUIVO = "data/SMSSpamCollection"

# 1. Ler a base: cada linha tem o rotulo, um TAB e o texto, sem cabecalho.
#    QUOTE_NONE evita que aspas dentro das mensagens confundam a leitura.
df = pd.read_csv(ARQUIVO, sep="\t", header=None, names=["rotulo", "texto"],
                 quoting=csv.QUOTE_NONE, encoding="utf-8")

print("== Tamanho da base ==")
print("Mensagens:", len(df))

# 2. Quantas mensagens de cada classe, em numero e em porcentagem.
print("\n== Mensagens por classe ==")
contagem = df["rotulo"].value_counts()
print(contagem)
print((contagem / len(df) * 100).round(1))

# 3. Duplicatas: textos identicos a uma mensagem que ja apareceu antes.
print("\n== Duplicatas ==")
repetida = df.duplicated(subset="texto")
print("Mensagens repetidas:", repetida.sum())
print(df[repetida]["rotulo"].value_counts())

# 4. Conflitos: o mesmo texto com rotulos diferentes.
rotulos_por_texto = df.groupby("texto")["rotulo"].nunique()
print("Textos com rotulos diferentes (conflitos):", (rotulos_por_texto > 1).sum())

# 5. Tamanho das mensagens, em caracteres, por classe.
print("\n== Tamanho das mensagens (caracteres) ==")
df["tamanho"] = df["texto"].str.len()
print(df.groupby("rotulo")["tamanho"].describe().round(0))

# 6. Dez exemplos de cada classe. A semente fixa (42) garante
#    que voce veja sempre os mesmos exemplos.
print("\n== Exemplos ==")
for rotulo in ["spam", "ham"]:
    print(f"\n--- {rotulo} ---")
    exemplos = df[df["rotulo"] == rotulo]["texto"].sample(10, random_state=42)
    for texto in exemplos:
        print("-", texto)