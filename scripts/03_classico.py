"""Fase 3: classificador classico (TF-IDF + regressao logistica)."""
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

SPLITS = Path("data/splits")
treino = pd.read_csv(SPLITS / "treino.csv")
validacao = pd.read_csv(SPLITS / "validacao.csv")
teste = pd.read_csv(SPLITS / "teste.csv")


def avaliar(nome, verdade, previsto):
    """Mostra as metricas do spam e a matriz de confusao."""
    print(f"\n== {nome} ==")
    print(f"Acuracia : {accuracy_score(verdade, previsto):.3f}")
    print(f"Precisao : {precision_score(verdade, previsto, pos_label='spam', zero_division=0):.3f}")
    print(f"Recall   : {recall_score(verdade, previsto, pos_label='spam'):.3f}")
    print(f"F1       : {f1_score(verdade, previsto, pos_label='spam', zero_division=0):.3f}")
    vn, fp, fn, vp = confusion_matrix(verdade, previsto, labels=["ham", "spam"]).ravel()
    print(f"Golpes detectados : {vp} | golpes que escaparam: {fn}")
    print(f"Legitimas corretas: {vn} | alarmes falsos: {fp}")


# 1. Referencia boba: responde sempre a classe mais comum (ham).
bobo = DummyClassifier(strategy="most_frequent")
bobo.fit(treino["texto"], treino["rotulo"])
avaliar("Referencia boba (sempre ham) - validacao", validacao["rotulo"],
        bobo.predict(validacao["texto"]))

# 2. Transformar texto em numeros: cada palavra vira uma coluna, com peso TF-IDF.
#    O vetorizador aprende o vocabulario SO com o treino.
vetorizador = TfidfVectorizer()
X_treino = vetorizador.fit_transform(treino["texto"])
X_validacao = vetorizador.transform(validacao["texto"])
X_teste = vetorizador.transform(teste["texto"])
print("\nTamanho do vocabulario:", len(vetorizador.vocabulary_))

# 3. Treinar a regressao logistica.
modelo = LogisticRegression(max_iter=1000)
modelo.fit(X_treino, treino["rotulo"])

# 4. Avaliar na validacao (pode ser usada quantas vezes quiser).
avaliar("Regressao logistica - validacao", validacao["rotulo"],
        modelo.predict(X_validacao))

# 5. Avaliar no teste: a prova final, uma vez so.
previsto_teste = modelo.predict(X_teste)
avaliar("Regressao logistica - TESTE", teste["rotulo"], previsto_teste)

# 6. Olhar por dentro: as palavras com mais peso para cada classe.
palavras = vetorizador.get_feature_names_out()
pesos = modelo.coef_[0]  # positivo puxa para spam, negativo puxa para ham
ordem = pesos.argsort()
print("\n== Palavras que mais indicam SPAM ==")
print(", ".join(palavras[i] for i in ordem[::-1][:15]))
print("\n== Palavras que mais indicam HAM ==")
print(", ".join(palavras[i] for i in ordem[:15]))

# 7. Ler alguns erros do teste.
erros = teste.assign(previsto=previsto_teste)
escaparam = erros[(erros["rotulo"] == "spam") & (erros["previsto"] == "ham")]
alarmes = erros[(erros["rotulo"] == "ham") & (erros["previsto"] == "spam")]
print("\n== Golpes que escaparam (ate 5) ==")
for texto in escaparam["texto"].head(5):
    print("-", texto)
print("\n== Alarmes falsos (ate 5) ==")
for texto in alarmes["texto"].head(5):
    print("-", texto)

# 8. Guardar as previsoes do teste (sem o texto) para a Fase 6.
Path("results").mkdir(exist_ok=True)
pd.DataFrame({"linha": range(len(teste)), "rotulo": teste["rotulo"],
              "previsto": previsto_teste}).to_csv(
    "results/03_previsoes_teste_classico.csv", index=False)
print("\nPrevisoes do teste salvas em results/03_previsoes_teste_classico.csv")