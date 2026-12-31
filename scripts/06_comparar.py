"""Fase 6: comparacao final no teste com o teste de McNemar."""
from itertools import combinations

import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

ARQUIVOS = {
    "SLM sem treino": "results/04_previsoes_teste_slm_ordem_invertida.csv",
    "Classico": "results/03_previsoes_teste_classico.csv",
    "SLM com LoRA": "results/04_previsoes_teste_slm_lora.csv",
    "SLM SYN": "results/04_previsoes_teste_slm_syn.csv",
    "SLM HYB": "results/04_previsoes_teste_slm_hyb.csv",
}
modelos = {nome: pd.read_csv(caminho) for nome, caminho in ARQUIVOS.items()}

# 1. Conferir que todos foram avaliados nas mesmas mensagens, na mesma ordem.
verdade = modelos["Classico"]["rotulo"]
for nome, df in modelos.items():
    assert df["rotulo"].equals(verdade), f"{nome}: rotulos diferentes do teste"
print(f"Conferencia: os {len(modelos)} modelos foram avaliados nas mesmas", len(verdade), "mensagens")

# 2. Tabela final de metricas.
print("\n== Metricas no teste (classe positiva: spam) ==")
print(f"{'Modelo':16s} {'Acuracia':>9s} {'Precisao':>9s} {'Recall':>7s} {'F1':>6s}")
for nome, df in modelos.items():
    p = df["previsto"]
    print(f"{nome:16s} {accuracy_score(verdade, p):9.3f} "
          f"{precision_score(verdade, p, pos_label='spam', zero_division=0):9.3f} "
          f"{recall_score(verdade, p, pos_label='spam'):7.3f} "
          f"{f1_score(verdade, p, pos_label='spam', zero_division=0):6.3f}")

# 3. McNemar exato: olha so as mensagens em que os dois modelos discordam.
#    b = so A acertou; c = so B acertou.
#    Se os dois fossem igualmente bons, b e c seriam parecidos (meio a meio).
resultados = []
for a, b_nome in combinations(modelos, 2):
    acerto_a = modelos[a]["previsto"] == verdade
    acerto_b = modelos[b_nome]["previsto"] == verdade
    b = int((acerto_a & ~acerto_b).sum())
    c = int((~acerto_a & acerto_b).sum())
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c > 0 else 1.0
    resultados.append([a, b_nome, b, c, p])

# 4. Correcao de Holm: com 3 comparacoes, a chance de um "falso achado" aumenta.
#    Holm ajusta os valores-p para compensar.
resultados.sort(key=lambda r: r[4])
m = len(resultados)
maior = 0.0
for i, r in enumerate(resultados):
    maior = max(maior, min(1.0, (m - i) * r[4]))
    r.append(maior)

print("\n== Teste de McNemar (pares de modelos) ==")
for a, b_nome, b, c, p, p_holm in resultados:
    conclusao = "diferenca REAL" if p_holm < 0.05 else "pode ser sorte"
    print(f"{a} x {b_nome}: so {a} acertou = {b} | so {b_nome} acertou = {c} | "
          f"p (Holm) = {p_holm:.2g} -> {conclusao}")

# 5. Golpes que um modelo pegou e o outro deixou escapar.
textos = pd.read_csv("data/splits/teste.csv")["texto"]
classico = modelos["Classico"]["previsto"]
lora = modelos["SLM com LoRA"]["previsto"]
so_lora = (verdade == "spam") & (lora == "spam") & (classico == "ham")
so_classico = (verdade == "spam") & (classico == "spam") & (lora == "ham")
print(f"\n== Golpes pegos so pelo SLM com LoRA ({so_lora.sum()}), ate 5 ==")
for t in textos[so_lora].head(5):
    print("-", t)
print(f"\n== Golpes pegos so pelo Classico ({so_classico.sum()}) ==")
for t in textos[so_classico]:
    print("-", t)