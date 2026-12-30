"""Fase 4: SLM classificando SMS (sem treino ou com adaptador LoRA)."""
import argparse
import time
from pathlib import Path

import pandas as pd
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

MODELO = "HuggingFaceTB/SmolLM2-360M-Instruct"
INSTRUCAO = ("You are an SMS spam filter. Classify the message as spam or ham "
             "(ham means a legitimate message). Answer with one word: ham or spam.")

parser = argparse.ArgumentParser()
parser.add_argument("--conjunto", choices=["validacao", "teste"], required=True)
parser.add_argument("--adaptador", default=None, help="pasta do adaptador LoRA (Fase 5)")
parser.add_argument("--nome", default="baseline", help="nome usado no arquivo de saida")
args = parser.parse_args()

dados = pd.read_csv(Path("data/splits") / f"{args.conjunto}.csv")

# 1. Carregar o modelo (e o adaptador, se houver).
#    Temperatura 0: o modelo da sempre a resposta mais provavel (reprodutivel).
model, tokenizer = load(MODELO, adapter_path=args.adaptador)
sampler = make_sampler(temp=0.0)


def classificar(texto):
    """Pergunta ao SLM e devolve 'spam', 'ham' ou 'invalida'."""
    mensagens = [{"role": "system", "content": INSTRUCAO},
                 {"role": "user", "content": f"Message: {texto}"}]
    prompt = tokenizer.apply_chat_template(mensagens, tokenize=False,
                                           add_generation_prompt=True)
    resposta = generate(model, tokenizer, prompt=prompt, max_tokens=5,
                        sampler=sampler, verbose=False).lower()
    # Vale a palavra que aparecer primeiro na resposta.
    pos_spam, pos_ham = resposta.find("spam"), resposta.find("ham")
    if pos_spam == -1 and pos_ham == -1:
        return "invalida"
    if pos_ham == -1 or (pos_spam != -1 and pos_spam < pos_ham):
        return "spam"
    return "ham"


# 2. Classificar todas as mensagens, mostrando o progresso.
inicio = time.time()
respostas = []
for i, texto in enumerate(dados["texto"], start=1):
    respostas.append(classificar(texto))
    if i % 100 == 0:
        print(f"{i}/{len(dados)} mensagens ({time.time() - inicio:.0f} s)")
print(f"Tempo total: {time.time() - inicio:.0f} s")

# 3. Respostas invalidas contam como 'ham': o filtro nao bloqueia o que nao entendeu.
invalidas = respostas.count("invalida")
previsto = ["ham" if r == "invalida" else r for r in respostas]
print(f"Respostas invalidas: {invalidas} de {len(dados)}")

# 4. Metricas do spam (as mesmas da Fase 3).
verdade = dados["rotulo"]
print(f"\n== SLM {args.nome} - {args.conjunto} ==")
print(f"Acuracia : {accuracy_score(verdade, previsto):.3f}")
print(f"Precisao : {precision_score(verdade, previsto, pos_label='spam', zero_division=0):.3f}")
print(f"Recall   : {recall_score(verdade, previsto, pos_label='spam'):.3f}")
print(f"F1       : {f1_score(verdade, previsto, pos_label='spam', zero_division=0):.3f}")
vn, fp, fn, vp = confusion_matrix(verdade, previsto, labels=["ham", "spam"]).ravel()
print(f"Golpes detectados : {vp} | golpes que escaparam: {fn}")
print(f"Legitimas corretas: {vn} | alarmes falsos: {fp}")

# 5. Guardar as previsoes (sem o texto) para a Fase 6.
Path("results").mkdir(exist_ok=True)
saida = f"results/04_previsoes_{args.conjunto}_slm_{args.nome}.csv"
pd.DataFrame({"linha": range(len(dados)), "rotulo": verdade,
              "previsto": previsto, "resposta": respostas}).to_csv(saida, index=False)
print(f"\nPrevisoes salvas em {saida}")