# smishing-slm-lab
Detecção de SMS de golpe: classificador clássico × SLM com LoRA

## Pergunta do experimento
Um modelo de linguagem pequeno (SLM) ajustado com LoRA detecta SMS de golpe melhor que um classificador clássico e que o mesmo SLM sem ajuste, medido pelo F1 no mesmo conjunto de teste?

## Por que isso importa
- Verificar com o recall se conseguimos impedir que mensagens maliciosas cheguem ao usuário final;
- Medir pela precisão se as mensagens bloqueadas eram mesmo golpes, para que mensagens legítimas não se percam;
- Um modelo pequeno pode rodar no próprio celular, sem enviar as mensagens do usuário para um servidor, o que protege a privacidade.

## Dados
SMS Spam Collection (UCI Machine Learning Repository):
https://archive.ics.uci.edu/dataset/228/sms+spam+collection

Licença: CC BY 4.0. Autores: T. A. Almeida, J. M. Gómez Hidalgo e A. Yamakami,
"Contributions to the Study of SMS Spam Filtering: New Collection and Results" (DocEng 2011).

Os dados não são versionados: baixe o zip da página acima e descompacte em `data/`.

## Plano
- [x] Fase 0: preparar o projeto
- [x] Fase 1: explorar os dados
- [x] Fase 2: dividir em treino, validação e teste
- [x] Fase 3: classificador clássico
- [x] Fase 4: SLM sem treino (BASELINE)
- [x] Fase 5: ajuste fino com LoRA
- [x] Fase 6: comparação e conclusões
- [ ] Fase 7 (bônus): dados sintéticos

## Resultados (conjunto de teste, 774 mensagens, 96 golpes)

| Modelo | Acurácia | Precisão | Recall | F1 | Golpes que escaparam | Alarmes falsos |
| --- | --- | --- | --- | --- | --- | --- |
| Referência boba (sempre ham) | 0,876 | 0 | 0 | 0 | 96 | 0 |
| SLM sem treino | 0,124 | 0,124 | 1,000 | 0,221 | 0 | 678 |
| Classificador clássico (TF-IDF + regressão logística) | 0,964 | 1,000 | 0,708 | 0,829 | 28 | 0 |
| SLM com LoRA (SmolLM2-360M) | 0,991 | 0,978 | 0,948 | 0,963 | 5 | 2 |

Teste de McNemar (com correção de Holm), clássico × SLM com LoRA: os modelos discordaram em 25 mensagens; o SLM com LoRA acertou 23 delas (p = 0,000019).

## Conclusão

Sim. No conjunto de teste, o SLM com LoRA teve F1 de 0,963, contra 0,829 do classificador clássico e 0,221 do mesmo SLM sem ajuste. O teste de McNemar mostra que a diferença em relação ao clássico não é fruto do acaso: nas 25 mensagens em que os dois discordaram, o SLM acertou 23 (p = 0,000019).

O ganho veio do recall: o SLM com LoRA deixou escapar 5 golpes, contra 28 do clássico. Em troca, gerou 2 alarmes falsos, enquanto o clássico não gerou nenhum.

Esse resultado vale para SMS em inglês, coletados no Reino Unido por volta de 2011. Para golpes brasileiros atuais, seria preciso avaliar o modelo com dados novos (veja Limitações).

## Fase 7 (bônus): dados sintéticos

Geramos 500 SMS em inglês com o qwen3:4b (Ollama), em 4 versões de prompt. Um filtro de qualidade removeu 40 deles (espaços reservados como `<name>`, repetições, descrições em vez de mensagens, trechos do prompt e loops), restando 460: 218 golpes e 242 legítimas. Nenhum era cópia exata de uma mensagem real.

| Modelo | Treinado com | Precisão | Recall | F1 | Golpes que escaparam | Alarmes falsos |
| --- | --- | --- | --- | --- | --- | --- |
| SLM com LoRA | 3.611 SMS reais | 0,978 | 0,948 | 0,963 | 5 | 2 |
| SLM SYN | 460 SMS sintéticos | 0,843 | 0,948 | 0,892 | 5 | 17 |
| SLM HYB | 3.611 reais + 460 sintéticos | 0,989 | 0,958 | 0,974 | 4 | 1 |

- **Só com sintéticos, o SLM aprendeu a tarefa**, mas gerou 17 alarmes falsos: nos sintéticos, 47% das mensagens eram golpes, contra 12,5% na base real. A diferença para o classificador clássico não é significativa (McNemar com Holm, p = 0,86); para o SLM treinado com dados reais, é (p = 0,0022).
- **Somar os sintéticos aos reais não trouxe ganho comprovado:** o HYB e o SLM com LoRA tiveram previsões idênticas na validação e discordaram em só 2 mensagens do teste (p = 0,86).
- **Dados reais continuam sendo a melhor fonte.** Os sintéticos são uma alternativa útil quando faltam dados reais, por exemplo para golpes brasileiros, desde que passem por um filtro de qualidade e tenham uma proporção de classes parecida com a do mundo real.

## Viés de posição

O modelo sem o treinamento está classificando as mensagens de acordo com a palavra que veio por último na instrução e não no conteúdo do SMS. Ele não aprendeu o que é um golpe, apenas segue o padrão da pergunta.

Testamos duas instruções na validação, mudando só a ordem das opções:

| Instrução termina com | Recall | Precisão |
| --- | --- | --- |
| "spam or ham" | 0,031 | 0,086 |
| "ham or spam" | 1,000 | 0,125 |

Com a mesma mensagem, a resposta muda conforme a última opção da instrução.

## Limitações

| Aspecto | Na base (Reino Unido, 2011) | No Brasil hoje |
| --- | --- | --- |
| Idioma | Inglês: FREE, WIN, txt, claim | Português: Pix, encomenda, regularize |
| Época | Serviços pagos por SMS, com números para ligar | Links para sites falsos, golpes bancários |
| Lugar | Libras (£), números britânicos (09…) | Reais, bancos e empresas brasileiras |

Por causa dessa mudança de distribuição, é muito provável que o modelo classifique golpes brasileiros atuais como "legítimos", deixando-os passar: o recall cairia bastante. Nosso conjunto de teste não mostra esse problema porque vem da mesma base do treino (Reino Unido, 2011) e não contém nenhum golpe brasileiro.

**Artefato `&lt;#&gt;`:** esse código aparece em 240 mensagens legítimas e em nenhum golpe. O classificador clássico aprendeu a usá-lo como pista de mensagem legítima (as palavras "gt" e "lt" estão entre as mais fortes para ham). É um atalho que só existe nesta base e não ajudaria a classificar mensagens reais.

## Como reproduzir

Requisitos: Mac com Apple Silicon (o MLX-LM só roda nele) e Python 3. Antes, baixe e descompacte os dados em `data/` (veja Dados).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas scikit-learn scipy mlx-lm
python scripts/01_explorar.py
python scripts/02_dividir.py
python scripts/03_classico.py
python scripts/04_slm.py --conjunto teste --nome ordem_invertida
python scripts/05_preparar_sft.py
python -m mlx_lm lora --config config/lora.yaml
python scripts/04_slm.py --conjunto teste --adaptador adapters/lora --nome lora
python scripts/06_comparar.py
```