# Few-shot e aprendizado contínuo para objetos "abstratos" — revisão para o the host app

Data: 2026-11-27. Escopo: classificação, detecção e segmentação com poucas dezenas de imagens rotuladas, generalização para um conjunto maior e melhoria contínua com novos rótulos.

Convenção deste documento:
- **[Fato]** = dado publicado em paper, repositório ou licença (com link).
- **[Estimativa]** = julgamento meu, baseado em prática; não é resultado medido.
- Os números vêm de papers dos próprios autores (benchmarks públicos). Não são evidência de desempenho nos dados do usuário; é preciso validar em um conjunto de teste próprio.
- Licenças: resumo técnico, não parecer jurídico. Para uso comercial, revisar com o jurídico.

---

## 0. Resposta curta

Sim, existe — mas não como "um modelo" único. O que funciona hoje, de forma comprovada, é uma **combinação**:

1. **Backbone de fundação congelado** (DINOv2/DINOv3, SigLIP/CLIP) gerando *embeddings*;
2. **cabeça leve ou memória de protótipos/k-NN** treinada com as poucas dezenas de exemplos (segundos, CPU serve);
3. **pré-anotação por *visual prompt*** (exemplos visuais, não texto) para detecção/segmentação — SAM 3, SAM 2, OWLv2 image-conditioned, YOLOE;
4. **fine-tuning periódico com *replay*** + **active learning** (incerteza + diversidade) para ir melhorando.

O "aprendizado contínuo" que funciona na prática é **memória que cresce + re-treino periódico**, não um modelo que se atualiza sozinho a cada imagem sem esquecer nada (isso ainda é majoritariamente pesquisa).

Limite honesto mais importante: em conceitos realmente fora do domínio (defeitos industriais, achados médicos, fronteiras mal definidas), **o desempenho few-shot cai muito**. Ex.: no benchmark CD-FSOD, o detector DE-ViT tem 34,0 nAP em COCO 10-shot, mas média de apenas 5,9 mAP nos domínios-alvo, e em NEU-DET (defeitos em aço) mesmo o melhor método do paper fica em 12,8 mAP com 10 exemplos [Fato, [CD-FSOD, arXiv 2402.03094](https://arxiv.org/abs/2402.03094)]. Poucas dezenas de imagens dão um **bom ponto de partida para pré-anotação**, não um modelo final.

---

## 1. Few-shot / low-data por tarefa

### 1.1 Classificação

| Abordagem | Como funciona | Imagens necessárias (prática) | Abstratos / fora do domínio |
|---|---|---|---|
| Linear probe / logistic regression em DINOv2/DINOv3 | *Embedding* congelado + classificador linear | 5–30 por classe para começar; melhora até centenas [Estimativa] | Bom para texturas/padrões; DINO captura bem estrutura local. Domínios muito distantes (raio-X, microscopia) ganham mais com fine-tuning [Estimativa] |
| k-NN / protótipos (média por classe, *prototypical networks* sem meta-treino) | Classe = média dos *embeddings*; nova classe = novo protótipo | 1–20 por classe [Estimativa] | Igual ao acima; não exige treino nenhum |
| CLIP/SigLIP zero-shot por texto | Compara imagem com frase | 0 | **Fraco** para conceitos sem nome comum ("risco tipo B", "opacidade difusa"). Usar a imagem, não o texto [Estimativa, consistente com T-Rex2: *visual prompts* "excel in rare objects... not easily described through language", [arXiv 2403.14610](https://arxiv.org/abs/2403.14610)] |
| Fine-tuning (timm) com *augmentation* forte | Ajusta todo o backbone | ≥ 50–100 por classe para superar consistentemente o linear probe [Estimativa] | Melhor teto em domínio distante, mas maior risco de overfitting com dezenas de imagens |

Fatos de suporte:
- DINOv3: Meta afirma que "poucas anotações e um modelo linear" bastam para predições densas robustas, sem fine-tuning do backbone [Fato, [blog Meta](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/), [paper 2508.10104](https://arxiv.org/abs/2508.10104)].
- SimpleCIL (protótipo = média do *embedding* de um modelo pré-treinado congelado) supera métodos de class-incremental learning do estado da arte sem treinar no dado de destino [Fato, [Zhou et al., arXiv 2303.07338](https://arxiv.org/abs/2303.07338)]. Isso mostra que o *embedding* forte é o que mais importa.

### 1.2 Detecção

| Modelo | Prompt visual? | Números publicados | Licença / disponibilidade |
|---|---|---|---|
| **SAM 3** (Meta, nov/2025) | Sim: texto curto e/ou *exemplars* (caixas positivas/negativas) | ODinW13: 61,0 AP zero-shot, **71,8 AP 10-shot**; RF100-VL: 15,2 → **36,5 AP 10-shot** (gDINO-T 33,7). Com 1 *exemplar*, +10 a +20 AP sobre T-Rex2 em COCO/LVIS/ODinW [Fato, [arXiv 2511.16719](https://arxiv.org/abs/2511.16719)] | "SAM License" da Meta (pesos abertos, acesso *gated* no HF, proíbe uso militar/ITAR; texto não fala explicitamente de uso comercial) [Fato, [LICENSE](https://github.com/facebookresearch/sam3)]; ~0,9 B parâmetros, precisa de GPU [Fato, [HF](https://huggingface.co/facebook/sam3)] |
| **OWLv2** (image-conditioned) | Sim: caixa de uma imagem como *query* | Forte em LVIS rare zero-shot por texto; *one-shot* image-conditioned funciona, mas é sensível ao recorte de exemplo [Estimativa] | Apache-2.0, no `transformers` ([HF docs](https://huggingface.co/docs/transformers/model_doc/owlv2)) |
| **YOLOE** (THU-MIG, 2025) | Sim (SAVPE) + texto + *prompt-free* | LVIS minival: v8-L 35,9 AP (texto) / 34,2 AP (visual); v8-S 26,2 AP visual; *prompt-free* v8-S 95,8 FPS em T4 [Fato, [repo](https://github.com/THU-MIG/yoloe), [arXiv 2503.07465](https://arxiv.org/abs/2503.07465)] | **AGPL-3.0** (base Ultralytics). Atenção: model card HF diz MIT — conflito; tratar como AGPL [Fato, repo] |
| **T-Rex2 / DINO-X / Grounding DINO 1.5–1.6** (IDEA) | Sim (T-Rex2, DINO-X) | DINO-X Pro: 63,3 AP LVIS-minival rare [Fato, [arXiv 2411.14347](https://arxiv.org/abs/2411.14347)] | **Somente API em nuvem** (SDK `dds-cloudapi-sdk`) [Fato, [repo API](https://github.com/IDEA-Research/DINO-X-API)]. Não serve para ferramenta local; também envia dados a terceiros |
| Grounding DINO (original) | Só texto | — | Apache-2.0; texto falha em conceito abstrato [Estimativa] |
| **DE-ViT** (few-shot com DINOv2) | Sim (protótipos de exemplos) | COCO 10-shot: 34,0 nAP (ViT-L) — ~15 nAP acima do SOTA anterior; **mas** 5,9 mAP médio em CD-FSOD sem fine-tuning, 25,2 com fine-tuning [Fato, [arXiv 2309.12969](https://arxiv.org/abs/2309.12969), [CD-FSOD](https://arxiv.org/abs/2402.03094)] | Código de pesquisa |
| Fine-tuning YOLO / RT-DETR em poucas imagens | — | Funciona a partir de ~50–200 instâncias por classe [Estimativa] | Ultralytics = AGPL; RT-DETR/RF-DETR têm opções Apache [verificar por versão] |

Lição dos números: **o salto de zero-shot para 10-shot com fine-tuning é grande** (RF100-VL 15 → 36 AP no SAM 3; CD-FSOD 5,9 → 25,2 no DE-ViT). Ou seja: *visual prompt* sozinho ajuda, mas **fine-tuning leve com as dezenas de exemplos é o que dá o ganho real** em domínio fora do comum.

### 1.3 Segmentação

| Abordagem | Números | Observações |
|---|---|---|
| **SAM 2 / SAM 2.1** com pontos/caixas | Referência em segmentação interativa (imagem e vídeo) | Apache-2.0 [Fato, [repo](https://github.com/facebookresearch/sam2)]. Não "entende" a classe: segmenta o que for clicado. Ótimo para acelerar anotação manual |
| **SAM 3** (*concept prompts* com *exemplars*) | LVIS mask AP zero-shot ~48,5–48,8 (paper cita os dois valores) [Fato, [arXiv 2511.16719](https://arxiv.org/abs/2511.16719)] | Segmenta **todas** as instâncias de um conceito a partir de exemplos; é o mais próximo do pedido da usuária. Texto só aceita *noun phrases* simples |
| **Matcher** (DINOv2 + SAM, *one-shot*, sem treino) | COCO-20i 52,7 mIoU 1-shot; supera PerSAM em +29,2 mIoU [Fato, [ICLR 2024, arXiv 2305.13310](https://arxiv.org/abs/2305.13310)] | Código de pesquisa; lento (muitas chamadas ao SAM) |
| **PerSAM / PerSAM-F** | Bem abaixo do Matcher | Bom para "este objeto específico", fraco para categorias variadas [Estimativa] |
| **SegGPT / in-context** | Útil em demos | Superado por SAM 3 em conceito por exemplo [Estimativa] |
| Linear probe denso em patches DINOv2/v3 | Meta reporta segmentação forte com cabeça linear [Fato, DINOv3] | Barato, ótimo para **texturas/regiões amorfas** (manchas, corrosão) onde "instância" não faz sentido [Estimativa] |
| **Anomalia (defeitos)**: PatchCore, WinCLIP, AnomalyCLIP, AnomalyDINO | MVTec AD: PatchCore ~99,6 I-AUROC com todas as imagens normais [Fato, [Roth et al., CVPR 2022](https://arxiv.org/abs/2106.08265)]; **1-shot**: AnomalyDINO 96,6 vs 93,1 do WinCLIP+ [Fato, [arXiv 2405.14529](https://arxiv.org/abs/2405.14529)] | Treina **só com imagens normais**, sem rotular defeitos. Sem treino (memória de patches + k-NN). Implementados no **Anomalib** (Apache-2.0) [Fato, [repo](https://github.com/open-edge-platform/anomalib)] |

Para defeitos, a anomalia é a abordagem **mais comprovada**: dezenas de imagens "boas" bastam para localizar o que foge do padrão. A limitação é que ela diz "anômalo", não *qual* defeito — combinar com classificador de protótipos sobre a região detectada [Estimativa].

---

## 2. Aprendizado contínuo / incremental

### 2.1 Opções realistas (do mais prático ao mais pesquisa)

| Opção | O que é | Esquecimento (*catastrophic forgetting*) | Maturidade |
|---|---|---|---|
| **Memória de protótipos / k-NN que cresce** | Backbone congelado; cada novo rótulo vira *embedding* na memória; nova classe = novo protótipo | **Não há**: o backbone não muda | **Prática**. SimpleCIL e RanPAC mostram que isso compete com o SOTA de CIL [Fato, [2303.07338](https://arxiv.org/abs/2303.07338), [RanPAC 2307.02251](https://arxiv.org/abs/2307.02251)] |
| Cabeça leve re-treinada (logistic regression / MLP) sobre *embeddings* | Re-treina só a cabeça em todos os dados acumulados, em segundos | Não há, porque re-treina com tudo | **Prática** |
| **Fine-tuning periódico com *replay*** | A cada N novos rótulos, fine-tune do modelo completo com dados novos + amostra dos antigos (ou todos) | Controlado pelo *replay*; exige conjunto de validação fixo para detectar regressão | **Prática** — é o que a indústria faz (versões de modelo) |
| **Active learning** (incerteza + diversidade, ex.: entropia, margem, *core-set* / k-center em *embeddings*) | Escolhe o que rotular a seguir | — | **Prática**; o the host app já tem |
| Métodos class-incremental "puros" (EWC, LwF, iCaRL, prompts tipo L2P/CODA-Prompt) | Atualizam o modelo sem acesso aos dados antigos | É exatamente o que tentam reduzir; ainda perdem para *replay* quando se pode guardar dados | **Pesquisa**. Só fazem sentido se não se puder guardar dados antigos — não é o caso de uma ferramenta local [Estimativa] |
| Atualização online, imagem a imagem, do backbone | — | Alto risco | **Pesquisa** |

### 2.2 Conclusão sobre "ir aprendendo"
Num produto local que **guarda todos os dados rotulados**, o problema de esquecimento praticamente desaparece: basta re-treinar com tudo (ou com *replay*) e versionar. O desafio real é **custo de re-treino** e **detectar regressão**, não o esquecimento em si [Estimativa].

---

## 3. Recomendação para o the host app

### 3.1 Pipeline

```
Imagens  ──►  Embeddings congelados (DINOv2/DINOv3 ou SigLIP) ── armazenados por amostra (FiftyOne)
                    │
                    ├─► Classificação: protótipos/k-NN + logistic regression (CPU, segundos)
                    ├─► Defeitos: memória de patches (PatchCore/AnomalyDINO via Anomalib) a partir de imagens "boas"
                    ├─► Active learning: incerteza (margem/entropia) + diversidade (k-center nos embeddings)
                    │
Rótulos iniciais (dezenas) ─► Pré-anotação por exemplos visuais:
                    ├─► Detecção/segmentação: SAM 3 com exemplars (GPU)  |  fallback: OWLv2 image-conditioned
                    └─► Refinamento de máscara: SAM 2.1 (pontos/caixa) na anotação no CVAT
                    │
Usuário corrige no CVAT ─► novos rótulos ─► memória cresce na hora (sem treino)
                    └─► a cada N rótulos: fine-tuning periódico (timm / YOLO / smp) com todos os dados,
                        validação fixa, versão nova só se não regredir
```

### 3.2 Os 2–3 modelos para integrar primeiro

| Prioridade | Componente | Esforço | Hardware | Licença |
|---|---|---|---|---|
| 1 | **Embeddings DINOv2 (ou DINOv3) + protótipos/k-NN + logistic regression**, com a memória crescendo a cada rótulo; reaproveita os *embeddings* para a diversidade do active learning | **S** | CPU funciona (ViT-S/B); GPU acelera a extração | DINOv2: Apache-2.0. DINOv3: licença própria da Meta (sem royalties; proíbe uso militar/ITAR; redistribuição só com o texto do acordo) [Fato, [LICENSE DINOv3](https://github.com/facebookresearch/dinov3)] — **começar com DINOv2** pela licença mais simples |
| 2 | **SAM 3 com *exemplars*** para pré-anotação de detecção + segmentação "todas as instâncias deste conceito" (fallback CPU/licença: **OWLv2** image-conditioned, Apache-2.0) | **M** | GPU com memória de faixa ≥ 8–16 GB recomendada [Estimativa]; em CPU é lento demais para uso interativo [Estimativa] | SAM License (gated; revisar uso comercial com jurídico) |
| 3 | **Anomalib (PatchCore / AnomalyDINO)** para defeitos e achados "fora do padrão" a partir de poucas imagens normais | **S–M** | CPU funciona para dezenas/centenas de imagens; GPU para escala | Apache-2.0 |

Já existentes no the host app e que fecham o ciclo: fine-tuning periódico (torchvision/timm/smp/YOLO) com *replay* total + active learning. **Atenção à licença do YOLO (Ultralytics, AGPL-3.0)** e do YOLOE (AGPL-3.0): se a ferramenta for distribuída ou exposta em rede, o código todo precisa ser AGPL ou é preciso licença comercial.

Evitar para uso local: **T-Rex2, DINO-X, Grounding DINO 1.5/1.6** (somente API em nuvem — dados saem da máquina, custo por chamada, dependência externa).

### 3.3 Expectativa realista [Estimativa]
- Classificação de padrões/texturas com 20–50 imagens por classe e DINOv2: geralmente útil já na primeira rodada; o active learning deve priorizar as classes confusas.
- Detecção de defeitos com 10–30 exemplos: pré-anotação aproveitável, mas com muitos falsos positivos/negativos; fine-tuning a partir de ~100–300 instâncias corrigidas.
- Conceitos com fronteira mal definida (manchas, opacidades): preferir segmentação semântica (cabeça densa em patches DINO ou smp) ou anomalia, não detecção por caixas.
- Sempre medir em um conjunto de validação próprio e fixo; os números de benchmark acima não se transferem automaticamente.

---

## 4. Hype vs. comprovado

| Afirmação | Veredito | Evidência |
|---|---|---|
| "Embeddings de fundação + cabeça linear/protótipo funcionam com poucos rótulos" | **Comprovado** | DINOv3 paper; SimpleCIL/RanPAC em CIL |
| "Anomalia com poucas imagens normais localiza defeitos" | **Comprovado** (em MVTec/VisA) | PatchCore 99,6 I-AUROC full-shot; AnomalyDINO 96,6 1-shot |
| "Visual exemplars superam texto para conceitos raros" | **Comprovado** | T-Rex2; SAM 3 (+10 a +20 AP com 1 *exemplar* sobre T-Rex2) |
| "Fine-tuning com 10 exemplos dá grande ganho sobre zero-shot" | **Comprovado** | SAM 3 RF100-VL 15,2 → 36,5 AP; DE-ViT CD-FSOD 5,9 → 25,2 |
| "Detector open-vocabulary detecta qualquer coisa só com texto" | **Hype** para conceitos abstratos | CD-FSOD: Detic 2,2 mAP médio fora do domínio |
| "Few-shot em COCO = few-shot no meu domínio" | **Hype** | DE-ViT 34,0 nAP COCO vs 5,9 mAP CD-FSOD; NEU-DET (defeitos) ≤ 12,8 mAP 10-shot |
| "Aprendizado contínuo sem esquecimento, online, sem guardar dados" | **Pesquisa** | Métodos CIL puros ainda perdem para *replay*; em ferramenta local não há motivo para não guardar dados [Estimativa] |
| "Um único modelo resolve classificação, detecção e segmentação few-shot em qualquer domínio" | **Hype** | Nenhum benchmark sustenta; SAM 3 é o mais próximo, mas com RF100-VL 36,5 AP em 10-shot ainda longe de "resolvido" |

---

## Fontes principais
- SAM 3 — [arXiv 2511.16719](https://arxiv.org/abs/2511.16719), [repo](https://github.com/facebookresearch/sam3), [HF](https://huggingface.co/facebook/sam3)
- SAM 2 — [repo](https://github.com/facebookresearch/sam2)
- DINOv3 — [arXiv 2508.10104](https://arxiv.org/abs/2508.10104), [blog](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/), [licença](https://ai.meta.com/resources/models-and-libraries/dinov3-license)
- YOLOE — [arXiv 2503.07465](https://arxiv.org/abs/2503.07465), [repo](https://github.com/THU-MIG/yoloe)
- T-Rex2 — [arXiv 2403.14610](https://arxiv.org/abs/2403.14610); DINO-X — [arXiv 2411.14347](https://arxiv.org/abs/2411.14347), [API](https://github.com/IDEA-Research/DINO-X-API)
- OWLv2 — [transformers docs](https://huggingface.co/docs/transformers/model_doc/owlv2)
- DE-ViT — [arXiv 2309.12969](https://arxiv.org/abs/2309.12969); CD-FSOD — [arXiv 2402.03094](https://arxiv.org/abs/2402.03094)
- Matcher — [arXiv 2305.13310](https://arxiv.org/abs/2305.13310)
- PatchCore — [arXiv 2106.08265](https://arxiv.org/abs/2106.08265); AnomalyDINO — [arXiv 2405.14529](https://arxiv.org/abs/2405.14529); Anomalib — [repo](https://github.com/open-edge-platform/anomalib)
- SimpleCIL/Aper — [arXiv 2303.07338](https://arxiv.org/abs/2303.07338); RanPAC — [arXiv 2307.02251](https://arxiv.org/abs/2307.02251)

Observações de verificação: alguns números foram lidos de resumos/HTML dos papers; WinCLIP/PatchCore few-shot variam entre papers conforme o protocolo; o número de LVIS mask AP do SAM 3 aparece como 48,5 e 48,8 no mesmo paper. Conferir nas tabelas originais antes de citar em documento oficial. As licenças da Meta (SAM 3, DINOv3) e AGPL precisam de leitura do jurídico para uso comercial.
