# Few-shot e aprendizado contínuo no ActiveLabel — plano de integração

Data: 2026-11-27. Continuação da issue #729 (`fewshot-continual.md`).

> **Conteúdo produzido com apoio de IA. Precisa de revisão humana** antes de virar decisão, issue oficial ou documentação. Os números de benchmark são dos papers dos autores e não indicam desempenho nos dados da usuária. As notas de licença são um resumo técnico, não um parecer jurídico.

**Convenções**
- **[Fato]**: lido no paper, no repositório, na licença ou no código do ActiveLabel. Vem com link ou com caminho e linha.
- **[Estimativa]**: julgamento da equipe, não medido.
- **[Verificar]**: depende de uma versão upstream ou de um texto que ninguém leu inteiro.

**Como o plano foi feito**
- **Equipe (3 especialistas):** CV research scientist (Opus), ML platform/MLOps (Sonnet) e product/UX (Sonnet).
- **Rodada 1:** propostas independentes.
- **Rodada 2:** crítica cruzada: research → MLOps, UX → research + MLOps, MLOps → UX + research.
- **Decisão final:** do líder técnico.
- **Arquivos de trabalho**, na mesma pasta: `r1-research.md`, `r1-mlops.md`, `r1-ux.md`, `r2-research-critique.md` e `r2-mlops-critique.md`.
- **Restrições:** leitura apenas (nada foi instalado, baixado ou postado). O código lido é o do repo `activelabel` no commit `10a35dff`.

---

## 0. Resposta curta

- **A direção da #729 se mantém**, com ajustes na ordem e na forma de avaliar:
  - *embeddings* DINO congelados;
  - uma memória de exemplos que cresce;
  - anomalia para defeitos;
  - *fine-tuning* periódico.
- **A fase 1 é pequena.** Ela entrega um **"Modelo por exemplos"** para classificação da imagem inteira:
  - DINOv2 congelado com uma cabeça leve (protótipos ou *ridge*), que roda em CPU;
  - aparece como um card `m<N>` comum;
  - roda pela tela Pré-anotar que já existe, como uma única linha na fila.
- **Ordem das próximas fases:** conjunto de conferência e *active learning*, depois anomalia (AnomalyDINO), depois regiões por exemplo (SAM 2.1 + DINOv2).
- **SAM 3 fica por último e é opcional:** os pesos são *gated*, o download é de vários GB e exige GPU.
- **Limite honesto:** fora do domínio, nenhum método few-shot chega perto de "resolvido".
  - Em defeitos de aço (NEU-DET), todos os métodos ficam abaixo de 24 mAP com 10 exemplos.
  - Com algumas dezenas de rótulos, o *fine-tuning* leve continua vencendo.
  - Por isso o produto deve apresentar o modelo por exemplos como **acelerador de rotulagem**, não como modelo final.

---

## 1. Achados da pesquisa aprofundada

### 1.1 Correções à #729 (checadas contra as tabelas originais)

De 14 números, 11 foram confirmados (alguns precisam de contexto) e 3 foram corrigidos. Uma afirmação sobre licença estava desatualizada.

| Afirmação na #729 | Veredito | Valor correto e fonte |
|---|---|---|
| NEU-DET: "o melhor método do paper chega a 12,8 mAP com 10 exemplos" | **Corrigido** | 12,8 é o CD-ViTO, método do próprio paper. O melhor da Tabela 1 é o Distill-cdfsod, com **21,1**. Um método posterior, o "Mixture", chega a 23,7 [Fato, [CD-FSOD Tab. 1](https://arxiv.org/html/2402.03094v4); [FSOD-VFM Tab. 3](https://arxiv.org/html/2602.03137)] |
| Matcher "+29,2 sobre o PerSAM" | **Corrigido** | +29,2 é a diferença para o **PerSAM-F** (23,5). Para o PerSAM (23,0), a diferença é +29,7. O SegGPT faz **56,1**, acima do Matcher (52,7) [Fato, [Tab. 1](https://arxiv.org/html/2305.13310)] |
| SAM 3 LVIS mask AP 48,5 / 48,8 | **Esclarecido** | 48,8 aparece só na Introdução. Citar **48,5 (Tabela 1)** [Fato, [2511.16719](https://arxiv.org/html/2511.16719)] |
| SAM 3: +10 a +20 AP sobre o T-Rex2 com 1 *exemplar* | Confirmado, com ressalva | +18,3 COCO, +10,3 LVIS, +20,5 ODinW. A métrica é **AP+**, específica para *exemplars*, e não o AP padrão [Fato, Tab. 3] |
| SAM 3 ODinW13 61,0 → 71,8; RF100-VL 15,2 → 36,5 | Confirmado | Tab. 2 do SAM 3. O paper RF100-VL dá 33,6 para o GroundingDINO com *fine-tuning*, contra 33,7 no paper do SAM 3 [Fato, [2505.20612](https://arxiv.org/html/2505.20612v4)] |
| PatchCore 99,6 I-AUROC | Confirmado, com ressalva | É "até 99,6" com **todas** as imagens normais. Com 1 exemplo (1-shot), o PatchCore faz **83,4**. O valor de um modelo único não foi verificado (PDF > 10 MB) [Fato, [2106.08265](https://arxiv.org/abs/2106.08265); [AnomalyDINO Tab. 2](https://arxiv.org/html/2405.14529)] |
| AnomalyDINO 96,6 vs WinCLIP+ 93,1 (1-shot) | Confirmado em MVTec | **Faltou na #729:** em VisA 1-shot, o APRIL-GAN (91,2) supera o AnomalyDINO (87,4) [Fato, Tab. 3] |
| YOLOE 35,9 / 34,2 / 26,2 AP; 95,8 FPS | Confirmado, com contexto | Os 95,8 FPS são da Tab. 3 (*prompt-free*, PyTorch). Nessa configuração o v8-S faz só 21,0 AP [Fato, [2503.07465](https://arxiv.org/html/2503.07465)] |
| Licença do YOLOE (conflito AGPL vs MIT) | **Desatualizado** | O card no HF agora diz AGPL-3.0, igual ao repo. Tratar como AGPL [Fato, [HF](https://huggingface.co/jameslahm/yoloe)] |
| DE-ViT 34,0 nAP; CD-FSOD 5,9 → 25,2; DINO-X 63,3; SimpleCIL | Confirmados | Mesmas fontes da #729 |

### 1.2 O que mudou desde a #729 (literatura de 2025–2026)

1. **Nova linha: detecção e segmentação por exemplo, sem treino, com SAM + DINO e um conjunto de referências que cresce.** Adicionar um exemplo rotulado amplia a referência, o que serve diretamente para "continuar aprendendo".
   - **No-Time-to-Train** [Fato, [2507.02798](https://arxiv.org/abs/2507.02798), [repo](https://github.com/miquel-espinosa/no-time-to-train)]:
     - 36,8 nAP em COCO com 30 exemplos;
     - **22,4 de média no CD-FSOD**;
     - usa SAM2 + DINOv2; código Apache-2.0.
   - **FSOD-VFM** (ICLR 2026) [Fato, [2602.03137](https://arxiv.org/abs/2602.03137)]:
     - **31,6** no CD-FSOD com 10 exemplos, acima do CD-ViTO com *fine-tuning* (29,6);
     - cerca de 2,4 s por imagem em GPU A40;
     - licença do componente UPN não verificada.
2. **Regiões amorfas (texturas, manchas):**
   - **INSID3** (CVPR 2026) usa só DINOv3 congelado e reporta +7,5 mIoU sobre métodos baseados em SAM [Fato, [2603.28480](https://arxiv.org/abs/2603.28480)].
   - **GF-SAM** faz 58,7 mIoU em COCO-20i com 1 exemplo [Fato, [2410.06964](https://arxiv.org/abs/2410.06964)].
   - Os dois superam Matcher e SegGPT.
   - O **FSSDINO** argumenta que o SAM 2/3 não serve direto para segmentação few-shot que precisa distinguir classes [Fato, resumo de [2602.07550](https://arxiv.org/html/2602.07550)].
3. **Os desafios confirmam que *fine-tuning* leve vence quando já há dezenas de rótulos.**
   - NTIRE 2025 e 2026 (CD-FSOD): venceram GroundingDINO com *fine-tuning*, pseudo-rótulos e dados sintéticos; 1 exemplo continua sendo o gargalo [Fato, [2504.10685](https://arxiv.org/html/2504.10685v1), [2604.11998](https://arxiv.org/html/2604.11998v1)].
   - RF100-VL com 10 exemplos: prompt só por imagem (MQ-GLIP) faz **6,4**, contra 33,6 com *fine-tuning* [Fato].
4. **Test-time adaptation (TDA, DPE, BoostAdapter): descartar.**
   - Esses métodos dependem do nome da classe em texto e só fazem classificação com CLIP.
   - Um benchmark do NeurIPS 2025 mostra ganho limitado e calibração pior [Fato, [2506.24000](https://arxiv.org/abs/2506.24000)].
   - Uma memória de exemplos rotulados faz o mesmo papel com mais segurança [Estimativa].
5. **Aprendizado contínuo:** nada de novo em 2025 muda a conclusão.
   - Memória de protótipos no estilo SimpleCIL/RanPAC, com cabeça *ridge* em forma fechada (CPU, segundos), mais re-treino completo periódico [Fato, [survey 2401.16386](https://arxiv.org/abs/2401.16386); [RanPAC 2307.02251](https://arxiv.org/abs/2307.02251)].
   - Esquecer exemplos antigos não é problema, porque a ferramenta guarda todos os rótulos.
6. **Ecossistema:**
   - **SAM 3.1** (mar/2026) só acelera o rastreamento em vídeo e tem a mesma licença [Fato, [release notes](https://raw.githubusercontent.com/facebookresearch/sam3/main/RELEASE_SAM3p1.md)].
   - O **Anomalib** inclui o AnomalyDINO desde a v2.3.0, além de FoundAD, AnomalyVFM, MH-PatchCore (*streaming*) e Dinomaly [Fato, [repo](https://github.com/open-edge-platform/anomalib)].
   - **RF-DETR**: código Apache-2.0, modelos Nano–L sob Apache e XL/2XL sob PML 1.0. É uma alternativa sem AGPL ao YOLO [Fato, [docs](https://rfdetr.roboflow.com/latest/)].

### 1.3 Candidatos, em ordem para o ActiveLabel

| Uso | Escolha | Por quê |
|---|---|---|
| Classificação e memória contínua | DINOv2 (pesos principais) + protótipo / cabeça *ridge* estilo RanPAC | Instantâneo, sem esquecimento, roda em CPU. Evidência: SimpleCIL e RanPAC |
| Defeitos | AnomalyDINO (DINOv2 ViT-S) | 96,6 em MVTec com 1 exemplo. Usa só imagens "normais" e roda em CPU |
| Objetos por exemplo | Matching SAM 2.1 + DINOv2 no estilo No-Time-to-Train. Depois, opcional: SAM 3/3.1 com *exemplars* | O primeiro tem cadeia de licenças toda Apache e dispensa token. O SAM 3 tem o melhor resultado publicado com 10 exemplos (RF100-VL 36,5) |
| Regiões amorfas | Cabeça densa linear sobre patches DINO; INSID3 (DINOv3) | Não depende da noção de instância do SAM |
| Re-treino de detecção | RF-DETR Nano–L | Apache; evita AGPL |
| *Fallback* para CPU | OWLv2 com prompt por imagem | Apache, 0,2 B parâmetros, mas fraco fora do domínio |

**Rastrear, sem integrar ainda:**
- FSOD-VFM e GF-SAM: licenças não verificadas.
- MuSc: licença não verificada.

**Descartados:**
- YOLOE: AGPL.
- DINO-X e T-Rex2: só API em nuvem.
- Matcher: BSD só para uso acadêmico.
- TTA (TDA, DPE, BoostAdapter): ver 1.2.

---

## 2. Arquitetura recomendada

### 2.1 Decisões que a discussão fechou

| Tema | Decisão | Quem cedeu |
|---|---|---|
| Onde aparece | **Nenhuma etapa ou aba nova.** É um novo *tipo de modelo* (card `m<N>`, selo "Por exemplos") usado na aba **Anotações › Pré-anotar** | MLOps abriu mão do painel `cv/memory.js` |
| Nome | "Modelo por exemplos", "Exemplos", "Atualizar", "Conjunto de conferência". Internamente, `source: "examples"` (não `"memory"`) | MLOps aceitou renomear |
| Job | **Uma linha na fila:** um ramo da execução `preannotate` existente (`runner._preannotate`, runner.py l.1429), que delega para `fewshot/pipeline.py`. Fases internas: ler imagens → aprender → sugerir → conferir | MLOps trocou os 4 verbos/jobs separados por um só |
| Cabeça e backbone | Escolhidos pelo servidor e registrados no card. Não aparecem como controles | Research aceitou; o RanPAC entra como opção automática |
| Backbone padrão | **DINOv2 ViT-S/14 em CPU e ViT-B/14 em GPU** ("auto" pelo dispositivo). Só pesos `*_dinov2.lvd142m` (Apache). XRay-DINO e Cell-DINO nunca (não comerciais) | Meio-termo: research queria B, MLOps queria S |
| Cache de pesos | **Cache persistente opt-in já na fase 1**, só para backbones da lista permitida. Muda a política #643 | UX e research convenceram o MLOps, que tinha deixado para a fase 3 |
| Proveniência | Rótulos aceitos em massa ("Aceitar como estão") **não viram exemplos** enquanto não forem editados. Registro em `accepted.json`, com opção para incluí-los | Lacuna G4 levantada pelo UX |
| Ordem | Anomalia antes de regiões; SAM 3 por último e opcional | Consenso na rodada 2 |
| Promoção | **Nunca automática.** "Tornar atual" é sempre manual. Mostrar o veredito com intervalo; abaixo do tamanho mínimo, "dados de conferência insuficientes" | Consenso |

### 2.2 Módulos e arquivos

Novo pacote `src/activelabel/fewshot/`, espelhado em `tests/activelabel/fewshot/`, conforme `tests/rules/test_layout.py`.

| Caminho | Papel | Fase |
|---|---|---|
| `fewshot/backbones.py` | Catálogo de dados: id, dims, tamanho, licença, `needs_token`, `cacheable` | 1 |
| `fewshot/embeddings.py` | `EmbeddingStore`: `<projeto>/embeddings/<backbone>.npz` + `.json`, chave = hash do conteúdo, `missing()` incremental | 1 |
| `fewshot/examples.py` | `SupportSet` (só rótulos humanos, menos os listados em `accepted.json` com hash inalterado); cabeças protótipo, *ridge* (RanPAC) e logreg; `predict` → (classe, score, margem); limiar "não sei" | 1 |
| `fewshot/examples_models.py` | Grava o card `source: "examples"` e o `models/m<N>/examples.npz` (sem pickle) | 1 |
| `fewshot/pipeline.py` | Embute o que falta → ajusta → prediz → avalia → `preannotate.apply_predictions` | 1 |
| `training/workers/embed.py` (edição) | Backbones DINOv2 via timm; `mode: global \| patches`; política de tamanho em múltiplos de 14 px | 1 |
| `preannotate.py` (edição) | `discard(project_dir, model)`: apaga só rótulos com score de `mN`, depois de backup; `accept()` grava `accepted.json` | 1 |
| `training/runner.py` (edição) | Ramo `source == "examples"` em `_preannotate` e `predictor`; `download_env(tmp, cache_dir)` | 1 |
| `fewshot/gate.py` | Conjunto de conferência, *bootstrap* pareado / McNemar, veredito | 2 |
| `fewshot/sampling.py` | k-center no início; depois margem + diversidade; histórico de rodadas | 2 |
| `curation/similarity_job.py` (edição) | Ler os vetores do `EmbeddingStore` (mantém mobilenet como alternativa sem download) | 2 |
| `fewshot/anomaly.py` + `training/workers/anomaly.py` | AnomalyDINO próprio, com *backend* trocável; AUROC/AUPRO | 3 |
| `training/workers/exemplars.py` | SAM 2.1 + DINOv2 (matching); OWLv2 como *fallback*; depois SAM 3 | 4 / 6 |
| `web/fewshot_api.py` | Router registrado em `web/app.py` (~l.137) | 1+ |
| `web/static/js/cv/examples.js` | Blocos importados por `cv/preannotate.js` (que já tem 419 linhas), pelo card de Modelos e pelo bloco da Curadoria | 1+ |
| `i18n/en.json`, `i18n/pt.json`, `docs/FEWSHOT.md`, `DESIGN.md`, `TRAINING.md` (#643), `CHANGELOG.md` | Textos e documentação | 1+ |

### 2.3 Jobs e lanes da fila

[Fato] O `scheduler.py` tem as lanes `light`, `cpu` e `cuda:N`/`mps`, com limite 1 em cada.

| Job | Kind | Lane | Observação |
|---|---|---|---|
| Pré-anotar por exemplos | `preannotate` (já existe) | Lane do **dispositivo** se faltam *embeddings*; senão `light` (segundos) | Se chegarem imagens novas enquanto espera na `light`, falha com o código `embeddings_changed` ou volta para a fila na lane do dispositivo. Nunca há um worker torch na `light` |
| Atualizar *embeddings* (opcional) | `embedding` | Dispositivo | Entra em `HEAVY_KINDS`/`STEP_OF` (`cv/queue.js` l.14) e em `ENVIRONMENT_KINDS` |
| Sugerir próximas imagens | `active_round` | `light` | NumPy, segundos |
| Anomalia | `anomaly` | Dispositivo | CPU serve até algumas centenas de imagens |
| Exemplars (SAM 2.1 / SAM 3 / OWLv2) | `preannotate` com `source` específico | GPU (OWLv2 também em CPU, com aviso) | Um job pesado por vez, como hoje |

O campo `eta_seconds` já existe na API da fila (`scheduler.py` l.325) [Fato]. Falta só a interface mostrá-lo, com o total reiniciado a cada fase.

### 2.4 Dados gravados (em `<workspace>/projects/<id>/`, com `format_version`)

```
embeddings/<backbone>.npz|.json   cache (pode ser apagado e refeito): ids (hash), float32 L2
accepted.json                     {image_id: {model, run, at, label_hash}}: proveniência
models/m<N>/model.json            card source "examples": backbone, head, n_exemplos, dataset, fingerprint, métrica, veredito
models/m<N>/examples.npz          protótipos / W,b / ids de suporte (kB–MB), imutável
check.json                        conjunto de conferência = versão congelada v<N> (fase 2)
active.json                       rodadas: estratégia, ids, task, métrica depois da rodada (fase 2)
anomaly/<nome>/bank.npz           banco de patches normais + limiares (fase 3)
<workspace>/training/cache/models/   cache persistente opt-in dos backbones (fase 1)
```

- O conjunto de suporte é **derivado** de `annotations.json`, então não existe uma segunda fonte de verdade.
- Imagens de conferência nunca entram no suporte do modelo avaliado.

### 2.5 API (em `/api`)

| Método | Rota | Fase |
|---|---|---|
| POST | `/projects/{id}/preannotations` (já existe) com `model` = card `examples` ou "novo" | 1 |
| GET | `/projects/{id}/fewshot/examples`: contagem por classe, aceitos em massa excluídos, prontidão | 1 |
| POST | `/projects/{id}/preannotations/{run}/discard`: desfaz a execução | 1 |
| GET/DELETE | `/fewshot/cache`: tamanho e remoção do cache persistente | 1 |
| PUT/GET | `/projects/{id}/fewshot/check`: define e consulta o conjunto de conferência | 2 |
| POST | `/projects/{id}/models/{n}/verdict`: compara com o atual | 2 |
| POST / GET | `/projects/{id}/fewshot/active` (`{n, strategy?, create_task?}`) e o histórico | 2 |
| POST/GET/cancel | `/projects/{id}/fewshot/anomaly` | 3 |
| GET/PUT/DELETE | `/fewshot/token`: só o status, nunca o valor; fica no keyring | 6 |

Os erros têm código registrado em `web/errors.py`, com texto em pt e en.

### 2.6 Interface (onde aparece)

| Momento | Tela existente | O que entra |
|---|---|---|
| Começar | Anotações › Resumo | Banner que aparece com ≥2 classes e ≥3 exemplos humanos cada e nenhum modelo. Só pré-preenche a aba; nunca dispara sozinho |
| Criar e usar | Anotações › Pré-anotar | Grupo "Por exemplos" no seletor de modelo e linha "Exemplos" com chips por classe (selo "poucos" abaixo de 5). O botão diz a consequência: "Pré-anotar 470 imagens (cria m5 com 43 exemplos)". Progresso em 4 fases com ETA. Resultado em **Confiantes / Incertas / Não sei**, com ícone e texto, sem porcentagens. Botão "Desfazer esta pré-anotação" |
| Julgar | Modelos | Selo "Por exemplos"; métrica com intervalo e n (ex.: "F1 macro 0,78 (0,61 a 0,90) · 24 imagens"); veredito **Melhor / Sem diferença clara / Pior em 'classe'**. "Tornar atual" pede confirmação se o veredito não for "Melhor" |
| Escolher o que rotular | Curadoria | Bloco "Próximas imagens a rotular", ao lado de Unicidade: "Sugerir 20" → "Criar task com estas 20" |
| Explicar | Lightbox do grid | "Parece com estes": os 3 exemplos rotulados mais próximos, mais a segunda opção |
| Acompanhar | Fila (Alt+Q) | Uma linha "Pré-anotação por exemplos", com a fase e o ETA |

**Cliques** [Estimativa, contagem do UX]:
- Primeira pré-anotação: 2–3 cliques.
- Cada rodada seguinte: cerca de 7 cliques, mais a rotulagem.

**Controles expostos:** modelo, task, escopo, dispositivo e um único controle deslizante, "Quantas imagens o modelo deve arriscar?". A prévia desse controle é calculada no conjunto de conferência.

**Não expor:** tipo de cabeça, k, backbone e dimensão da projeção.

**Licenças na interface:**
- Pesos Apache: só uma linha no formulário, com a caixa "Guardar neste computador (~90 MB)".
- Pesos *gated* (SAM 3, DINOv3): a entrada fica desabilitada e mostra o motivo. Um único diálogo cobre os três passos: pedir acesso no HF, colar o token (keyring) e aceitar a licença.

### 2.7 Diagrama

```mermaid
flowchart LR
  subgraph UI["Interface (telas existentes)"]
    PRE["Anotações › Pré-anotar"]
    MOD["Modelos: card m-N"]
    CUR["Curadoria: Próximas imagens"]
  end
  subgraph API["FastAPI"]
    PA["preannotations API"]
    FA["fewshot API"]
  end
  subgraph Q["Fila global"]
    DEV["lane do dispositivo"]
    LIGHT["lane light"]
  end
  subgraph FS["pacote fewshot"]
    PIPE["pipeline.py"]
    EX["examples.py"]
    GATE["gate.py"]
    SAMP["sampling.py"]
  end
  subgraph W["training env (workers)"]
    EMB["embed.py DINOv2"]
    ANO["anomaly.py"]
    XMP["exemplars.py"]
  end
  subgraph DISK["Disco do projeto"]
    EMBS["embeddings npz"]
    CARD["models m-N"]
    ANN["annotations.json"]
  end
  PRE --> PA
  CUR --> FA
  MOD --> FA
  PA --> DEV
  PA --> LIGHT
  FA --> LIGHT
  DEV --> PIPE
  LIGHT --> PIPE
  PIPE --> EMB
  EMB --> EMBS
  PIPE --> EX
  EX --> CARD
  PIPE --> ANN
  GATE --> CARD
  SAMP --> EMBS
  DEV --> ANO
  DEV --> XMP
```

---

## 3. Plano por fases

Tempos são [Estimativa], salvo indicação: ordem de grandeza, a medir na fase 1. Cada job tem ainda ~10–30 s de inicialização (importar torch e carregar os pesos).

| Fase | Escopo | Esforço | Hardware | Download / disco | Tempo CPU vs GPU (50 / 500 / 5000 imagens) | Riscos |
|---|---|---|---|---|---|---|
| **1. Modelo por exemplos (classificação)**, a menor fatia útil | DINOv2 S/B via timm; cache incremental; `examples.py` com cabeça automática; ramo `preannotate`; linha única na fila e ETA; cache persistente opt-in; `accepted.json`; desfazer execução; banner, chips e resultado em 3 níveis; testes com backbone falso; docs; i18n | **M** (2–3 semanas para 1 dev) | CPU serve; GPU acelera só a extração | Sem pacote novo (torch e timm já fixados). ViT-S ~90 MB, ViT-B ~350 MB [Estimativa: params × 4 B]. *Embeddings* ~0,8 KB (S) ou 1,5 KB (B) por imagem | Extração S em CPU: ~5–10 s / 0,5–1 min / 5–10 min. B em GPU: ~2–5 s / 10–30 s / 1,5–4 min (a decodificação JPEG limita). Ajuste e predição: <1 s / <3 s / 5–30 s | Qualidade do DINOv2 no domínio dela é desconhecida. Imagem inteira em 224 px perde defeitos pequenos (*tiling* só na fase 3). Disputa pela lane `light` |
| **2. Conferência e active learning** | Conjunto de conferência (versão congelada; validação cruzada abaixo de 30 imagens); *bootstrap* pareado / McNemar; tamanhos mínimos; veredito; bloco "Próximas imagens" (k-center no início, depois margem + diversidade); histórico de rodadas; similaridade e unicidade passam a usar o mesmo store | **M** | CPU | Nada novo | Sugestão: <1 s / <1 s / 5–20 s (k-center) | Poucas imagens de conferência dão decisões ruidosas (mitigado pelo veredito "sem diferença clara"). Vazamento de quase-duplicatas (frames de vídeo): dividir por grupo |
| **3. Anomalia (defeitos)** | AnomalyDINO próprio (máscara, agregação top-1%, 448/672 px) com *backend* trocável; spike de 1 dia contra o Anomalib ≥2.3; mapa de calor no lightbox; controle "sensibilidade"; protótipo da classe do defeito sobre a região | **M–L** | CPU (ViT-S); GPU para escala | Reaproveita o ViT-S. Banco de patches: dezenas a centenas de MB [Estimativa] | CPU: ~1–2 min / 10–25 min / 1,5–4 h. GPU: ~5–15 min para 5000 | Exige um conjunto "normal" bem curado. Limiar depende do domínio. Validar contra o MVTec 1-shot do paper antes de liberar |
| **4. Objetos por exemplo** | `exemplars.py`: SAM 2.1 tiny/small + DINOv2 (No-Time-to-Train), referências = caixas e máscaras humanas, que crescem; OWLv2 como *fallback* em CPU; detecção e instância | **L** | GPU recomendada; OWLv2 em CPU fica lento | SAM 2.1 tiny 38,9 M params [Fato] (~150 MB); OWLv2 ~0,6 GB [Estimativa] | GPU: ~0,5 / 3 / 25 min. OWLv2 em CPU: ~5–10 min / 1–1,5 h / ~10 h [Estimativa] | Resultado fora do domínio pode ser fraco (CD-FSOD ~22). Alta variância com 1–3 exemplos. Qualidade da máscara convertida em polígono |
| **5. Regiões amorfas** | Cabeça densa linear sobre patches DINO (sem dependência nova); depois INSID3 (DINOv3) atrás do *gate* de licença; semântica (mIoU) | **M–L** | CPU para a cabeça linear; GPU para o INSID3 | DINOv3 S/B ~90–350 MB [Verificar] | Cabeça linear: igual à extração de patches da fase 3 | Licença do DINOv3 e acesso *gated*; resolução e custo de 448 px (~4× mais lento que 224 px) |
| **6. SAM 3 / 3.1 com exemplars (opcional)** | Token do HF no keyring; *gate* de licença para pesos; cache de GB; só GPU; aprovação da TI / Comitê de IA | **L** | GPU com ~16 GB [Estimativa] | 0,9 B params [Fato] (~1,8–3,5 GB) | GPU: ~0,5–1,5 min / 5–15 min / 1–2,5 h. CPU inviável no uso interativo | Pesos *gated*. Suporte do transformers 5.23.0 fixado não confirmado [Verificar]. Licença |
| **7. Sugestão de re-treino** | Banner "N rótulos revisados desde o último treino" que abre Treinamento já preenchido; veredito aplicado a modelos treinados | **S** (pode vir antes) | igual ao treino atual | — | igual ao treino atual | Nenhum relevante |
| **8. RF-DETR (independente)** | Nova família Apache como alternativa ao YOLO (AGPL) | **L** | GPU para treinar | Pacote `rfdetr` (pode conflitar com torch e transformers fixados) [Verificar] | — | Conflito de versões; CI |

### 3.1 Como avaliar com os dados dela

- **Conjunto fixo:** uma versão congelada da Divisão dos dados (`datasets/v<N>.json`, com *fingerprint*), marcada como "Conferência".
  - Fica fora do suporte e do treino e não muda entre rodadas.
  - Se mudar, a interface diz "não comparável".
  - A divisão é feita por grupo (vídeo, cena) para evitar quase-duplicatas.
- **Tamanho mínimo** [Estimativa]. Abaixo disso, mostrar "dados de conferência insuficientes" e nunca aprovar:

  | Tarefa | Mínimo |
  |---|---|
  | Classificação | ≥10 imagens por classe (≥5 só para mostrar um número, marcado como muito incerto) |
  | Detecção | ≥30–50 instâncias por classe |
  | Segmentação | ≥20 imagens com máscara |
  | Anomalia | ≥10 com defeito + ≥20 normais |

- **Métricas por tarefa:**

  | Tarefa | Métricas |
  |---|---|
  | Classificação | macro-F1, *recall* por classe, *balanced accuracy*, taxa de "não sei" (cobertura), ECE |
  | Detecção | mAP50 (decide no regime few-shot) e mAP50-95 (só informado) |
  | Instância | mask mAP50 |
  | Semântica | mIoU, IoU por classe, Dice |
  | Anomalia | AUROC de imagem, AUPRO (FPR ≤ 30%), AUROC de pixel, F1 no limiar escolhido |

- **Decisão:** *bootstrap* pareado (candidato − atual; McNemar na classificação), intervalo de 95%.
  - "Melhor" só se o intervalo da diferença ficar acima de zero.
  - "Pior em X" só para classes com ≥10 instâncias de conferência.
  - Nos demais casos, "Sem diferença clara".
- **KPI de produto:** fração das pré-anotações aceitas sem edição na revisão, por rodada.
- **Protocolo sugerido para a 1ª medição** (fase 1), em 2–3 projetos dela:
  - curva de aprendizado com 5, 10, 20 e 50 exemplos por classe;
  - cabeças protótipo vs *ridge* vs logreg;
  - backbones ViT-S vs ViT-B;
  - comparar com o *fine-tuning* timm atual no mesmo conjunto.
  - Registrar os tempos reais e substituir as estimativas desta tabela.

---

## 4. Licenças por modelo

O uso atual é de pesquisa e não comercial, então licenças de pesquisa são aceitáveis. A coluna "Comercial no futuro" indica o que precisaria de revisão jurídica.

| Modelo / pacote | Licença | Tipo | Comercial no futuro | Fonte |
|---|---|---|---|---|
| DINOv2: código e pesos principais (`lvd142m`) | Apache-2.0 | Permissiva | OK | [repo](https://github.com/facebookresearch/dinov2) |
| DINOv2: XRay-DINO, Cell-DINO | FAIR Noncommercial / CC-BY-NC | **Só pesquisa** | Não; não integrar | idem |
| DINOv3 | DINOv3 License (Meta): sem royalties, intransferível, proíbe ITAR e uso militar, tem cláusula de indenização; *gated* | Própria | Não diz nada explícito; revisar com o jurídico | [LICENSE.md](https://raw.githubusercontent.com/facebookresearch/dinov3/main/LICENSE.md) |
| SAM 2 / 2.1 | Apache-2.0 (+1 arquivo BSD-3) | Permissiva | OK | [repo](https://github.com/facebookresearch/sam2) |
| SAM 3 / 3.1 | SAM License (Meta, 2025-11-19): código e pesos; proíbe ITAR e uso militar; *gated* | Própria | Não diz nada explícito; revisar | [LICENSE](https://raw.githubusercontent.com/facebookresearch/sam3/main/LICENSE) |
| OWLv2 | Apache-2.0 | Permissiva | OK | [HF](https://huggingface.co/google/owlv2-base-patch16-ensemble) |
| AnomalyDINO (repo original) | Apache-2.0 | Permissiva | OK | [repo](https://github.com/dammsi/AnomalyDINO) |
| Anomalib | Apache-2.0 | Permissiva | OK | [repo](https://github.com/open-edge-platform/anomalib) |
| No-Time-to-Train | Código Apache-2.0 (paper CC BY-NC-SA) | Permissiva | OK (código) | [repo](https://github.com/miquel-espinosa/no-time-to-train) |
| INSID3 | Código Apache-2.0; pesos DINOv3 | Mista | Depende do DINOv3 | [repo](https://github.com/visinf/INSID3) |
| RF-DETR | Apache-2.0 (Nano–L); PML 1.0 (XL/2XL) | Permissiva / própria | OK só para Nano–L | [docs](https://rfdetr.roboflow.com/latest/) |
| Matcher | BSD-2 só para uso acadêmico | **Só pesquisa** | Não | [repo](https://github.com/aim-uofa/Matcher) |
| YOLOE / Ultralytics | AGPL-3.0 | Copyleft forte | Só com licença comercial ou código aberto | [repo](https://github.com/THU-MIG/yoloe) |
| FSOD-VFM (UPN), GF-SAM, MuSc | **Não verificada** | — | — | — |
| DINO-X, T-Rex2 | Só API em nuvem | — | Dados saem da máquina | [API](https://github.com/IDEA-Research/DINO-X-API) |

As fases 1–4 usam só modelos Apache. As licenças próprias da Meta (DINOv3, SAM 3) só entram nas fases 5–6, atrás de um *gate* explícito.

---

## 5. Perguntas para a dona do produto

1. **Cache persistente de pesos.** Pode mudar a política #643 ("downloads temporários") para um cache opt-in dos backbones da lista permitida? Sem isso, cada "Atualizar" baixa de novo ~90–350 MB.
2. **Rotular dentro do app (G1).** Para classificação da imagem inteira, rotular e revisar pelo CVAT vira o gargalo. Vale incluir na fase 1 ou 2 um "atribuir classe às imagens selecionadas" no grid da Curadoria, com proveniência humana?
3. **Aceitos em massa.** Concorda que "Aceitar como estão" **não** alimenta os exemplos por padrão, com opção para incluir? Observação: uma revisão no CVAT sem edição fica indistinguível de uma aceitação.
4. **Tipo de objeto prioritário nos dados dela.** Imagem inteira, defeito localizado ou região amorfa? Isso pode adiantar a fase 3 ou a 5.
5. **Hardware de referência.** Há GPU disponível? Sem GPU, as fases 4 e 6 ficam lentas ou inviáveis.
6. **Pesos *gated* (SAM 3, DINOv3).** Quer seguir com eles? Exige conta e token do Hugging Face e, pelas regras do HBR, aprovação da TI e do Comitê de IA.
7. **AnomalyDINO:** código próprio (recomendado, com spike de comparação) ou dependência do Anomalib?
8. **Conjunto de conferência:** reservar 20% dos exemplos é aceitável, ou ela prefere validação cruzada enquanto houver menos de 30 imagens?
9. **RF-DETR** (alternativa Apache ao YOLO): entra neste ciclo ou fica fora?

---

## 6. Issues para criar no GitHub

1. **[few-shot] Fase 1: Modelo por exemplos para classificação (DINOv2 + memória)**
   - Novo card `source: "examples"`, criado e usado pela aba Pré-anotar como uma única execução `preannotate`.
   - DINOv2 S/B via timm em `embed.py` e cabeça automática (protótipo / *ridge* RanPAC / logreg) em `fewshot/examples.py`.
   - Só rótulos humanos e só classificação da imagem inteira.
   - Testes com backbone falso, sem downloads no CI. Ref. #729.
2. **[few-shot] Cache incremental de embeddings por backbone**
   - `fewshot/embeddings.py`: `embeddings/<backbone>.npz` com chave = hash do conteúdo; `missing()` para calcular só as imagens novas.
   - `embed.py` ganha `mode: global|patches` e uma política de tamanho em múltiplos de 14 px.
   - É a base para o modelo por exemplos, a similaridade e a anomalia.
3. **[treino] Cache persistente opt-in para pesos de backbones (revisa #643)**
   - `download_env(tmp, cache_dir)` aponta `HF_HOME`/`TORCH_HOME` para `training/cache/models/`, só para backbones da lista permitida.
   - Consentimento no formulário, tamanho em /features e botão para apagar.
   - Atualizar TRAINING.md e `md.public_license`.
4. **[pré-anotação] Proveniência de rótulos aceitos em massa e desfazer execução**
   - `accept()` grava `accepted.json` (modelo, run, hash do rótulo), e os aceitos não viram exemplos enquanto não forem editados.
   - Novo `preannotate.discard(model)` remove só rótulos com score daquela execução, depois de um backup.
   - Endpoint e botão "Desfazer esta pré-anotação".
5. **[UI] Fila mostra ETA e as fases da pré-anotação por exemplos**
   - `cv/queue.js` passa a exibir `eta_seconds` (já vem da API).
   - Esconder quando o ritmo for instável e reiniciar o total por fase.
   - Uma linha "Pré-anotação por exemplos" com 4 fases. Chaves i18n pt/en.
6. **[few-shot] Fase 2: Conjunto de conferência e veredito de modelos**
   - Versão congelada marcada como "Conferência"; *bootstrap* pareado / McNemar.
   - Tamanhos mínimos por tarefa; veredito "Melhor / Sem diferença clara / Pior em X" no card.
   - "Tornar atual" pede confirmação se o veredito não for "Melhor". Sem promoção automática.
7. **[curadoria] Fase 2: Bloco "Próximas imagens a rotular" (active learning)**
   - k-center nos *embeddings* no início, depois margem + diversidade.
   - "Sugerir 20" → "Criar task"; histórico de rodadas com a métrica e o intervalo.
   - Similaridade e unicidade passam a ler o `EmbeddingStore`.
8. **[few-shot] Fase 3: Anomalia a partir de imagens normais (AnomalyDINO)**
   - Implementação própria com *backend* trocável, depois de um spike de 1 dia contra o Anomalib ≥2.3.
   - DINOv2 ViT-S, 448/672 px, agregação top-1%; métricas AUROC/AUPRO.
   - Mapa de calor no lightbox e controle "sensibilidade". Validar contra o MVTec 1-shot do paper.
9. **[few-shot] Fase 4: Objetos por exemplo com SAM 2.1 + DINOv2**
   - Worker `exemplars.py` no estilo No-Time-to-Train: referências = caixas e máscaras humanas, que crescem, sem treino.
   - OWLv2 com prompt por imagem como *fallback* em CPU. Cadeia de licenças toda Apache.
   - Detecção e instância pela tela Pré-anotar.
10. **[few-shot] Fase 5: Regiões amorfas (cabeça densa DINO, INSID3)**
    - Cabeça linear sobre patches DINO para segmentação semântica de texturas e manchas.
    - Avaliar o INSID3 (DINOv3) atrás do *gate* de licença; métricas mIoU, IoU por classe, Dice.
11. **[few-shot] Fase 6 (opcional): SAM 3 / 3.1 com exemplars**
    - Token do HF no keyring e *gate* de licença generalizado para pesos.
    - Cache de GB e uso só em GPU.
    - Verificar o suporte no transformers fixado e obter aprovação da TI / Comitê de IA antes de começar.
12. **[treino] Sugestão de re-treino após N rótulos revisados**
    - Banner que abre Treinamento já preenchido com a versão atual; nunca automático.
    - O resultado passa pelo mesmo veredito de conferência. Fecha o ciclo contínuo.
13. **[pesquisa] Benchmark da fase 1 nos dados reais**
    - Curva com 5, 10, 20 e 50 exemplos por classe; cabeças e backbones S vs B; comparação com o *fine-tuning* timm.
    - Tempos reais em CPU e GPU para 50, 500 e 5000 imagens.
    - Atualiza as estimativas deste plano e a documentação.
14. **[treino] Avaliar a família RF-DETR (Apache) como alternativa ao YOLO AGPL**
    - Spike de resolução de versões contra o torch e o transformers fixados.
    - Se viável: família, worker, export COCO, predição e ONNX.
    - Independente do few-shot.

---

*Documento gerado com apoio de IA (equipe de agentes). Fatos com link foram conferidos pelos agentes nas fontes originais; mesmo assim, recomenda-se revisão humana qualificada antes de qualquer uso oficial. Se este plano virar uma entrega oficial, sugere-se declarar o apoio de IA.*
