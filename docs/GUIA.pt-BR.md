# Guia rápido (pt-BR)

Visão geral para quem vai usar o Continuous Learning. Os detalhes técnicos estão em inglês em
[ARCHITECTURE.md](ARCHITECTURE.md), [UX.md](UX.md) e [models/](models/README.md).

## O que ele faz

Ensina um modelo de visão computacional a reconhecer **objetos abstratos** (defeitos, texturas, padrões, achados
sem nome comum) com **algumas dezenas de imagens**, sugere rótulos para o resto e continua aprendendo com o que
você corrige. Funcionalidades: classificação da imagem, detecção (caixas), segmentação (máscaras e regiões
amorfas) e anomaly (defeitos aprendidos a partir de imagens normais).

Tudo roda no seu computador, que não envia imagens para lugar nenhum. Funciona com GPU (mais rápido) e também só
com CPU, em qualquer sistema operacional.

## O que já existe e o que está planejado

| Funcionalidade | O que você faz | Situação |
|---|---|---|
| Projetos e classes | Criar projetos, criar classes com cor, renomear, reordenar | disponível |
| Importar imagens | Escolher arquivos, soltar uma pasta ou digitar o caminho; duplicados e arquivos recusados aparecem em um relatório; máscaras ao lado das imagens são reconhecidas | disponível |
| Rotular | Uma classe por imagem, pelo teclado (`1` a `9`), por busca ou em lote | disponível |
| Importar e exportar dataset rotulado | Pastas com o nome da classe ou CSV; exporta em pastas de classe ou CSV | disponível |
| Importar e exportar imagens com boxes | Bounding boxes de COCO, YOLO ou CVAT XML: prévia, mapear os nomes para classes, ensinar com algumas e guardar o resto escondido para medir, relatório com as boxes recusadas; exporta nos mesmos três formatos | disponível para detecção |
| Aprender e sugerir | O modelo aprende na hora e sugere rótulos e as próximas 20 imagens para rotular | planejado |
| Revisar | Aceitar, corrigir ou rejeitar sugestões | planejado |
| Evoluir | Conferência às cegas, versões, veredito, voltar versão, curva de aprendizado | planejado |
| Caixas | Desenhar, selecionar, mover, redimensionar e apagar caixas com o mouse ou só com o teclado; desfazer e refazer; salvamento automático; marcar a imagem como completa ou uma classe como "não está aqui" para o modelo aprender o que é fundo | disponível para detecção |
| Polígonos, pincel e clicar para segmentar | Editor próprio na tela de rotular | planejado |
| Regiões, anomaly, detecção por exemplo, fine-tuning e exportação ONNX | Ver [models/](models/README.md) | planejado |

## O ciclo

1. **Dados**: importe uma pasta de imagens (num projeto de detecção, também dá para importar imagens com boxes de COCO,
   YOLO ou CVAT XML).
2. **Rotular**: crie as classes e rotule cerca de 10 a 30 imagens com o teclado.
3. **Aprender**: o modelo aprende na hora e sugere um rótulo para cada imagem: **Provável**, **Incerta** ou
   **Não sei**. No menu **Ordem** da tela Rotular, **Mais úteis primeiro** começa pelas imagens que mais ensinam:
   aquelas em que o modelo tem menos certeza e as que parecem diferentes dos seus exemplos, sem quase-cópias seguidas
   (**Incertas primeiro** só põe antes as imagens em que o modelo mais hesita; o botão **?** ao lado do menu explica
   as duas ordens). Escolher a mesma classe que a sugestão aponta conta como aceitar.
4. **Revisar**: você aceita, corrige ou rejeita. Aceitar em lote é rápido, mas essas sugestões não viram exemplos
   (o modelo não aprende com os próprios palpites), a menos que você escolha.
5. **Evoluir**: uma parte das imagens fica reservada para medir, às cegas. Cada versão do modelo é comparada
   com a outra versão e recebe um veredito. **O modelo nunca vira o atual sozinho** (a versão atual é a que você fixou; a mais recente é a última que aprendeu): a decisão é sua, e dá para voltar a
   uma versão anterior.

Depois você volta ao passo 1 com imagens novas, e o modelo cresce a cada volta. Os passos 3 a 5 são planejados; os
passos 1 e 2 já funcionam.

## Como ler os resultados

- Nenhum número aparece sem **n** (quantas imagens foram medidas) e um intervalo.
- Com poucos dados o aviso é **Dados insuficientes**, e é normal ver "Sem diferença clara" entre versões.
- "Provável" significa "perto dos seus exemplos", não é uma probabilidade. "Não sei" avisa que a imagem é
  diferente de tudo que você mostrou; pode errar.
- Se o dataset já veio rotulado, essas imagens podem ficar **reservadas para medir**: os rótulos delas (de referência) ficam escondidos
  enquanto você rotula, nunca são usados para ensinar, só para medir quanto o modelo acerta.

## Como instalar e usar

```
python -m venv .venv
.venv\Scripts\activate          # Windows; no Linux e no macOS: source .venv/bin/activate
pip install .
continuous-learning serve --open
```

O servidor escuta só em `127.0.0.1` (porta 8095 por padrão) e guarda os dados em `~/.continuous-learning`. Para
treinar e inferir modelos, instale também o extra `[ml]`. Veja o [README](../README.md) para o passo a passo.

## Modelos

O Continuous Learning organiza os modelos por funcionalidade, abordagem e família, e escolhe por padrão a família
certa para o seu hardware: DINOv2 ViT-B/14 e SAM 2.1 small na GPU, ViT-S/14 e SAM 2.1 tiny na CPU. Detalhes e
licenças dos pesos em [models/](models/README.md) e [RESEARCH.md](RESEARCH.md). Uso em pesquisa, não comercial.
