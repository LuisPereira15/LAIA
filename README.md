# LAIA — End-to-End MLOps Pipeline for Flight Delay Severity Prediction

Projeto desenvolvido no âmbito da unidade curricular **Laboratório Avançado de Inteligência Artificial (LAIA)**. O objetivo é construir uma pipeline MLOps end-to-end para prever a severidade de atrasos à chegada de voos domésticos nos Estados Unidos, com ênfase em reprodutibilidade, versionamento, testes automáticos, promoção controlada de modelos, deployment automatizado e monitorização em produção.

O sistema cobre o fluxo completo: do código e treino até à disponibilização de uma API de inferência em produção, que é avaliada em tempo real por um leaderboard do docente.

> **Contexto do desafio.** Desde 30 de novembro de 2026, um avaliador externo chama o endpoint `/classify` a cada 30 minutos com ~1000 voos novos, por ordem temporal, e ranqueia as equipas pela média de **macro-F1 das últimas 24 horas**. Um ambiente de *sandbox* (janeiro de 2024) envia amostras fixas e devolve os resultados reais em `/labels`, sem pontuar. Só informação disponível **antes da partida programada** pode ser usada — qualquer campo pós-partida (atraso real, cancelamento, taxi times) é proibido.

---

## Índice

1. [Pipeline Overview](#pipeline-overview)
2. [Problema de Machine Learning](#1-problema-de-machine-learning)
3. [Features e preprocessing](#2-features-e-preprocessing)
4. [Treino e seleção do modelo](#3-treino-e-seleção-do-modelo)
5. [MLflow — tracking e Model Registry](#4-mlflow--experiment-tracking-e-model-registry)
6. [API de inferência](#5-api-de-inferência)
7. [Continuous Training](#6-continuous-training)
8. [Arquitetura](#7-arquitetura)
9. [Docker e GHCR](#8-docker-e-github-container-registry)
10. [Pipeline CI/CD](#9-pipeline-cicd)
11. [Testes](#10-testes)
12. [Estrutura do repositório](#11-estrutura-do-repositório)
13. [Execução local](#12-execução-local)
14. [Reprodutibilidade e rastreabilidade](#13-reprodutibilidade-e-rastreabilidade)
15. [Endpoint de produção](#14-endpoint-de-produção)
16. [Monitorização das rondas](#15-monitorização-das-rondas)

---

## Pipeline Overview

A pipeline está dividida em quatro workflows independentes e encadeados. Cada um só arranca se o anterior terminar com sucesso, e cada etapa de promoção tem um teste a montante que funciona como *gate*:

```text
1 - Continuous Integration
├─ Unit tests (treino, API, monitoring) em Docker
├─ Build da imagem de training
├─ Build da imagem de serving
└─ Push das imagens para o GHCR com a tag do commit (só em push para main)
        ↓
2 - Continuous Delivery
├─ Treino do modelo na imagem training:<SHA>
├─ Registo no MLflow com o alias commit-<SHA>
├─ Arranque temporário da API serving:<SHA>
├─ End-to-end tests contra a API viva          ← gate
├─ Promoção da imagem para serving:staging
└─ Promoção do modelo para @staging
        ↓
3 - Continuous Staging
├─ Arranque da API em staging com SQLite temporário
├─ End-to-end tests + verificação do relatório de monitoring  ← gate
├─ Promoção da imagem para serving:production
└─ Promoção do modelo para @production
        ↓
4 - Continuous Deployment (na VM1)
├─ Pull de serving:production (confirma que inclui o monitor)
├─ Arranque da API @production + health check
├─ Arranque do sidecar flight-monitor (SQLite partilhado)
└─ Arranque do Prometheus + Grafana e verificação da recolha
```

Os workflows estão em `.github/workflows/` e correm em **self-hosted runners** nas VMs do projeto. O que move cada etapa é um alias no MLflow e uma tag de imagem no GHCR — nunca um novo treino.

---

## 1. Problema de Machine Learning

Cada voo é classificado numa de três categorias de atraso à chegada:

| Classe | Definição | Prevalência (treino) |
|---|---|---|
| `on_time` | atraso inferior a 15 minutos | ~76% |
| `moderate_delay` | atraso entre 15 e menos de 60 minutos | ~17% |
| `severe_delay` | atraso igual ou superior a 60 minutos | ~7% |

As classes estão **fortemente desbalanceadas**. Responder sempre `on_time` dá ~0.76 de accuracy mas apenas ~0.29 de macro-F1 — por isso a métrica principal é o **macro-F1**, que dá o mesmo peso às três classes.

Os dados vêm do **US Bureau of Transportation Statistics (BTS)**. O dataset limpo (~12,7M linhas) é produzido na fase de EDA (`notebooks/`) e usa os nomes internos "EDA": `YEAR`, `MONTH`, `DAY_OF_WEEK`, `AIRLINE_ID`, `ORIGIN_AIRPORT`, `ORIGIN_STATE`, `DEST_AIRPORT`, `DEST_STATE`, `DEPARTURE_TIME` (HHMM), `ARRIVAL_TIME` (HHMM), `DISTANCE`, e o alvo `ARR_DELAY_CATEGORY`.

### Organização temporal dos dados

A separação preserva a ordem temporal, aproximando a avaliação de um cenário real (treinar no passado, avaliar no futuro). A configuração atual (`src/config/config.yaml`):

- **2022** para treino e validação (validação a partir de **outubro de 2022**);
- **2023** como conjunto de teste temporal;
- avaliação final do docente feita em **2024+**, para simular *data drift*;
- amostragem configurável (por omissão **2M linhas**, 60/20/20) para controlar o custo computacional.

---

## 2. Features e preprocessing

A API recebe os campos **BTS com os nomes originais** do dataset:

```text
FL_DATE
OP_CARRIER_AIRLINE_ID
ORIGIN
ORIGIN_STATE_ABR
DEST
DEST_STATE_ABR
CRS_DEP_TIME
CRS_ARR_TIME
DISTANCE
```

Todo o preprocessing vive em `src/preprocessing/pipeline.py` e é aplicado por três transformers, por esta ordem:

```text
FlightInputAdapter → FeatureEngineer → ColumnTransformer → classifier
```

### 2.1 `FlightInputAdapter` — contrato de entrada

Converte os nomes BTS para os nomes EDA, valida e normaliza:

- deriva `YEAR`, `MONTH` e `DAY_OF_WEEK` a partir de `FL_DATE` quando não são fornecidos;
- valida datas, horários HHMM (0000–2359 ou 2400) e distância positiva;
- normaliza strings categóricas (trim + maiúsculas), tratando `AIRLINE_ID` como rótulo;
- `YEAR` é mantido como coluna **transitória** (usada à frente para o índice temporal) e descartado antes do modelo.

### 2.2 `FeatureEngineer` — features derivadas

Cria três famílias de features, com uma regra central: **treino e inferência vêem valores diferentes de propósito, para não haver *leakage***.

- **`IS_WEEKEND`** — sábado ou domingo.
- **Target rates** — `{ORIGIN, DEST, CARRIER, ROUTE} × {SEVERE, MODERATE}_RATE`, ou seja, a probabilidade histórica de atraso por chave. No **treino** usa uma *monthly-expanding mean* (cada linha só vê meses estritamente anteriores — anti-leakage); na **inferência** usa a *frozen full-train rate* aprendida uma vez. Chaves nunca vistas caem no *prior* global do treino.
- **`SCHEDULED_FLIGHTS_IN_HOUR`** — nº de voos programados em (aeroporto de origem, hora).

### 2.3 `ColumnTransformer` — codificação por família de modelo

- **Modelos lineares** (LogisticRegression): `OneHotEncoder` nas categóricas e na hora, `StandardScaler` nos numéricos.
- **Modelos de árvore** (RandomForest): `OrdinalEncoder` (`unknown_value=-1`) e numéricos em *passthrough*.

Categorias nunca vistas na inferência **nunca falham**: o one-hot ignora-as e o ordinal mapeia-as para -1.

---

## 3. Treino e seleção do modelo

O treino está em `src/training/train.py` e é totalmente orientado pela config.

### 3.1 Partições temporais

| Partição | Cobertura | Uso |
|---|---|---|
| `train` | 2022, meses < 10 (Jan–Set) | treino dos candidatos |
| `validation` | 2022, meses ≥ 10 (Out–Dez) | seleção do melhor candidato |
| `refit` | 2022 inteiro | fit do modelo que vai a **teste honesto** |
| `test` | 2023 | avaliação honesta (ano não visto) |
| `refit_full` | 2022 + 2023 | fit do **modelo de produção** |

### 3.2 Modelo e grelha

A config atual avalia **apenas `RandomForestClassifier`** (LogisticRegression e HistGradientBoosting foram testados e removidos por não melhorarem). A grelha está focada em 2 configurações:

```yaml
n_estimators: [300]
max_depth: [25]
min_samples_split: [5]
min_samples_leaf: [10, 50]
max_features: [sqrt]
class_weight: [{on_time: 1, moderate_delay: 3, severe_delay: 6}]
```

O `class_weight` assimétrico penaliza mais os erros nas classes minoritárias, atacando a sub-representação de `severe_delay`.

### 3.3 Fluxo de treino

1. **Baseline** — treina um `DummyClassifier(strategy="most_frequent")` e regista o seu macro-F1 de validação. Nenhum candidato é registado se não o superar (`minimum_improvement_over_dummy`).
2. **Grid search** — treina cada configuração em `train`, avalia em `validation`, e seleciona a melhor por **`f1_macro`**.
3. **Modelo de teste (métricas honestas)** — refaz o fit do vencedor em `refit` (só 2022) e avalia uma única vez em `test` (2023). Estas são as métricas honestas reportadas, porque o ano de teste nunca foi visto no fit.
4. **Modelo de produção** — com `refit_on_train_and_test: true`, refaz o fit em `refit_full` (2022 + 2023, amostrado para `refit_full_sample_size`) com os mesmos hiperparâmetros, opcionalmente fundindo o incremento de Continuous Training. **As métricas de teste continuam honestas**; só o modelo que é registado muda.
5. **Registo e verificação** — regista o modelo de produção no MLflow, confirma que recarrega (flavors sklearn e pyfunc) e que sobrevive a um aeroporto/companhia nunca vistos, e atribui o alias `commit-<SHA>`.

Cada run guarda ainda o **SHA-256 do dataset**, o `commit_sha`, as importâncias das features e um `training_summary.json`, associando a experiência à versão exata de código e de dados.

---

## 4. MLflow — experiment tracking e Model Registry

O MLflow corre na **VM2** (`http://10.17.0.238:5000`) e serve como tracking e Model Registry.

```text
Experimento: flight-delay-severity
Modelo:      flight-delay-classifier
```

### Informação registada

Cada run inclui parâmetros, métricas de validação e teste, matrizes de confusão (JSON + PNG), `commit_sha`, `dataset_sha256`, o papel da run (`reference`, `candidate` ou `final`), os artefactos de treino, a referência de monitoring (`monitoring/reference.json`) e o `training_summary.json`.

### Versionamento e promoção

Cada nova versão nasce com o alias `commit-<SHA>` e sobe de fase só depois dos testes correspondentes:

```text
commit-<SHA>
      ↓ end-to-end tests (Continuous Delivery)
staging
      ↓ staging tests + monitoring (Continuous Staging)
production
```

`src/model_promotion/promote_model.py` move o alias entre fases **sem criar nova versão**. Lê tudo de variáveis de ambiente (`MLFLOW_TRACKING_URI`, `MLFLOW_MODEL_NAME`, `FROM_ALIAS`, `TO_ALIAS`), que os workflows injetam por passo (`commit-<SHA> → staging`, depois `staging → production`).

---

## 5. API de inferência

Implementada em **FastAPI** (`src/api/`). No arranque resolve o alias configurado para uma versão concreta e carrega o pipeline completo uma única vez. Princípio central: **nunca rejeitar um batch** — campos em falta, nulos ou inválidos são imputados, e qualquer instância que o modelo não consiga pontuar cai num rótulo de fallback.

### `GET /health`

```json
{ "status": "ok", "model": "flight-delay-classifier", "alias": "production", "version": "18" }
```

### `POST /classify`

Aceita o envelope do leaderboard (`request_id` e `mode` são lidos, não rejeitados) e devolve um rótulo por instância, na mesma ordem, em menos de 30 s:

```json
{
  "request_id": "r-1",
  "mode": "live",
  "instances": [
    { "FL_DATE": "2024-02-01", "OP_CARRIER_AIRLINE_ID": 19805, "ORIGIN": "JFK",
      "ORIGIN_STATE_ABR": "NY", "DEST": "LAX", "DEST_STATE_ABR": "CA",
      "CRS_DEP_TIME": 1430, "CRS_ARR_TIME": 1615, "DISTANCE": 1946.0 }
  ]
}
```

```json
{ "classifications": ["on_time"] }
```

Inclui ainda: validação de schema com Pydantic, inferência em batches para controlar a memória, aceitação de campos extra (ignorados e reportados em `X-Ignored-Fields`), e `422`/`500` em erros de validação/inesperados.

**Camada de robustez (sem retrain):** `schemas.py` aceita qualquer input; `clean_value` imputa defaults seguros (carrier→`999999`, aeroporto/estado→`UNK`, hora inválida→`0`, distância ≤ 0 →`800`); em último caso aplica-se `FALLBACK_LABEL = "on_time"`.

### `POST /labels`

Recebe os resultados reais após a avaliação (`request_id`, `mode`, `labels`, `outcomes`), responde `200` e alimenta a monitorização. As labels seguem a ordem dos voos; o `mode` separa `sandbox` de `live`. Se a escrita no journal falhar, responde `503` a pedir reenvio (as previsões já foram devolvidas na mesma).

### `GET /metrics/`

Expõe, em formato Prometheus, contadores de pedidos, latência, erros de escrita e as métricas dos relatórios diários do monitor (ver [secção 15](#15-monitorização-das-rondas)).

---

## 6. Continuous Training

`src/continuous_training/build_dataset.py` constrói um **incremento de treino** a partir do journal de monitorização (os voos reais recolhidos via `/labels`), no mesmo schema do CSV processado.

Esse incremento é fundido **apenas no refit de produção** (quando `continuous_training_path` está definido na config), nunca nas partições honestas `train`/`validation`/`test`. Assim o modelo servido aprende com voos recentes sem contaminar as métricas de avaliação.

---

## 7. Arquitetura

Duas máquinas virtuais, dois self-hosted runners:

```text
                         GitHub
                    Git + GitHub Actions
                           │
                     GitHub Container
                     Registry (GHCR)
                           │
             ┌─────────────┴─────────────┐
             ▼                           ▼
        VM2 — Training               VM1 — Deployment
        ──────────────               ────────────────
        MLflow + Model Registry      FastAPI (flight-api)
        runner "training"            flight-monitor (sidecar)
        CI / CD / Staging            Prometheus + Grafana
             │                       runner "deployment"
             └──── MLflow model ─────────┘
```

- **VM2 (`10.17.0.238`)** — servidor MLflow + Model Registry; corre os workflows de CI, CD e Staging; acesso ao dataset de treino. Runner `laia-vm2-training` (label `training`).
- **VM1 (`10.17.0.212`)** — API de produção que carrega o modelo `@production` do MLflow da VM2; sidecar de monitoring; Prometheus + Grafana. Runner `laia-vm1-deployment` (label `deployment`).

---

## 8. Docker e GitHub Container Registry

Imagens distintas para treino e serving, publicadas no GHCR:

```text
ghcr.io/luispereira15/laia-training      (infra/training/Dockerfile)   → python -m src.training.train
ghcr.io/luispereira15/laia-serving       (infra/vm1-api/Dockerfile)    → FastAPI + Uvicorn (+ monitor sidecar)
```

A estratégia de tags mantém a rastreabilidade código ↔ modelo ↔ imagem:

```text
training:<commit SHA>
serving:<commit SHA>   →   serving:staging   →   serving:production
```

A imagem de serving só é promovida para `staging` e depois `production` quando as validações respetivas passam.

---

## 9. Pipeline CI/CD

Quatro workflows em `.github/workflows/`, encadeados por `workflow_run`.

### 9.1 Continuous Integration — `1_continuous_integration.yml`

Corre em pushes e Pull Requests. Executa os unit tests (treino, API, monitoring) em Docker, faz build das imagens de training e serving com a tag do SHA e publica-as no GHCR **apenas em push para `main`**. Limpa a cache e as imagens sem tag no fim. PRs externos não correm no self-hosted runner.

### 9.2 Continuous Delivery — `2_continuous_delivery.yml`

Arranca após uma CI bem-sucedida em `main`. Treina o modelo na imagem `training:<SHA>` com o dataset da VM2, regista-o como `commit-<SHA>`, arranca temporariamente `serving:<SHA>`, corre os **end-to-end tests** contra a API viva e — só se passarem — promove a imagem para `serving:staging` e o modelo para `@staging`.

### 9.3 Continuous Staging — `3_continuous_staging.yml`

Arranca após o Delivery. Valida o SHA candidato, arranca a API em staging com um SQLite temporário, corre de novo os E2E e **verifica o relatório de monitoring** (confirma que os voos de sandbox ficaram associados às labels por ronda e por dia). Se tudo passar, promove a imagem para `serving:production` e o modelo para `@production`.

### 9.4 Continuous Deployment — `4_continuous_deployment.yml`

Corre no runner da VM1. Faz pull de `serving:production` (confirmando que inclui o módulo de monitoring), arranca a API `@production` e espera pelo `/health`, arranca o `flight-monitor` (confirmando que vê o SQLite partilhado), e arranca o Prometheus + Grafana, validando a recolha de métricas. O container de produção usa `--restart unless-stopped` para recuperar após reinícios.

---

## 10. Testes

Os testes estão em `tests/` e correm em Docker na CI.

| Ficheiro | Cobre |
|---|---|
| `test_train.py` | Ordem das features, aceitação de campos BTS, derivação temporal, rejeição de valores inválidos, treino/predição e categorias não vistas. |
| `test_pipeline.py` | `FlightInputAdapter`, listas de features e o pipeline end-to-end de preprocessing. |
| `test_api.py` | `/health`, `/classify` (ordem, campos extra, nulos, batch misto), fallback do modelo, `/labels` e persistência no SQLite. |
| `test_e2e.py` | API real com um modelo do MLflow — usado antes das promoções para staging e production. |
| `test_monitoring.py` | Relatórios diários, métricas Prometheus, drift (PSI) e alertas. |
| `test_monitoring_history.py` | Chegada de labels tardias e janelas `latest`/`previous`. |
| `test_monitoring_matching.py` | Associação de labels reais às posições dos voos. |
| `test_monitoring_worker.py` | O worker de monitoring em modo `--watch`. |

---

## 11. Estrutura do repositório

```text
LAIA/
├── .github/
│   ├── scripts/
│   │   └── wait-for-api.sh
│   └── workflows/
│       ├── 1_continuous_integration.yml
│       ├── 2_continuous_delivery.yml
│       ├── 3_continuous_staging.yml
│       └── 4_continuous_deployment.yml
├── infra/
│   ├── training/
│   │   └── Dockerfile
│   ├── vm1-api/
│   │   ├── Dockerfile
│   │   ├── compose.yml              # API + sidecar flight-monitor, volume partilhado
│   │   └── .env.example
│   ├── vm2-mlflow/
│   │   ├── Dockerfile
│   │   ├── compose.yml
│   │   └── requirements.txt
│   └── monitoring/
│       ├── compose.yml              # Prometheus + Grafana
│       ├── prometheus.yml
│       └── grafana/                 # datasource + dashboard provisionados
├── notebooks/                       # EDA
├── src/
│   ├── api/
│   │   ├── main.py                  # /health, /classify, /labels, /metrics/
│   │   ├── schemas.py
│   │   └── settings.py
│   ├── config/
│   │   └── config.yaml
│   ├── continuous_training/
│   │   └── build_dataset.py
│   ├── model_promotion/
│   │   └── promote_model.py
│   ├── monitoring/
│   │   ├── alerts.py                # regras de drift de inputs e de desempenho
│   │   ├── daily_report.py          # relatório por data de voo / versão / grupo
│   │   ├── drift.py                 # PSI das distâncias
│   │   ├── flights.py               # registos de voo ordenados por batch
│   │   ├── json_io.py               # escrita atómica dos snapshots
│   │   ├── matching.py              # associação label ↔ previsão
│   │   ├── profile.py               # agregação de inputs/labels (offline = online)
│   │   ├── prometheus.py            # expõe os relatórios em /metrics/
│   │   ├── reference.py             # referência histórica (inputs + desempenho)
│   │   ├── report.py                # relatório de uma ronda / modo --watch
│   │   └── store.py                 # journal SQLite transacional
│   ├── preprocessing/
│   │   └── pipeline.py              # FlightInputAdapter, FeatureEngineer, HourExtractor
│   ├── training/
│   │   └── train.py
│   └── classification_metrics.py
├── tests/
│   ├── test_api.py
│   ├── test_e2e.py
│   ├── test_pipeline.py
│   ├── test_train.py
│   ├── test_monitoring.py
│   ├── test_monitoring_history.py
│   ├── test_monitoring_matching.py
│   └── test_monitoring_worker.py
├── Dockerfile                       # container de desenvolvimento
├── docker-compose.yml
├── requirements.txt
└── README.md
```

Os datasets **não** são guardados no Git nem incluídos nas imagens Docker.

---

## 12. Execução local

### Requisitos

Docker (containers Linux), Docker Compose e Git.

### Ambiente de desenvolvimento

```bash
docker compose up -d --build
docker compose exec dev python --version
```

### Unit tests

```bash
docker compose run --rm dev python -m pytest tests/ -v -p no:cacheprovider
```

### Treino manual

O treino exige um `COMMIT_SHA` para rastreabilidade:

```bash
export COMMIT_SHA=$(git rev-parse HEAD)
python -m src.training.train
```

O caminho do dataset e os tamanhos de amostra são configuráveis por variáveis de ambiente (`DATA_PATH`, `TRAIN_SAMPLE_SIZE`, …), que têm precedência sobre `config.yaml`. Para um *smoke test* rápido antes de um treino longo:

```bash
TRAIN_SAMPLE_SIZE=50000 VALIDATION_SAMPLE_SIZE=20000 TEST_SAMPLE_SIZE=20000 \
  python -m src.training.train
```

### API

A API lê de variáveis de ambiente (ver `infra/vm1-api/.env.example`):

```text
MLFLOW_TRACKING_URI   MLFLOW_MODEL_NAME   MODEL_ALIAS
API_MAX_INSTANCES     API_BATCH_SIZE      API_PORT   HOST_PORT
```

Pode correr pela infraestrutura em `infra/vm1-api/` ou diretamente com a imagem de serving.

---

## 13. Reprodutibilidade e rastreabilidade

Cada artefacto está ligado ao commit de Git:

```text
Git commit <SHA>
      ↓
training:<SHA> / serving:<SHA>
      ↓
MLflow run com commit_sha=<SHA> + dataset_sha256
      ↓
modelo @commit-<SHA>  →  @staging  →  @production
```

Além do SHA do código, o treino regista o **SHA-256 do dataset**, identificando código e dados de cada experiência. Seeds fixas (`random_seed: 42`) e dependências pinadas (`requirements.txt`) garantem reprodutibilidade. O histórico de Git, PRs, GitHub Actions, GHCR e MLflow é a evidência do processo.

---

## 14. Endpoint de produção

A API de produção é servida pela VM1 na porta `8080` do host (→ `8000` do container):

```text
GET  /health
POST /classify
POST /labels
GET  /metrics/
```

O endpoint de inferência a registar no avaliador é `http://<VM1_IP>:8080/classify` (por omissão `http://10.17.0.212:8080/classify`).

### Deploy manual na VM1

Não dispara retrain — usa o modelo já registado:

```bash
cd ~/LAIA && git pull
docker compose -f infra/vm1-api/compose.yml up -d --build
docker ps                                  # 0.0.0.0:8080->8000
curl http://localhost:8080/health          # confirmar a versão servida
```

### Ensaio local de drift na distância

Com acesso ao MLflow e ao CSV de treino, gerar a referência de distância da versão a avaliar (verifica o hash do CSV e escreve um ficheiro separado da referência de desempenho):

```bash
docker compose run --rm -e MLFLOW_TRACKING_URI=http://10.17.0.238:5000 dev \
  python -m src.monitoring.reference --version 15 --distance-only \
    --csv src/data/processed/cleaned_flights_data.csv --output-dir artifacts/monitoring
```

Para uma base SQLite com previsões já registadas:

```bash
docker compose run --rm dev python -m src.monitoring.daily_report \
  --db caminho/para/events.sqlite --mode sandbox --flight-day 2024-02-01 \
  --reference-dir artifacts/monitoring --trial-late-alert
```

O ensaio compara partidas previstas das 20h45 às 23h59 com a referência do mesmo horário e assinala drift se houver ≥ 1000 distâncias válidas e PSI > 0,03. É uma regra experimental que funciona **antes** das labels.

---

## 15. Monitorização das rondas

A API guarda cada previsão e a versão do modelo no SQLite. O avaliador devolve os resultados reais em `/labels`, no mesmo modo e com o mesmo `request_id`; as labels seguem a ordem dos voos em `/classify`. Entregas repetidas contam uma vez. Em `sandbox` as labels chegam logo; em `live` chegam mais tarde.

### Confirmação na VM1

Depois do deployment, `docker ps` deve mostrar `flight-api` e `flight-monitor`. Ambos usam o volume `laia-monitoring`, montado em `/monitor`.

```bash
curl localhost:8080/health
docker exec flight-api ls /monitor
docker exec flight-monitor ls /monitor
docker logs --tail 30 flight-api
```

Para validar com o avaliador, procura nos logs um pedido `sandbox` e a entrega de labels com o mesmo `request_id`, e usa a data prevista desses voos:

```bash
docker exec flight-monitor python -m src.monitoring.report --mode sandbox --flight-day 2024-02-01
```

O monitor grava relatórios diários em `/monitor/flight-days/<modo>/<data>.json`. `--flight-day` usa a data do voo, `--day` a data UTC de receção e `--round` um identificador de ronda explícito. Uma label tardia atualiza o desempenho da data e da versão da previsão original.

### Métricas e alertas

O relatório mostra cobertura de labels, matriz de confusão, F1 macro e recall dos atrasos graves — no total, por companhia e por aeroporto de origem. O `/metrics/` expõe contadores de pedidos, latência e erros de escrita e, com o volume de monitoring partilhado, lê os relatórios diários do monitor. Cada série identifica o modo (`sandbox`/`live`); a janela `latest` é o dia de voo mais recente com relatório nesse modo e `previous` acompanha a chegada de labels ao dia anterior.

| Métrica Prometheus | Como interpretar |
|---|---|
| `flight_monitor_flight_day_timestamp_seconds` | Data dos voos da janela (segundos Unix à meia-noite UTC). |
| `flight_monitor_label_coverage_ratio` | Fração de voos com label. 1 = 100% de cobertura. |
| `flight_monitor_f1_macro` | F1 macro dos voos avaliados; aparece a partir da primeira label associada. |
| `flight_monitor_f1_comparison` | `measure` distingue F1 histórico, queda avaliada (referência − atual) e limiar do grupo. |
| `flight_monitor_evaluated_flights` | Nº de voos avaliados; `decision` indica o resultado da regra de F1 ou o motivo da não-avaliação. |
| `flight_monitor_severe_recall_ratio` | Fração dos atrasos graves reais identificados; aparece quando há ≥ 1 atraso grave real. |
| `flight_monitor_distance_psi` | PSI das distâncias (20:45–23:59), quando o relatório contínuo o inclui. |
| `flight_monitor_alert_state` | 1 identifica o estado atual (`state`) da regra (`kind`): `alert`, `insufficient_data`, etc. |
| `flight_monitor_input_drift_alert` | 1 = alerta para a variável em `feature`. |

As métricas do modelo identificam a versão em `version` e usam os grupos do relatório (`all`, `origin/JFK`, `carrier/7`, …). F1 global em produção: `flight_monitor_f1_macro{mode="live",window="latest",group="all"}`.

Cada treino guarda a referência em `monitoring/reference.json` no MLflow (inputs da amostra de treino; desempenho do modelo de avaliação no teste histórico). Sem referência de desempenho, o relatório mostra `missing_reference` e continua a calcular as métricas dos voos avaliados. A regra de queda exige ≥ 200 voos com labels na janela e na referência, cobertura ≥ 90% e as três classes presentes em ambas; assinala queda absoluta de F1 macro ≥ 0,05 no total ou ≥ 0,10 por grupo.

Para ativar o ensaio de PSI no monitor contínuo: `MONITOR_TRIAL_LATE_ALERT=1`. O monitor lê `distance-reference-<versão>.json` do volume partilhado:

```bash
docker cp distance-reference-15.json flight-monitor:/monitor/
```

### Prometheus + Grafana

Do computador com ligação à VM1 (VPN), a partir da raiz do repositório:

```bash
docker compose -f infra/monitoring/compose.yml up -d
```

O Prometheus consulta `/metrics/` da VM1 (porta 8080) a cada 30 s; o endereço predefinido é `10.17.0.212` (alterável com `FLIGHT_API_IP`). Verificar [Targets](http://localhost:9090/targets) (`flight-api` deve estar **UP**) e consultar `up{job="flight-api"}`. Suspender mantendo o histórico: `docker compose -f infra/monitoring/compose.yml stop`.

O mesmo Compose inicia o **Grafana**: abrir o [dashboard de voos](http://localhost:3000/d/laia-flights). Escolher `sandbox`/`live`, a janela `latest`/`previous`, a versão e o **Grupo** (`all`, `origin/JFK`, `carrier/7`). A tabela **Desempenho por companhia e origem** mostra o estado de cada grupo; selecionar um grupo abre os seus gráficos e a **Decisão de F1** explica cada alerta.

> Na validação com o avaliador, a **v18** publicou um PSI de 0,03449 para os voos de `sandbox` de 31/01/2024 — o painel mostrou **Alerta** porque havia ≥ 1000 distâncias válidas e o PSI ultrapassou 0,03. O drift de distribuição e a queda de F1 são avaliados por regras independentes.

### Dashboard na VM1

O workflow de deployment copia a config de `infra/monitoring` para `~/.local/share/laia-monitoring` do runner e arranca os dois serviços. O Prometheus recolhe na VM1 mesmo com o computador pessoal desligado. Para consultar o Grafana por túnel SSH (PowerShell):

```powershell
ssh -N -L 127.0.0.1:3300:127.0.0.1:3000 admin@10.17.0.212
```

E abrir o [dashboard da VM1](http://127.0.0.1:3300/d/laia-flights).

---

## Tecnologias principais

Python 3.12 · scikit-learn · pandas · numpy · MLflow · FastAPI · Pydantic · Uvicorn · Docker · Docker Compose · GitHub Actions · GitHub Container Registry · Prometheus · Grafana · pytest