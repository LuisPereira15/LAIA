# LAIA — End-to-End MLOps Pipeline for Flight Delay Severity Prediction

Projeto desenvolvido no âmbito da unidade curricular **Laboratório Avançado de Inteligência Artificial (LAIA)**. O objetivo é construir uma pipeline MLOps end-to-end para prever a severidade de atrasos à chegada de voos domésticos nos Estados Unidos, garantindo reprodutibilidade, versionamento, testes automáticos, promoção controlada de modelos e deployment automatizado.

O sistema cobre o fluxo completo desde o código e treino até à disponibilização de uma API de inferência em produção..

---

## Pipeline Overview

A pipeline está dividida em quatro workflows independentes e encadeados:

```text
1 - Continuous Integration
├─ Unit tests
├─ Build training image
├─ Build serving image
└─ Push das imagens para GHCR com tag do commit
        ↓
2 - Continuous Delivery
├─ Train model
├─ Registo no MLflow com alias commit-<SHA>
├─ Arranque temporário da API
├─ End-to-end tests
└─ Promoção para staging
        ↓
3 - Continuous Staging
├─ Teste da imagem/modelo em staging
├─ End-to-end tests
└─ Promoção para production
        ↓
4 - Continuous Deployment
├─ Execução na VM de deployment
├─ Pull de serving:production
├─ Substituição da API anterior
└─ Health check da API em produção
```

Os workflows encontram-se em `.github/workflows/` e são executados por self-hosted runners nas VMs do projeto.

---

## 1. Problema de Machine Learning

Cada voo é classificado numa de três categorias de atraso à chegada:

| Classe | Definição |
|---|---|
| `on_time` | atraso inferior a 15 minutos |
| `moderate_delay` | atraso entre 15 e menos de 60 minutos |
| `severe_delay` | atraso igual ou superior a 60 minutos |

O desenvolvimento utiliza dados históricos do **US Bureau of Transportation Statistics (BTS)**. Apenas atributos disponíveis antes da partida programada são usados como features.

### Organização temporal dos dados

A configuração atual usa:

- **2022** para treino e validação;
- **2023** como conjunto de teste temporal;
- início da validação em **outubro de 2022**;
- amostragem configurável para reduzir o custo computacional durante o desenvolvimento.

Esta separação preserva a ordem temporal e aproxima a avaliação de um cenário real, em que o modelo é treinado em dados históricos e avaliado em dados futuros.

---

## 2. Features e preprocessing

A API recebe os campos BTS usados pelo modelo:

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

O `FlightInputAdapter`, em `src/preprocessing/pipeline.py`, assegura a adaptação entre os nomes BTS recebidos pela API e as features internas usadas pelo pipeline.

O preprocessing inclui:

- derivação de `MONTH` e `DAY_OF_WEEK` a partir de `FL_DATE`;
- validação de datas, horários HHMM e distância;
- normalização de strings categóricas;
- tratamento de valores categóricos desconhecidos sem falhas inesperadas;
- extração da hora a partir dos horários programados;
- transformação específica de acordo com a família do modelo.

Para modelos lineares são usados `OneHotEncoder` e `StandardScaler`. Para modelos baseados em árvores é usado `OrdinalEncoder`, com suporte explícito para categorias não observadas durante o treino.

O pipeline completo segue a sequência:

```text
FlightInputAdapter → preprocessing → classifier
```

---

## 3. Treino e seleção do modelo

O treino é implementado em `src/training/train.py`.

### Baseline

É treinado um `DummyClassifier(strategy="most_frequent")`, usado como referência mínima para comparação.

### Modelos avaliados

A configuração atual avalia:

- `RandomForestClassifier`;
- `LogisticRegression`.

Cada família é testada com várias configurações definidas em `src/config/config.yaml`.

### Critério de seleção

A métrica principal é:

```text
f1_macro
```

Esta métrica dá o mesmo peso às três classes e evita que o desempenho da classe maioritária domine a avaliação.

O processo de treino:

1. cria o baseline;
2. treina os modelos candidatos;
3. compara os resultados de validação;
4. seleciona a melhor configuração por `f1_macro`;
5. refaz o treino do melhor modelo com os dados de treino definidos;
6. avalia o modelo final no conjunto temporal de 2023;
7. regista o modelo no MLflow Model Registry.

O dataset é também identificado através de um **SHA-256**, permitindo associar cada run à versão concreta dos dados usada no treino.

---

## 4. MLflow — experiment tracking e Model Registry

O MLflow é usado para tracking das experiências e versionamento dos modelos.

Servidor configurado no projeto:

```text
VM2 → MLflow → porta 5000
```

O experimento principal é:

```text
flight-delay-severity
```

O modelo registado é:

```text
flight-delay-classifier
```

### Informação registada

As runs incluem, entre outros elementos:

- parâmetros dos modelos;
- métricas de validação e teste;
- `commit_sha`;
- `dataset_sha256`;
- identificação do papel da run (`reference`, `candidate` ou `final`);
- artefactos de treino;
- `training_summary.json`.

### Versionamento e promoção

Após o treino, a nova versão recebe um alias associado ao commit:

```text
commit-<SHA>
```

A promoção é feita apenas depois das validações correspondentes:

```text
commit-<SHA>
      ↓ E2E tests
staging
      ↓ staging tests
production
```

O script `src/model_promotion/promote_model.py` é responsável por mover o alias entre fases sem criar uma nova versão do modelo.

---

## 5. API de inferência

A API é implementada em **FastAPI** e encontra-se em `src/api/`.

No arranque, resolve o alias configurado no MLflow para uma versão concreta do modelo e carrega o pipeline completo uma única vez.

### `GET /health`

Indica se a API está ativa e qual modelo está a servir:

```json
{
  "status": "ok",
  "model": "flight-delay-classifier",
  "alias": "production",
  "version": "9"
}
```

### `POST /classify`

Aceita inferência em batch:

```json
{
  "instances": [
    {
      "FL_DATE": "2025-05-15",
      "OP_CARRIER_AIRLINE_ID": 19805,
      "ORIGIN": "ATL",
      "ORIGIN_STATE_ABR": "GA",
      "DEST": "LAX",
      "DEST_STATE_ABR": "CA",
      "CRS_DEP_TIME": 1430,
      "CRS_ARR_TIME": 1615,
      "DISTANCE": 1946.0
    }
  ]
}
```

Resposta:

```json
{
  "classifications": ["on_time"]
}
```

A ordem das previsões é preservada relativamente às instâncias recebidas.

A API inclui ainda:

- validação do schema com Pydantic;
- rejeição de pedidos vazios ou valores inválidos;
- limite configurável do número de instâncias;
- inferência em batches para controlar utilização de memória;
- aceitação de campos extra, que são ignorados pelo modelo e reportados no header `X-Ignored-Fields`;
- resposta `422` para erros de validação do pipeline;
- resposta genérica `500` para erros inesperados, mantendo o detalhe nos logs.

---

## 6. Arquitetura

O projeto usa duas máquinas virtuais e dois self-hosted GitHub Actions runners.

```text
                         GitHub
                    Git + GitHub Actions
                           │
                     GitHub Container
                     Registry (GHCR)
                           │
             ┌─────────────┴─────────────┐
             │                           │
             ▼                           ▼
        VM2 — Training               VM1 — Deployment
        ──────────────               ────────────────
        MLflow                       FastAPI
        Model Registry               serving:production
        training runner              deployment runner
        CI / CD / Staging            flight-api
             │                           │
             └──── MLflow model ─────────┘
```

### VM2 — treino e MLflow

Responsabilidades principais:

- servidor MLflow;
- Model Registry;
- execução dos workflows de CI, CD e Continuous Staging;
- acesso ao dataset de treino;
- runner `laia-vm2-training` com label `training`.

### VM1 — deployment

Responsabilidades principais:

- execução da API de produção;
- pull da imagem `serving:production`;
- carregamento do modelo `@production` a partir do MLflow da VM2;
- runner `laia-vm1-deployment` com label `deployment`.

---

## 7. Docker e GitHub Container Registry

O projeto usa imagens distintas para treino e serving.

### Training image

```text
infra/training/Dockerfile
```

Executa:

```text
python -m src.training.train
```

### Serving image

```text
infra/vm1-api/Dockerfile
```

Executa a API FastAPI com Uvicorn.

### GHCR

As imagens são publicadas em:

```text
ghcr.io/luispereira15/laia-training
ghcr.io/luispereira15/laia-serving
```

A estratégia de tags permite manter rastreabilidade entre código, modelo e imagem:

```text
training:<commit SHA>
serving:<commit SHA>
serving:staging
serving:production
```

As imagens associadas a commits são construídas na CI. A imagem de serving é promovida para `staging` e depois para `production` apenas quando as validações respetivas passam.

---

## 8. Pipeline CI/CD

### 8.1 Continuous Integration

Ficheiro:

```text
.github/workflows/1_continuous_integration.yml
```

Executa em pushes e Pull Requests para `main`.

Responsabilidades:

1. checkout do código;
2. testes de treino, API e monitoring em Docker;
3. build das imagens de training e serving;
4. tag das imagens com o SHA do commit;
5. publicação no GHCR quando a execução corresponde a um push na `main`;
6. limpeza da cache de build e das imagens sem tag no fim do job.

Pull Requests externos não são executados no self-hosted runner.

### 8.2 Continuous Delivery

Ficheiro:

```text
.github/workflows/2_continuous_delivery.yml
```

É iniciado após uma CI bem-sucedida originada por um push na `main`.

Responsabilidades:

1. obter o SHA da execução anterior;
2. obter o código desse commit;
3. autenticar no GHCR;
4. executar o treino em Docker com a imagem `training:<SHA>` e o dataset da VM2;
5. registar o modelo como `commit-<SHA>`;
6. arrancar temporariamente `serving:<SHA>`;
7. executar E2E tests contra a API real;
8. promover a imagem para `serving:staging`;
9. promover o modelo para `@staging`;
10. remover o container temporário.

Se os E2E tests falharem, não existe promoção para staging.

### 8.3 Continuous Staging

Ficheiro:

```text
.github/workflows/3_continuous_staging.yml
```

É iniciado após um Continuous Delivery bem-sucedido.

Responsabilidades:

1. validar o SHA candidato;
2. arrancar a API com a imagem desse SHA, o alias `commit-<SHA>` e um SQLite temporário;
3. executar health check;
4. executar novamente os E2E e confirmar que os dois voos de sandbox ficaram associados às labels nos relatórios por ronda e por dia;
5. promover a imagem para `serving:production`;
6. promover o modelo para `@production`;
7. remover o container temporário.

### 8.4 Continuous Deployment

Ficheiro:

```text
.github/workflows/4_continuous_deployment.yml
```

É executado no runner da VM1 após Continuous Staging bem-sucedido.

Responsabilidades:

1. Obter a imagem `serving:production` do GHCR e verificar que inclui o módulo de monitoring.
2. Arrancar a API com o alias `production` e aguardar pela resposta de `/health`.
3. Arrancar o `flight-monitor` e confirmar que vê o SQLite partilhado com a API.
4. Arrancar o Prometheus e o Grafana, abrir o dashboard pela API do Grafana e confirmar que o Prometheus consegue recolher métricas da API de voos.

O container de produção usa `--restart unless-stopped`, permitindo recuperação automática após reinícios do Docker ou da VM.

---

## 9. Testes

Os testes encontram-se em `tests/`.

### Unit tests — treino e preprocessing

`tests/test_train.py` verifica, entre outros pontos:

- ordem das features;
- aceitação dos campos BTS;
- derivação das features temporais;
- rejeição de valores inválidos;
- capacidade de treino/predição do pipeline;
- categorias não observadas durante o treino.

### Unit tests — API

`tests/test_api.py` verifica:

- `/health`;
- correspondência entre número de inputs e outputs;
- ordem das previsões;
- campos extra ignorados;
- pedidos vazios;
- valores inválidos;
- conversão de erros de validação para HTTP `422`.

### End-to-end tests

`tests/test_e2e.py` é executado contra uma API real carregada com um modelo do MLflow e valida:

- `/health`;
- `/classify`;
- número de previsões;
- classes de saída válidas.

Os mesmos E2E tests são usados antes das promoções para `staging` e `production`.

---

## 10. Estrutura do repositório

```text
LAIA/
├── .github/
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
│   │   └── compose.yml
│   └── vm2-mlflow/
│       ├── Dockerfile
│       └── compose.yml
├── notebooks/
│   ├── eda.ipynb
│   └── variables.md
├── src/
│   ├── api/
│   │   ├── main.py
│   │   ├── schemas.py
│   │   └── settings.py
│   ├── config/
│   │   └── config.yaml
│   ├── model_promotion/
│   │   └── promote_model.py
│   ├── preprocessing/
│   │   └── pipeline.py
│   └── training/
│       └── train.py
├── tests/
│   ├── test_api.py
│   ├── test_e2e.py
│   └── test_train.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

Os datasets não são guardados no Git nem incluídos nas imagens Docker.

---

## 11. Execução local

### Requisitos

- Docker com suporte a containers Linux;
- Docker Compose;
- Git.

### Ambiente de desenvolvimento

Na raiz do projeto:

```bash
docker compose up -d --build
```

Executar comandos Python dentro do container:

```bash
docker compose exec dev python --version
```

### Unit tests

```bash
docker compose run --rm \
  dev python -m pytest \
    tests/test_train.py \
    tests/test_api.py \
    -v \
    -p no:cacheprovider
```

### Treino manual

O treino requer um `COMMIT_SHA` para assegurar rastreabilidade:

```bash
export COMMIT_SHA=$(git rev-parse HEAD)
python -m src.training.train
```

O caminho do dataset pode ser alterado através de `DATA_PATH`.

### API

A API requer:

```text
MLFLOW_TRACKING_URI
MLFLOW_MODEL_NAME
MODEL_ALIAS
API_MAX_INSTANCES
API_BATCH_SIZE
API_PORT
```

Pode ser executada através da infraestrutura definida em `infra/vm1-api/` ou diretamente com a imagem de serving.

---

## 12. Reprodutibilidade e rastreabilidade

A pipeline relaciona explicitamente os diferentes artefactos através do commit Git:

```text
Git commit <SHA>
      ↓
training:<SHA> / serving:<SHA>
      ↓
MLflow run com commit_sha=<SHA>
      ↓
modelo @commit-<SHA>
      ↓
staging
      ↓
production
```

Além do SHA do código, o treino regista o hash SHA-256 do dataset, permitindo identificar tanto o código como os dados associados a uma experiência.

O histórico de Git, Pull Requests, GitHub Actions, GHCR e MLflow fornece evidência do processo de desenvolvimento, validação e promoção dos artefactos.

---

## 13. Endpoint de produção

A API de produção é disponibilizada pela VM1 na porta `8080` do host e `8000` do container.

Endpoints principais:

```text
GET  /health
POST /classify
POST /labels
GET  /metrics/
```

O endpoint a fornecer para inferência é:

```text
http://<VM1_IP>:8080/classify
```

O endereço concreto depende da rede de deployment e deve ser registado no mecanismo de avaliação disponibilizado para o projeto.


### Ensaio local de drift na distância

Com acesso ao MLflow e ao CSV usado no treino, gerar a referência de distância da versão a avaliar. O comando verifica o hash do CSV e escreve um ficheiro separado da referência de desempenho.

```bash
docker compose run --rm -e MLFLOW_TRACKING_URI=http://10.17.0.238:5000 dev python -m src.monitoring.reference --version 15 --distance-only --csv src/data/processed/cleaned_flights_data.csv --output-dir artifacts/monitoring
```

Para uma base SQLite com previsões já registadas, substituir o caminho e a data pelos do ensaio.

```bash
docker compose run --rm dev python -m src.monitoring.daily_report --db caminho/para/events.sqlite --mode sandbox --flight-day 2024-02-01 --reference-dir artifacts/monitoring --trial-late-alert
```

O ensaio compara partidas previstas das 20h45 às 23h59 com a referência do mesmo horário. O relatório assinala drift se houver pelo menos 1 000 distâncias válidas e PSI superior a 0,03. A regra é experimental e funciona antes das labels.

---

## 14. Monitorização das rondas

A API guarda cada previsão e a versão do modelo no SQLite. O avaliador devolve os resultados reais em `/labels`, no mesmo modo e com o mesmo `request_id`. As labels seguem a ordem dos voos em `/classify`. Entregas repetidas são contabilizadas uma vez. Em `sandbox` as labels chegam logo após a previsão. Em `live` chegam mais tarde.

### Confirmação na VM1

Depois do deployment, `docker ps` deve mostrar `flight-api` e `flight-monitor`. Ambos usam o volume `laia-monitoring`, montado em `/monitor`.

```bash
curl localhost:8080/health
docker exec flight-api ls /monitor
docker exec flight-monitor ls /monitor
docker logs --tail 30 flight-api
```

Para validar com o avaliador, procura nos logs um pedido `sandbox` e a entrega de labels com o mesmo `request_id`. Usa a data prevista desses voos no comando seguinte.

```bash
docker exec flight-monitor python -m src.monitoring.report --mode sandbox --flight-day 2024-02-01
```

O monitor grava os relatórios diários em `/monitor/flight-days/<modo>/<data>.json`. A opção `--flight-day` usa a data do voo, `--day` usa a data UTC em que a API recebeu a previsão e `--round` seleciona um identificador de ronda explícito. Uma label tardia atualiza o desempenho da data e da versão da previsão original.

### Métricas e alertas

O relatório mostra cobertura de labels, matriz de confusão, F1 macro e recall dos atrasos graves, no total, por companhia e por aeroporto de origem. O endpoint `/metrics/` da API expõe contadores de pedidos, latência e erros de escrita.

Com o volume de monitoring partilhado, o mesmo endpoint lê os relatórios diários do monitor. Cada série proveniente desses relatórios identifica o modo (`sandbox` ou `live`). A janela `latest` corresponde ao dia de voo mais recente com relatório nesse modo. A janela `previous` permite acompanhar a chegada de labels ao dia de voo anterior com relatório. As datas mais antigas continuam disponíveis nos ficheiros JSON.

| Métrica Prometheus | Como interpretar |
|---|---|
| `flight_monitor_flight_day_timestamp_seconds` | Data dos voos da janela, em segundos Unix à meia-noite UTC. |
| `flight_monitor_label_coverage_ratio` | Fração de voos com label associada. O valor 1 significa cobertura de 100%. |
| `flight_monitor_f1_macro` | F1 macro dos voos avaliados. A série aparece a partir da primeira label associada no grupo. |
| `flight_monitor_f1_comparison` | A etiqueta `measure` distingue o F1 histórico, a queda avaliada (referência menos atual) e o limiar do grupo. |
| `flight_monitor_evaluated_flights` | Número de voos com resultado associado no grupo. A etiqueta `decision` indica o resultado da regra de F1 ou o motivo que impediu a avaliação. |
| `flight_monitor_severe_recall_ratio` | Fração dos atrasos graves reais identificados pelo modelo. A série aparece quando o grupo tem pelo menos um atraso grave real. |
| `flight_monitor_distance_psi` | PSI das distâncias para partidas das 20:45 às 23:59, quando o relatório contínuo inclui a medição. |
| `flight_monitor_alert_state` | O valor 1 identifica o estado atual em `state` para a regra `kind`. Por exemplo, `state="alert"` indica um alerta ativo e `state="insufficient_data"` indica que faltam observações. |
| `flight_monitor_input_drift_alert` | O valor 1 indica que o relatório emitiu um alerta para a variável em `feature`. O valor 0 também pode ocorrer quando faltam dados ou referência para avaliar a regra. |

As métricas do modelo identificam a versão em `version`. A cobertura, o F1, o recall e os alertas de desempenho usam os mesmos grupos do relatório, por exemplo `all`, `origin/JFK` e `carrier/7`. Quando o relatório ainda não inclui o ensaio de PSI, o estado de `distance_drift` é `not_evaluated`. Para consultar o F1 global em produção, a expressão PromQL é `flight_monitor_f1_macro{mode="live",window="latest",group="all"}`.

Cada novo treino guarda a referência em `monitoring/reference.json` no MLflow. As entradas vêm da amostra de treino. O desempenho vem do modelo de avaliação no teste histórico, antes de um eventual treino adicional para produção. Quando a referência de desempenho está ausente, o relatório mostra `missing_reference` e continua a calcular as métricas dos voos já avaliados.

Para avaliar uma queda de desempenho, a regra inicial exige 200 voos com labels na janela e na referência, cobertura atual de pelo menos 90% e presença das três classes reais em ambas. O relatório assinala uma queda absoluta de F1 macro de pelo menos 0,05 no total ou 0,10 num grupo. Para acompanhar alterações nas distribuições de entradas, inclui também um ensaio de variação total por origem, companhia e intervalo de distância.

Para ativar o ensaio de PSI de distância no monitor contínuo, definir `MONITOR_TRIAL_LATE_ALERT=1`. O monitor lê `distance-reference-<versão>.json` do volume partilhado ou usa a referência completa da versão quando esta inclui os intervalos do horário. Para instalar a referência da v15 depois de disponibilizar o ficheiro na VM1, usar:

```bash
docker cp distance-reference-15.json flight-monitor:/monitor/
```

Em staging, os testes HTTP enviam dois voos, repetem a entrega das labels e verificam a cobertura por ronda e data antes de promover a imagem. Em produção, usar uma ronda real de `sandbox` para confirmar este percurso.

### Consultar as métricas no Prometheus

No computador com ligação à VM1 pela VPN, iniciar o Prometheus a partir da raiz do repositório.

```bash
docker compose -f infra/monitoring/compose.yml up -d
```

O Prometheus consulta `/metrics/` da VM1 na porta 8080 a cada 30 segundos. O endereço predefinido é `10.17.0.212` e pode ser alterado com a variável `FLIGHT_API_IP`. O histórico da recolha fica no volume Docker `prometheus-data`.

1. Abrir [Targets](http://localhost:9090/targets) e verificar se o alvo `flight-api` aparece como **UP**. Se aparecer **DOWN**, o campo **Last Error** mostra o erro da última recolha.
2. Na [página de consultas](http://localhost:9090/query), executar `up{job="flight-api"}`. O valor 1 confirma a leitura do endpoint.
3. Depois de a VM1 receber a versão da API que expõe os relatórios, executar `flight_monitor_label_coverage_ratio{job="flight-api",window="latest",group="all"}`. A tabela identifica o modo e a versão de cada resultado. Uma série aparece quando o monitor tiver gravado o relatório do respetivo modo.

Para suspender a recolha e manter o histórico, executar `docker compose -f infra/monitoring/compose.yml stop`.

### Dashboard local de monitoring

O mesmo comando `docker compose -f infra/monitoring/compose.yml up -d` inicia o Grafana. Abrir o [dashboard de voos](http://localhost:3000/d/laia-flights) no computador onde corre o Docker. O acesso local é de leitura. O Compose carrega a fonte Prometheus e o dashboard guardados em `infra/monitoring/grafana/`.

Para analisar o modelo, escolher `sandbox` ou `live`, a janela `latest` ou `previous` e a versão. O filtro **Grupo** lista os grupos que têm dados no intervalo selecionado. Usar `all` para o resultado global, `origin/JFK` para uma origem ou `carrier/7` para uma companhia. O grupo aplica-se à cobertura, ao desempenho e à regra de queda de F1. O PSI e os alertas de distribuição referem-se ao conjunto de voos do modo, janela e versão.

O topo indica o estado da recolha, a última hora de recolha bem-sucedida e a última data de voo observada no intervalo. Os cartões de cobertura, F1 e recall usam a amostra disponível no fim do intervalo. Quando um novo dia ainda aguarda labels, os gráficos conservam o histórico e os cartões mostram a cobertura atual e a disponibilidade dos resultados desse dia.

A tabela **Desempenho por companhia e origem** mostra o estado de cada grupo para o modo, janela e versão selecionados. Selecionar um grupo na tabela abre os gráficos desse grupo. Um F1 baixo pode ficar sem alerta quando a diferença face à referência histórica do mesmo grupo é inferior ao limiar. O gráfico de PSI mostra na legenda a última medição disponível no intervalo.

Para explicar um alerta, selecionar o grupo e ler **Decisão de F1**. Cada linha compara a versão com a sua própria referência. Por exemplo, passar de 0,45 para 0,33 equivale a uma queda de 0,12 pontos de F1. Num subgrupo com dados suficientes, essa queda ultrapassa o limiar de 0,10. Quando a cobertura é baixa, faltam voos avaliados ou falta uma classe, a coluna **Decisão** indica o motivo e a queda fica por avaliar.

Para validar o deploy, começar pela cobertura de `sandbox` e comparar o valor com `groups.all.coverage` da mesma versão no relatório indicado pela data. Para observar o PSI, ativar o ensaio no monitor contínuo com `MONITOR_TRIAL_LATE_ALERT=1`. O painel marca o limiar experimental de 0,03 e o estado **Por avaliar** indica que o relatório ainda não executou a regra. **Dados insuficientes** indica que a regra ainda não tem observações suficientes para decidir.

Na validação com o avaliador, a v18 publicou um PSI de 0,03449 para os voos de `sandbox` de 31 de janeiro de 2024. O painel mostrou **Alerta** porque havia pelo menos 1 000 distâncias válidas e o PSI ultrapassou 0,03. A alteração na distribuição das distâncias e a queda do F1 são avaliadas por regras independentes.

### Executar o dashboard na VM1

O workflow de deployment copia a configuração de `infra/monitoring` para `~/.local/share/laia-monitoring` do utilizador do runner e arranca os dois serviços. Na VM1, o Prometheus acede à porta 8080 do anfitrião Docker. Para consultar o estado dos serviços:

```bash
docker ps --filter label=com.docker.compose.project=laia-monitoring
```

O Prometheus passa a recolher na VM1 mesmo quando o computador pessoal está desligado. O histórico desta instância começa na primeira recolha e fica no volume da VM1. Para consultar o Grafana a partir do computador com VPN e acesso SSH, abrir um túnel na PowerShell e manter essa sessão aberta enquanto se consulta o dashboard.

```powershell
ssh -N -L 127.0.0.1:3300:127.0.0.1:3000 admin@10.17.0.212
```

Abrir o [dashboard da VM1 pelo túnel](http://127.0.0.1:3300/d/laia-flights). Confirmar que **Recolha da API** mostra **UP** e comparar a série de PSI da versão selecionada com `/metrics/` da VM1. A porta local 3300 permite manter o Grafana de desenvolvimento na porta 3000.

---

## Tecnologias principais

Python 3.12 · scikit-learn · pandas · MLflow · FastAPI · Pydantic · Uvicorn · Docker · Docker Compose · GitHub Actions · GitHub Container Registry · pytest


<!-- trigger pipeline after CI/CD cleanup -->
