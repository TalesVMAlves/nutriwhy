# nutriwhy

Código e dados do artigo *Compilar ou Recuperar? Uma Comparação entre LLM Wiki, RAG e CAG para
Assistentes de Nutrição Personalizada* (Rafael A. Andrade, Tales V. M. Alves — IMD/UFRN).

Comparamos LLM Wiki, RAG, CAG, Grep e closed-book respondendo perguntas sobre o histórico
alimentar de 6 personas sintéticas, ao longo de 8 semanas.

## Rodando

Precisa de Python 3.12 e [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run python -m bench.pipeline --mock   # experimento inteiro com LLM falso, sem custo
```

Para usar os modelos de verdade, copie `.env.example` para `.env` e preencha as chaves. O
gerador local roda no Ollama (`ollama pull llama3.2:3b`).

```bash
uv run python -m bench.pipeline --stages data questions index wiki
uv run python -m bench.pipeline --stages test judge analysis
```

Modelos e parâmetros ficam em `config/`. O limite de gasto é `budget_usd` em `config/run.yaml`.

## Estrutura

- `data/`: personas, ledgers (gabarito), perguntas e corpus de referência (TACO e Guia
  Alimentar convertidos; os PDFs originais não estão no repositório)
- `src/bench/`: geração de dados, métodos, juiz e análise
- `results/`: estatísticas, figuras e a amostra de calibração humana
- `docs/`: formato dos dados e rubrica do juiz
