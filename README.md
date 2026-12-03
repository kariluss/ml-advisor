# ML Advisor

Biblioteca Python modular para análise exploratória de dados, testes de
hipóteses estatísticas e geração de relatórios com recomendações de técnicas
de Machine Learning — usando **LLMs locais** via [Ollama](https://ollama.com/)
para garantir gratuidade, privacidade dos dados e reprodutibilidade.

> Trabalho de Conclusão de Curso — Ciência da Computação — Universidade Estadual do Ceará  
> Autor: Pedro Muniz de Castro e Silva
> Orientador: Gustavo Augusto Lima Campos

---

## Status do projeto

| Módulo | Descrição | Status |
|--------|-----------|--------|
| `utils/config` | Descoberta automática do host Ollama (WSL2/Windows) | ✅ Implementado |
| `agents/ollama_agent` | Cliente HTTP para o Ollama | ✅ Implementado |
| `core/data_analyzer` | Análise exploratória automatizada | ✅ Implementado |
| `core/hypothesis_tester` | Testes de hipóteses (scipy) | ✅ Implementado |
| `core/ml_recommender` | Recomendação de técnicas de ML | ✅ Implementado |
| `report/report_generator` | Geração de relatórios em Markdown | ✅ Implementado |

Legenda: ✅ concluído · 🚧 em andamento · 📋 planejado

---

## Sumário

- [Stack](#stack)
- [Pré-requisitos](#pré-requisitos)
- [Instalação](#instalação)
- [Uso rápido](#uso-rápido)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Documentação](#documentação)
- [Testes e qualidade de código](#testes-e-qualidade-de-código)
- [Licença](#licença)

---

## Stack

- **Python 3.12** (gerenciado via [uv](https://docs.astral.sh/uv/))
- **Análise de dados:** pandas, numpy, scipy, scikit-learn
- **Visualização:** matplotlib, seaborn
- **LLM local:** [Ollama](https://ollama.com/) com `mistral:7b-instruct-q4_K_M`
- **Notebooks:** Jupyter via VS Code
- **Qualidade:** pytest, black, flake8

---

## Pré-requisitos

O projeto foi desenvolvido e validado no seguinte ambiente:

- Windows 11 com **WSL2** (Ubuntu 22.04+)
- **Ollama** instalado no Windows, escutando em `0.0.0.0:11434`
- **uv** instalado dentro do WSL2
- **Git** configurado com chave SSH no GitHub

> ⚠️ **Hardware de referência:** Ryzen 5 5500, 16 GB RAM, GPU AMD RX 7600.
> O Ollama roda **em CPU** nessa configuração (o suporte a GPU AMD no WSL2 é
> experimental). Um modelo 7B quantizado (Q4) consome ~4,5 GB de RAM e gera
> ~3–6 tokens/s.

---

## Instalação

O setup completo (incluindo configuração da ponte WSL2 ↔ Ollama e solução
de problemas comuns) está documentado em [`docs/setup.md`](docs/setup.md).
Resumo dos passos:

```bash
# 1. Clonar o repositório
git clone git@github.com:kariluss/ml-advisor.git
cd ml-advisor

# 2. Sincronizar dependências (cria .venv automaticamente)
uv sync

# 3. Baixar o modelo no Windows (PowerShell)
# ollama pull mistral:7b-instruct-q4_K_M

# 4. Verificar que tudo está funcionando
uv run python examples/test_ollama.py
```

Se o passo 4 imprimir ✅ Tudo funcionando., o ambiente está pronto.

---
## Uso rápido
### Análise Exploratória da LLM com Notebook
Abra examples/eda_with_llm.ipynb no VS Code, selecione o kernel "ML Advisor (uv)" e execute as células. O notebook:

1. Gera um dataset sintético.
2. Produz um resumo estatístico com pandas.
3. Plota distribuições com seaborn.
4. Envia o resumo ao LLM local e imprime uma análise interpretativa.

Script de sanidade
```bash
uv run python examples/test_ollama.py
```
Verifica conexão com o Ollama, lista modelos disponíveis e testa uma
geração simples.

---
## Estrutura do repositório
```text
ml_advisor/
├── ml_advisor/              # Código-fonte da biblioteca
│   ├── core/                # Análise, testes de hipóteses, recomendação
│   ├── agents/              # Abstrações de agentes LLM (Ollama, etc.)
│   ├── report/              # Geração de relatórios
│   └── utils/               # Utilitários (config, carregamento, visualização)
├── examples/                # Notebooks e scripts de exemplo
├── tests/                   # Testes automatizados (pytest)
├── docs/                    # Documentação técnica e metodológica
│   ├── setup.md             # Roteiro de reprodução do ambiente
│   ├── architecture.md      # Arquitetura e decisões de projeto
│   └── decisions.md         # Catálogo de ADRs
├── pyproject.toml           # Manifesto do projeto e dependências
├── uv.lock                  # Lockfile de dependências
├── .flake8                  # Configuração do linter
├── .gitignore
└── README.md
```

---
## Documentação

- ```docs/setup.md``` — reprodução do ambiente do zero (Windows + WSL2 + Ollama + uv), com troubleshooting.
- ```docs/architecture.md``` — visão de arquitetura, diagrama de módulos e fluxo de dados.
- ```docs/decisions.md``` — catálogo de decisões técnicas (ADRs) com justificativa e base teórica.
