<div align="center">

# 🤖 Google ADK — Equivalente do Projeto LlamaIndex & CrewAI

### Os mesmos conceitos. Uma nova plataforma.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Google ADK](https://img.shields.io/badge/Google_ADK-Latest-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://adk.dev)
[![Gemini](https://img.shields.io/badge/Gemini-2.0_Flash-8E44AD?style=for-the-badge&logo=google&logoColor=white)](https://aistudio.google.com)
[![Gradio](https://img.shields.io/badge/Gradio-Interface-FF7C00?style=for-the-badge&logo=gradio&logoColor=white)](https://gradio.app)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](LICENSE)

</div>

---

## 📖 Sobre este Notebook

O [`google_adk_equivalente.ipynb`](./google_adk_equivalente.ipynb) é a **reimplementação completa do projeto `aula_5.ipynb`** usando o **Google ADK (Agent Development Kit)** — o framework oficial do Google para construção de agentes de IA com Gemini.

> **Objetivo:** Demonstrar que os conceitos aprendidos com LlamaIndex e CrewAI — `tools`, `agentes`, `hierarquia`, `manager`, `tasks` — são universais e se transferem diretamente para qualquer framework moderno de agentes, incluindo o ecossistema Google.

---

## 🗺️ Mapa de Equivalências

Este é o coração do notebook. Cada célula é um espelho direto do projeto original:

| Parte | Equivale a (original) | LlamaIndex / CrewAI | Google ADK |
|---|---|---|---|
| **1** — Setup | Aula 1 | `Groq(model=..., api_key=...)` | `model="gemini-2.0-flash"` |
| **2** — Tools | Aula 1 | `FunctionTool.from_defaults(fn=f)` | `tools=[f]` — função direta! |
| **3** — Agente Simples | Aula 1 | `FunctionAgent` | `LlmAgent` |
| **4** — Raciocínio Iterativo | Aula 3 | `ReActAgent` | `LlmAgent` (loop automático) |
| **5** — Sequencial | Aula 4 | `Process.sequential` | `SequentialAgent` |
| **6** — Hierarquia ⭐ | Aula 4 | `Process.hierarchical` + `manager_agent` | `LlmAgent(sub_agents=[...])` |
| **7** — Interface | Aula 5 | Gradio + CrewAI | Gradio + ADK |

---

## 🧠 Conceitos em Profundidade

---

### 🔧 Tools — Mais Simples no ADK

No LlamaIndex, funções precisam de um wrapper explícito. No ADK, **qualquer função Python já é uma tool** — o agente lê o `docstring` e os `type hints` automaticamente.

```python
# LlamaIndex — precisa de wrapper
ferramenta = FunctionTool.from_defaults(fn=calcular_engajamento)
agent = FunctionAgent(tools=[ferramenta], llm=llm)

# Google ADK — função direta, sem wrapper!
agente = LlmAgent(
    model="gemini-2.0-flash",
    tools=[calcular_engajamento],   # ← passa a função pura
)
```

---

### ⚔️ `FunctionAgent` vs `LlmAgent`

| Critério | LlamaIndex `FunctionAgent` | Google ADK `LlmAgent` |
|---|---|---|
| **Wrapper de tools** | Obrigatório (`FunctionTool`) | Desnecessário — função direta |
| **Personalidade** | Sem `instruction` direta | `instruction="Você é..."` |
| **Paralelismo** | `allow_parallel_tool_calls=True` | Automático pelo runtime |
| **Execução** | `await agent.run(prompt)` | `runner.run_async(...)` |
| **Raciocínio** | Implícito | Implícito (Gemini nativo) |

---

### ⚔️ `ReActAgent` vs `LlmAgent` (loop iterativo)

No LlamaIndex, o `ReActAgent` tornava o ciclo **Thought → Action → Observation** explícito e visível no verbose. No ADK, o `LlmAgent` faz o mesmo ciclo **automaticamente** via o runtime — menos verboso, mas igualmente poderoso.

```python
# LlamaIndex — ciclo ReAct explícito
agente = ReActAgent(tools=query_engine_tools, verbose=True)
# verbose mostra: Thought → Action: buscar() → Observation → Thought...

# Google ADK — ciclo automático, gerenciado pelo runtime
agente = LlmAgent(
    model="gemini-2.0-flash",
    tools=[buscar_arxiv],
    instruction="Se necessário, faça múltiplas buscas..."
    # O Gemini itera sozinho até chegar na resposta
)
```

---

### 🔄 `Process.sequential` vs `SequentialAgent`

Ambos executam agentes em **ordem fixa e determinística**, compartilhando o estado entre etapas. A diferença é o mecanismo de compartilhamento de estado:

```python
# Google ADK — SequentialAgent
# O output_key salva o resultado de cada agente no estado da sessão
agente_arxiv = LlmAgent(
    name="AgenteArxiv",
    tools=[buscar_arxiv],
    output_key="artigos_arxiv",   # ← salva no estado compartilhado
)

agente_web = LlmAgent(
    name="AgenteWeb",
    instruction="Com base nos artigos já encontrados: {artigos_arxiv}, busque mais...",
    # ↑ lê o estado do agente anterior via {output_key}
    output_key="artigos_web",
)

pipeline = SequentialAgent(
    name="Pipeline",
    sub_agents=[agente_arxiv, agente_web, agente_consolidador],  # ordem fixa!
)
```

```
Fluxo do SequentialAgent:

AgenteArxiv ──► AgenteWeb ──► AgenteConsolidador
    │               │                │
    ▼               ▼                ▼
 output_key      output_key      Resultado
"artigos_arxiv" "artigos_web"     final
```

---

### 👔 `Process.hierarchical` + `manager_agent` vs `LlmAgent(sub_agents=[...])`

Esta é a equivalência mais importante do notebook. O sistema hierárquico do CrewAI e o `LlmAgent` com `sub_agents` do ADK funcionam com a mesma lógica: **um agente coordenador decide dinamicamente quem chama e quando**.

```python
# ── CrewAI ────────────────────────────────────────────────────────
manager = Agent(
    role="Gerente do projeto",
    allow_delegation=True,   # ← habilita delegação
    llm=llm,
    # sem tools — só coordena
)
crew = Crew(
    agents=[agent_a, agent_b, agent_c],
    manager_agent=manager,
    process=Process.hierarchical,
)

# ── Google ADK ────────────────────────────────────────────────────
manager = LlmAgent(
    name="Manager",
    model="gemini-2.0-flash",
    instruction="Coordene os especialistas para...",
    sub_agents=[especialista_a, especialista_b, especialista_c],
    # ↑ sub_agents são automaticamente expostos como TOOLS para o manager!
    # É exatamente o allow_delegation=True do CrewAI
)
```

```
┌──────────────────────────────────────────────────────────────┐
│                      CREW HIERÁRQUICA (ADK)                  │
│                                                              │
│   User: "Pesquise artigos sobre Transformers"                │
│         │                                                    │
│         ▼                                                    │
│  ┌───────────────────────────────────────────┐               │
│  │  👔  MANAGER (LlmAgent)                   │               │
│  │  ─────────────────────────────────────    │               │
│  │  • Lê o objetivo                          │               │
│  │  • Decide quem chamar e em que ordem      │               │
│  │  • Chama sub_agents como se fossem tools  │               │
│  │  • Valida e consolida os resultados       │               │
│  └────────────┬──────────────────────────────┘               │
│               │  chama dinamicamente                         │
│       ┌───────┼─────────────────┐                            │
│       ▼       ▼                 ▼                            │
│  ┌─────────┐ ┌─────────┐ ┌──────────────┐                   │
│  │🔬 Esp.  │ │🌐 Esp.  │ │ ✅ Esp.       │                   │
│  │ arXiv   │ │  Web    │ │ Verificação  │                   │
│  │         │ │         │ │              │                   │
│  │tools:   │ │tools:   │ │tools:        │                   │
│  │buscar   │ │buscar   │ │verificar     │                   │
│  │_arxiv   │ │_web     │ │_artigo       │                   │
│  └─────────┘ └─────────┘ └──────────────┘                   │
│                       │                                      │
│                       ▼                                      │
│            👔 Manager consolida e retorna                    │
└──────────────────────────────────────────────────────────────┘
```

**Pontos-chave:**

1. **`sub_agents` viram tools automaticamente** — o manager não precisa de código especial para delegar
2. **Delegação dinâmica** — o manager (LLM) decide a ordem em tempo de execução
3. **Sem `allow_delegation`** — no ADK, basta passar `sub_agents=[]` e a delegação está ativa
4. **O manager não executa** — ele raciocina e coordena, igualzinho ao `manager_agent` do CrewAI

---

## 🏗️ Arquitetura do Projeto

```
┌───────────────────────────────────────────────────────────────┐
│                      INTERFACE GRADIO                         │
│  ┌──────────────────────────┐  ┌────────────────────────────┐ │
│  │  Aba 1: Pesquisa         │  │  Aba 2: Engajamento        │ │
│  │  de Artigos Científicos  │  │  em Redes Sociais          │ │
│  └────────────┬─────────────┘  └────────────┬───────────────┘ │
└───────────────┼──────────────────────────────┼────────────────┘
                │                              │
                ▼                              ▼
  ┌─────────────────────────────┐  ┌───────────────────────────┐
  │  LlmAgent (Manager)         │  │  LlmAgent (Simples)       │
  │  sub_agents=[               │  │  tools=[                  │
  │    EspecialistaArxiv,       │  │    calcular_engajamento   │
  │    EspecialistaWeb,         │  │  ]                        │
  │    EspecialistaVerificacao  │  │                           │
  │  ]                          │  │                           │
  └─────────────┬───────────────┘  └────────────┬──────────────┘
                │                               │
                └──────────────┬────────────────┘
                               ▼
               ┌───────────────────────────────┐
               │        GEMINI 2.0 FLASH       │
               │   (via Google AI Studio API)  │
               └───────────────────────────────┘
```

---

## 🆕 O que o ADK tem a mais

| Feature | Descrição |
|---|---|
| **`LoopAgent`** | Loop automatizado: escritor → crítico → revisa (sem equivalente direto no CrewAI) |
| **`ParallelAgent`** | Execução de sub-agentes em paralelo, nativa e explícita |
| **MCP nativo** | Model Context Protocol para integração de ferramentas externas |
| **`adk web`** | Interface visual para inspecionar e debugar o raciocínio do agente passo a passo |
| **`output_key`** | Estado compartilhado automático entre agentes sem código extra |
| **Gemini Live** | Streaming de áudio e vídeo com agentes em tempo real |
| **Deploy integrado** | Cloud Run, GKE e Vertex AI — do notebook para produção com um comando |

---

## ⚙️ Instalação

```bash
# Clone o repositório (se ainda não tiver)
git clone https://github.com/cleberfmodesto/llamaindex-agentes.git
cd llamaindex-agentes

# Ative o ambiente virtual
source .venv/bin/activate      # Linux / macOS
# .venv\Scripts\activate       # Windows

# Instale as dependências do ADK
pip install google-adk tavily-python arxiv python-dotenv gradio
```

### Variáveis de Ambiente

Adicione as chaves ao arquivo `.env` na raiz do projeto:

```env
GOOGLE_API_KEY=sua_chave_aqui
TAVILY_API_KEY=sua_chave_aqui
```

> **Obtenha suas chaves gratuitamente:**
> - **Google AI (Gemini):** [aistudio.google.com/apikey](https://aistudio.google.com/apikey) — Gemini 2.0 Flash gratuito
> - **Tavily:** [app.tavily.com](https://app.tavily.com) — busca web para agentes

---

## 🚀 Como Usar

```bash
# Abra o notebook
jupyter notebook google_adk_equivalente.ipynb
```

Execute as células em ordem — cada parte tem um bloco de teste que você pode rodar diretamente.

Para explorar o raciocínio do agente visualmente, instale o ADK CLI e rode:

```bash
adk web
```

---

## 📦 Dependências

```
google-adk
tavily-python
arxiv
gradio
python-dotenv
```

---

## 🔑 Glossário ADK

| Termo | Definição | Equivalente no projeto original |
|---|---|---|
| **`LlmAgent`** | Agente baseado em LLM — bloco fundamental do ADK | `FunctionAgent` / `ReActAgent` |
| **`SequentialAgent`** | Executa sub-agentes em ordem fixa | `Process.sequential` (CrewAI) |
| **`ParallelAgent`** | Executa sub-agentes em paralelo | *(sem equivalente direto)* |
| **`LoopAgent`** | Executa sub-agentes em loop até condição | *(sem equivalente direto)* |
| **`sub_agents`** | Lista de agentes que viram tools do manager | `agents=[]` na `Crew` hierárquica |
| **`instruction`** | Personalidade e papel do agente | `role` + `goal` + `backstory` (CrewAI) |
| **`output_key`** | Chave para salvar output no estado compartilhado | Contexto passado entre tasks (CrewAI) |
| **`InMemoryRunner`** | Runner local para testes e notebooks | `crew.kickoff_async()` |
| **`tools=[fn]`** | Funções Python passadas diretamente como tools | `FunctionTool.from_defaults(fn=fn)` |

---

<div align="center">

**Feito com 🤖, curiosidade e muito aprendizado**

*Google ADK · Gemini · Tavily · Gradio · Alura*

</div>
