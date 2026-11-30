<div align="center">

![thumbnail](thumb.png)

# 🤖 Multi-Agent Systems with LlamaIndex & CrewAI

### Da função Python a sistemas de IA autônomos com hierarquia, delegação e raciocínio iterativo

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![LlamaIndex](https://img.shields.io/badge/LlamaIndex-Latest-7C3AED?style=for-the-badge&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI+PHBhdGggZmlsbD0id2hpdGUiIGQ9Ik0xMiAyQzYuNDggMiAyIDYuNDggMiAxMnM0LjQ4IDEwIDEwIDEwIDEwLTQuNDggMTAtMTBTMTcuNTIgMiAxMiAyeiIvPjwvc3ZnPg==&logoColor=white)](https://llamaindex.ai)
[![CrewAI](https://img.shields.io/badge/CrewAI-Latest-F97316?style=for-the-badge&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI+PHBhdGggZmlsbD0id2hpdGUiIGQ9Ik0xMiAyQzYuNDggMiAyIDYuNDggMiAxMnM0LjQ4IDEwIDEwIDEwIDEwLTQuNDggMTAtMTBTMTcuNTIgMiAxMiAyeiIvPjwvc3ZnPg==&logoColor=white)](https://crewai.com)
[![Groq](https://img.shields.io/badge/Groq-API-F55036?style=for-the-badge&logo=groq&logoColor=white)](https://groq.com)
[![Gradio](https://img.shields.io/badge/Gradio-Interface-FF7C00?style=for-the-badge&logo=gradio&logoColor=white)](https://gradio.app)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](LICENSE)

</div>

---

## ✨ Sobre o Projeto

Este repositório documenta a construção progressiva de um **sistema multi-agente de pesquisa científica** — partindo de uma única função Python e evoluindo até uma equipe autônoma de agentes com hierarquia, delegação dinâmica e interface web.

> **Domínio do problema:** Pesquisa automatizada de artigos científicos (arXiv + Web) com análise de engajamento em redes sociais, exposta via interface Gradio.

A jornada cobre dois dos frameworks mais relevantes de IA em produção:

| Framework | Papel neste projeto |
|---|---|
| **LlamaIndex** | Orquestração de agentes, bases vetoriais e raciocínio iterativo |
| **CrewAI** | Coordenação de times de agentes com hierarquia e delegação |

---

## 🗺️ Arquitetura da Jornada

```
╔══════════════════════════════════════════════════════════════╗
║                     EVOLUÇÃO DO PROJETO                      ║
╠══════╦══════════╦══════════╦═══════════════╦════════════════╣
║ Aula ║    1     ║    2     ║       3       ║   4  →  5      ║
╠══════╬══════════╬══════════╬═══════════════╬════════════════╣
║      ║ Agente   ║ Pesquisa ║  Multi-Agent  ║ Hierarquia  +  ║
║      ║   de     ║ Web  +   ║  ReActAgent   ║  Manager   +   ║
║      ║ Funções  ║ Vetorial ║               ║  Interface     ║
╠══════╬══════════╬══════════╬═══════════════╬════════════════╣
║Stack ║LlamaIndex║ Tavily + ║  LlamaIndex   ║ CrewAI +       ║
║      ║  Groq    ║HuggFace  ║   + arXiv     ║ Gradio         ║
╚══════╩══════════╩══════════╩═══════════════╩════════════════╝
```

---

## 🧠 Conceitos em Profundidade

> Esta seção é o coração do projeto — entenda as diferenças técnicas reais entre cada abordagem.

---

### 🔧 `FunctionTool` — A Base de Tudo

Qualquer função Python pode se tornar uma ferramenta de agente. O LlamaIndex extrai o **schema** automaticamente a partir do *docstring* e dos *type hints* — sem configuração manual.

```python
from llama_index.core.tools import FunctionTool

def calcular_engajamento(curtidas: int, comentarios: int,
                         compartilhamentos: int, seguidores: int) -> str:
    """Calcula o engajamento total e a taxa de engajamento de uma postagem."""
    total = curtidas + comentarios + compartilhamentos
    taxa  = (total / seguidores) * 100 if seguidores > 0 else 0
    return f"Engajamento total: {total} | Taxa: {round(taxa, 2)}%"

# O LlamaIndex lê o docstring e os tipos → gera o schema da tool automaticamente
ferramenta = FunctionTool.from_defaults(fn=calcular_engajamento)
```

---

### ⚔️ `FunctionAgent` vs `ReActAgent` — Qual usar e quando?

> Ambos usam ferramentas. A diferença está em **como raciocinam** antes de agir.

```
╔══════════════════════════════╦═══════════════════════════════════════╗
║        FunctionAgent         ║             ReActAgent                ║
╠══════════════════════════════╬═══════════════════════════════════════╣
║ Prompt do usuário            ║ Prompt do usuário                     ║
║         │                    ║         │                             ║
║         ▼                    ║         ▼                             ║
║ LLM decide tools em 1 passo  ║ Thought: "Preciso buscar..."          ║
║         │                    ║         │                             ║
║         ▼                    ║         ▼                             ║
║ Chama tools [em paralelo ✓]  ║ Action:  buscar_artigos("IA")         ║
║         │                    ║         │                             ║
║         ▼                    ║         ▼                             ║
║ Resultado → LLM → Resposta   ║ Observation: "Encontrei 5 artigos"    ║
║                              ║         │                             ║
║                              ║         ▼                             ║
║                              ║ Thought: "Agora vou filtrar..."       ║
║                              ║         │   (loop até concluir)       ║
║                              ║         ▼                             ║
║                              ║      Resposta final                   ║
╚══════════════════════════════╩═══════════════════════════════════════╝
```

| Critério | `FunctionAgent` | `ReActAgent` |
|---|---|---|
| **Estratégia** | *Function calling* direto via API | Ciclo iterativo: **Reason → Act → Observe** |
| **Raciocínio** | Implícito — delegado ao LLM | Explícito — o agente "pensa em voz alta" |
| **Transparência** | Menor | Maior — cada etapa visível no verbose |
| **Paralelismo** | ✅ `allow_parallel_tool_calls=True` | ❌ Uma tool por ciclo |
| **Loops** | ❌ Decisão única | ✅ Itera até chegar à resposta certa |
| **Uso ideal** | Tarefas simples e diretas | Raciocínio multi-etapas e encadeado |
| **Exemplo neste projeto** | Cálculo de engajamento (Aula 1) | Q&A sobre PDFs (Aula 3 e 5) |

```python
# FunctionAgent — rápido, paralelo, direto
agent = FunctionAgent(
    tools=[ferramenta],
    llm=llm,
    allow_parallel_tool_calls=True,  # ← chama múltiplas tools ao mesmo tempo
)

# ReActAgent — iterativo, transparente, robusto
agente = ReActAgent(
    tools=query_engine_tools,
    verbose=True,  # ← mostra cada Thought → Action → Observation
)
```

---

### 🔍 `QueryEngineTool` — Transformando Documentos em Conhecimento

O LlamaIndex converte uma base vetorial em uma ferramenta que o agente pode consultar em linguagem natural, como se fosse um banco de dados semântico.

```python
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.tools import QueryEngineTool

# 1. Carrega PDFs e gera embeddings semânticos (multilíngue, leve e eficiente)
embed_model = HuggingFaceEmbedding(model_name="intfloat/multilingual-e5-small")
artigo = SimpleDirectoryReader(input_files=["artigo.pdf"]).load_data()
index  = VectorStoreIndex.from_documents(artigo, embed_model=embed_model)

# 2. Converte o índice em ferramenta de agente
tool_artigo = QueryEngineTool.from_defaults(
    query_engine=index.as_query_engine(llm=llm_rapido),
    name="consultar_artigo",
    description="Consulta artigos científicos sobre IA em redes sociais.",
)
# O agente agora pode perguntar em português e receber respostas do PDF
```

---

### 👔 `Process.hierarchical` — O Manager que Pensa por Conta Própria

O grande diferencial do modo hierárquico: **o manager não executa — ele coordena**. Ele usa o LLM para raciocinar sobre o objetivo, decidir quem faz o quê, e validar os resultados antes de consolidar.

```
┌──────────────────────────────────────────────────────────────┐
│                      CREW HIERÁRQUICA                        │
│                                                              │
│   User: "Pesquise artigos sobre Transformers"                │
│         │                                                    │
│         ▼                                                    │
│  ┌──────────────────────────────────────┐                    │
│  │  👔  MANAGER AGENT                   │                    │
│  │  ─────────────────────────────────   │                    │
│  │  • Lê o objetivo global              │                    │
│  │  • Analisa quais tasks precisam ser  │                    │
│  │    feitas e em que ordem             │                    │
│  │  • Delega dinamicamente              │                    │
│  │  • Valida cada resultado             │                    │
│  │  • Pode pedir revisões               │                    │
│  │  • allow_delegation = True  ← chave  │                    │
│  │  • Sem tools — só raciocínio         │                    │
│  └────────────┬─────────────────────────┘                    │
│               │  delega em tempo de execução                 │
│       ┌───────┼─────────────────┐                            │
│       ▼       ▼                 ▼                            │
│  ┌─────────┐ ┌─────────┐ ┌──────────────┐                   │
│  │🔬 Agent │ │🌐 Agent │ │ ✅ Agent      │                   │
│  │  arXiv  │ │  Web    │ │ Verificação  │                   │
│  │         │ │         │ │              │                   │
│  │tools:   │ │tools:   │ │tools:        │                   │
│  │ arxiv   │ │ tavily  │ │ tavily       │                   │
│  └────┬────┘ └────┬────┘ └──────┬───────┘                   │
│       └───────────┴─────────────┘                            │
│                       │                                      │
│                       ▼                                      │
│            👔 Manager consolida e retorna                    │
└──────────────────────────────────────────────────────────────┘
```

**Por que o manager não tem `tools`?**

Porque ele não precisa *fazer* — ele precisa *coordenar*. Seu poder está no LLM: ele lê o contexto, avalia resultados, pede revisões e sintetiza tudo em uma resposta coesa.

```python
manager = Agent(
    role="Gerente do projeto",
    goal="Garantir pesquisa científica de alta qualidade",
    backstory="Gerente experiente que coordena equipes de pesquisa.",
    allow_delegation=True,   # ← OBRIGATÓRIO — sem isso, não há hierarquia
    llm=llm,
    # Sem 'tools' — o manager não executa, ele orquestra
)

crew = Crew(
    agents=[agent_arxiv, agent_web, agent_verificacao],  # especialistas
    tasks=[task_arxiv, task_web, task_verificacao],
    manager_agent=manager,          # ← passado separado dos agents
    process=Process.hierarchical,   # ← ativa o modo hierárquico
)
```

---

### 🔄 `Process.sequential` vs `Process.hierarchical`

```
Process.sequential              Process.hierarchical
──────────────────              ────────────────────

Você define a ordem:            O Manager decide a ordem:

Task 1 ──► Task 2 ──► Task 3   User Input
  │            │           │        │
  ▼            ▼           ▼        ▼
Agent A     Agent B     Agent C   Manager (LLM)
                                   ├──► Agent A ou B ou C?
                                   ├──► Em que ordem?
                                   ├──► Resultado ok? Ou revisa?
                                   └──► Consolida resposta final
```

| Critério | `sequential` | `hierarchical` |
|---|---|---|
| **Quem define o fluxo** | Você (ordem das tasks na lista) | O LLM do manager |
| **Ordem de execução** | Fixa e pré-definida | Dinâmica — decidida em runtime |
| **Adaptação ao resultado** | ❌ Segue o script independente | ✅ Reagenda e pede revisões |
| **Manager** | ❌ Não existe | ✅ Obrigatório e ativo |
| **Transparência do fluxo** | Alta — você sabe exatamente o que vai acontecer | Média — o manager decide |
| **Uso ideal** | Pipelines lineares e previsíveis | Problemas complexos com dependências dinâmicas |

---

## 🏗️ Arquitetura Final do Projeto

```
┌──────────────────────────────────────────────────────────────┐
│                      INTERFACE GRADIO                        │
│  ┌─────────────────────────┐  ┌───────────────────────────┐  │
│  │  Aba 1: Pesquisa        │  │  Aba 2: Q&A em Documentos │  │
│  │  de Artigos Científicos │  │                           │  │
│  └───────────┬─────────────┘  └────────────┬──────────────┘  │
└──────────────┼──────────────────────────────┼────────────────┘
               │                              │
               ▼                              ▼
  ┌────────────────────────┐    ┌─────────────────────────────┐
  │      CrewAI            │    │         LlamaIndex          │
  │  Process.hierarchical  │    │         ReActAgent          │
  │  ──────────────────    │    │  ─────────────────────────  │
  │  Manager Agent         │    │  QueryEngineTool (5 PDFs)   │
  │  ├─► Agent arXiv       │    │  VectorStoreIndex           │
  │  ├─► Agent Web         │    │  HuggingFace Embeddings     │
  │  └─► Agent Verificação │    │  (multilingual-e5-small)    │
  └────────────┬───────────┘    └────────────┬────────────────┘
               │                             │
               └──────────────┬──────────────┘
                              ▼
              ┌───────────────────────────────┐
              │          GROQ API             │
              │  gpt-oss-120b  ← principal    │
              │  gpt-oss-20b   ← query engine │
              └───────────────────────────────┘
```

---

## 📚 Jornada de Aprendizado — Aula a Aula

<details open>
<summary><strong>🔧 Aula 1 — Agente de Funções com LlamaIndex</strong></summary>

**O que aprendi:** Como qualquer função Python vira uma ferramenta de agente usando `FunctionTool`, e como o `FunctionAgent` decide quando e como chamá-la.

```python
from llama_index.core.tools import FunctionTool
from llama_index.core.agent import FunctionAgent
from llama_index.llms.groq import Groq

llm = Groq(model="openai/gpt-oss-120b", api_key=groq_key)

ferramenta = FunctionTool.from_defaults(fn=calcular_engajamento)

agent = FunctionAgent(
    tools=[ferramenta],
    llm=llm,
    allow_parallel_tool_calls=True,
)

response = await agent.run("Qual o engajamento com 150 curtidas e 2000 seguidores?")
```

</details>

---

<details open>
<summary><strong>🔍 Aula 2 — Pesquisa na Web + Base Vetorial</strong></summary>

**O que aprendi:** Como integrar ferramentas de terceiros (Tavily) e criar uma base de conhecimento semântico com embeddings locais e gratuitos do HuggingFace.

```python
from llama_index.tools.tavily_research import TavilyToolSpec
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex

# Ferramenta de busca na web — retorna URLs e conteúdo relevante
tavily = TavilyToolSpec(api_key=tavily_key)

# Base vetorial local — embeddings multilíngues, leve e sem custo de API
embed_model = HuggingFaceEmbedding(model_name="intfloat/multilingual-e5-small")
index = VectorStoreIndex.from_documents(
    SimpleDirectoryReader(input_files=["artigo.pdf"]).load_data(),
    embed_model=embed_model,
)
```

</details>

---

<details open>
<summary><strong>🤖 Aula 3 — Multi-Agentes com ReActAgent</strong></summary>

**O que aprendi:** Como converter índices vetoriais em ferramentas com `QueryEngineTool` e usar o `ReActAgent` para raciocinar em múltiplas etapas sobre documentos.

```python
from llama_index.core.tools import QueryEngineTool
from llama_index.core.agent import ReActAgent

# Cada PDF vira uma ferramenta consultável em linguagem natural
tool_artigo = QueryEngineTool.from_defaults(
    query_engine=index.as_query_engine(llm=llm_rapido),
    name="consultar_artigo",
    description="Consulta artigos científicos sobre IA em redes sociais.",
)

# ReActAgent itera: Thought → Action → Observation → Thought → ...
agente = ReActAgent(tools=[tool_artigo, ...], verbose=True)
response = await agente.run("Quais são os principais desafios da IA nas redes sociais?")
```

</details>

---

<details open>
<summary><strong>👔 Aula 4 — CrewAI: Hierarquias, Manager e Delegação</strong></summary>

**O que aprendi:** Como montar times de agentes especializados com um manager que coordena dinamicamente — sem precisar definir manualmente quem faz o quê.

```python
from crewai import Agent, Task, Crew, Process

# Especialistas com ferramentas específicas
agent_arxiv = Agent(role="Pesquisador arXiv", tools=[tool_arxiv, tool_baixar], llm=llm, ...)
agent_web   = Agent(role="Pesquisador Web",   tools=[*tools_tavily], llm=llm, ...)
agent_verif = Agent(role="Verificador",       tools=[*tools_tavily], llm=llm, ...)

# Manager — raciocínio puro, sem tools, só coordenação
manager = Agent(
    role="Gerente do projeto",
    allow_delegation=True,   # ← habilita o poder de delegar
    llm=llm,
)

crew = Crew(
    agents=[agent_arxiv, agent_web, agent_verif],
    tasks=[task_arxiv, task_web, task_verif],
    manager_agent=manager,
    process=Process.hierarchical,  # ← o manager decide tudo em runtime
)

result = await crew.kickoff_async()
```

</details>

---

<details open>
<summary><strong>🖥️ Aula 5 — Interface Gradio com Dois Agentes</strong></summary>

**O que aprendi:** Como expor sistemas multi-agente em uma interface web interativa, com abas independentes usando tecnologias diferentes por baixo.

```python
import gradio as gr

# Aba 1 — CrewAI hierárquica para pesquisa de artigos
# Aba 2 — LlamaIndex ReActAgent para Q&A em documentos
app = gr.TabbedInterface(
    interface_list=[pesquisa_interface, qa_interface],
    tab_names=["Pesquisa de Artigos", "Pesquisa em documentos"],
)
app.launch()
```

| Aba | Stack | Estratégia |
|---|---|---|
| **Pesquisa de Artigos** | CrewAI + `Process.hierarchical` | Manager delega para 3 agentes especializados |
| **Q&A em Documentos** | LlamaIndex + `ReActAgent` | Raciocínio iterativo sobre 5 PDFs indexados |

</details>

---

## 🔑 Glossário Técnico

| Termo | O que é | Por que importa |
|---|---|---|
| **`FunctionTool`** | Wrapper que transforma função Python em tool de agente | O LLM lê o schema e sabe quando e como chamar |
| **`FunctionAgent`** | Agente com *function calling* direto da API | Rápido, paralelo, ideal para tarefas simples |
| **`ReActAgent`** | Agente com loop Reason → Act → Observe | Transparente, robusto, ideal para raciocínio complexo |
| **`QueryEngineTool`** | Converte índice vetorial em tool de agente | Permite perguntas em linguagem natural sobre documentos |
| **`VectorStoreIndex`** | Base de dados vetorial para busca semântica | Encontra contexto relevante nos PDFs por similaridade |
| **`HuggingFaceEmbedding`** | Modelo de embeddings local e gratuito | Sem custo de API, multilíngue, roda offline |
| **`Agent` (CrewAI)** | Especialista com `role`, `goal`, `backstory` e `tools` | Personalidade e foco definem a qualidade do output |
| **`Task` (CrewAI)** | Tarefa com `description` e `expected_output` | O agente sabe exatamente o que entregar |
| **`Crew`** | Time de agentes com objetivo comum | Orquestra colaboração entre especialistas |
| **`Process.sequential`** | Fluxo fixo — Task 1 → Task 2 → Task 3 | Previsível, bom para pipelines lineares |
| **`Process.hierarchical`** | Fluxo dinâmico gerenciado por LLM | Adaptável, bom para problemas complexos |
| **`manager_agent`** | Agente coordenador sem tools | Raciocina, delega, valida e consolida |
| **`allow_delegation`** | Flag que ativa a capacidade de delegar | Obrigatório no manager hierárquico |
| **`kickoff_async()`** | Inicia a crew de forma assíncrona | Compatível com interfaces async (Gradio, FastAPI) |
| **`TavilyToolSpec`** | Tool pronta para busca na web | Retorna conteúdo real de URLs em segundos |

---

## ⚙️ Instalação

```bash
# Clone o repositório
git clone https://github.com/cleberfmodesto/llamaindex-agentes.git
cd llamaindex-agentes

# Crie e ative o ambiente virtual
python -m venv .venv
source .venv/bin/activate      # Linux / macOS
# .venv\Scripts\activate       # Windows

# Instale as dependências
pip install -r requirements.txt
```

### Variáveis de Ambiente

Crie um arquivo `.env` na raiz do projeto:

```env
GROQ_API_KEY=sua_chave_aqui
TAVILY_API_KEY=sua_chave_aqui
```

> **Obtenha suas chaves gratuitamente:**
> - **Groq:** [console.groq.com/keys](https://console.groq.com/keys) — LLM ultrarrápido e gratuito
> - **Tavily:** [app.tavily.com](https://app.tavily.com) — busca web para agentes

---

## 🚀 Como Usar

```bash
# Explore o notebook completo (recomendado)
jupyter notebook aula_5.ipynb

# Ou rode o app Gradio diretamente (última célula do notebook)
# app.launch()
```

---

<div align="center">

**Feito com 🤖, curiosidade e muito aprendizado**

*LlamaIndex · CrewAI · Groq · HuggingFace · Tavily · Gradio · Alura*

</div>
