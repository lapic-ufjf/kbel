# Complete solutions

A constructor produces statements without the extract/search/disambiguate stages.

```python
from kbel import KBEL, Constructor

kbel = KBEL('wikidata', constructor=Constructor('llm', model=chat_model))
kbel = KBEL('wikidata', constructor=Constructor('mcp-agent', model=chat_model))
statements = list(kbel.construct(text))
```

| | `llm` | `mcp-agent` |
|---|---|---|
| Identifiers come from | the model's memory | searches on an MCP server |
| Calls per window | one | several (model and tools) |
| Cost | low | high |

In one run on a two-sentence paragraph with `openai/gpt-4.1`, `llm` took about 1,000 input tokens and 3 s, `mcp-agent` about 54,000 and 26 s. A single example is not a quality comparison.

## llm

A LangChain chat model reads the text and writes statements in the vocabulary of a base (Wikidata, DBpedia, ...). The base is **not queried**, so identifiers can be wrong or not exist.

```python
Constructor('llm', model=chat_model, vocabulary='DBpedia')
```

Long texts are split into **sliding windows**: whole sentences are packed into as few windows as possible, so a short text is a single call. Each later window receives the previous sentences as context to resolve references. Windows run concurrently.

| Option | Default | Meaning |
|---|---|---|
| `model` | | LangChain chat model; or `model_name`, `model_provider`, `model_endpoint`, `model_apikey`, `model_params` |
| `vocabulary` | the search plugin's name | `'wikidata'`, `'dbpedia'` or another name; required without a knowledge base |
| `iri_prefixes` | none | drop statements with other IRIs |
| `unit` | `'window'` | `'window'`, `'paragraph'` or `'sentence'` |
| `max_unit_words` | `750` | size limit of a window or paragraph |
| `overlap` | `2` | previous sentences given as context (at most a quarter of `max_unit_words` words) |
| `max_concurrency` | `8` | windows processed at once |
| `instructions` | none | extra guidance for the prompt |

The answer follows a schema mirroring KIF's `Statement` (values of type item, iri, string, text, external_id, time or quantity; value, some-value or no-value snaks). Invalid answers are dropped.

## mcp-agent

A LangChain agent searches entities and properties through an [MCP](https://modelcontextprotocol.io) server (by default the [Wikidata MCP](https://www.wikidata.org/wiki/Wikidata:MCP)) and then writes the statements. The model must support tool calling. The text goes to the model provider and search terms go to the MCP server.

```python
kbel = KBEL('wikidata', constructor=Constructor('mcp-agent', model=chat_model))
list(kbel.construct('Marie Curie was born in Warsaw.'))
kbel.constructor.traces      # per window: agent messages, statements, dropped
```

It takes the options of `llm` (`max_concurrency` defaults to 2, `max_unit_words` to 300) and:

| Option | Default | Meaning |
|---|---|---|
| `mcp_url` | the Wikidata MCP | a streamable HTTP MCP server |
| `connections` | none | servers in `MultiServerMCPClient` format |
| `tools` | none | LangChain tools instead of a server |
| `tool_names` | item and property search | or `'all'` (much more tokens); other servers keep all tools |
| `max_steps` | `25` | agent steps per window; beyond it the window yields nothing |
| `grounded` | `True` | drop Wikidata ids that no tool returned |
