# `classifier.py` – Deep Dive

> **File:** `llm-classifier/classifier.py`  
> **Purpose:** Contains all machine-learning logic, hierarchy loading, text splitting, and classification.

---

## Table of Contents

1. [Module-Level Code](#1-module-level-code)
   - [Imports](#11-imports)
   - [Logging Setup](#12-logging-setup)
   - [Constants & Configuration](#13-constants--configuration)
2. [Class: `EconomicClassifier`](#2-class-economicclassifier)
   - [Constructor `__init__`](#21-constructor-__init__)
   - [Method `_fetch_hierarchy`](#22-method-_fetch_hierarchy)
   - [Method `_parse_hierarchy_xml`](#23-method-_parse_hierarchy_xml)
   - [Method `split_text`](#24-method-split_text)
   - [Method `classify`](#25-method-classify)
   - [Method `_classify_level`](#26-method-_classify_level)
3. [Data Structures](#3-data-structures)
4. [Key Python Concepts Used](#4-key-python-concepts-used)

---

## 1. Module-Level Code

### 1.1 Imports

```python
from transformers import pipeline
import torch
from collections import defaultdict
from typing import List, Dict, Any, Optional
import requests
from xml.etree import ElementTree as ET
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
import logging
import logging.handlers
from datetime import datetime
```

| Import | Why it is used |
|---|---|
| `transformers.pipeline` | Loads the pre-trained DeBERTa zero-shot classification model from HuggingFace |
| `torch` | PyTorch – detects GPU availability and sets the tensor data type |
| `collections.defaultdict` | A dictionary that returns a default value (0.0) for missing keys – used to accumulate scores |
| `typing` | Type hints (`List`, `Dict`, `Any`) make the code self-documenting and IDE-friendly |
| `requests` | Makes the HTTPS call to the Agentstore API |
| `xml.etree.ElementTree` | Parses the XML response from Agentstore |
| `langchain_text_splitters` | Splits long documents into overlapping chunks |
| `os` | File-system operations (path joining, existence checks, `makedirs`) |
| `logging` / `logging.handlers` | Python's built-in structured logging framework |

---

### 1.2 Logging Setup

```python
LOG_DIR = os.environ.get("LOG_DIR", os.path.join(os.path.dirname(__file__), "logs"))
os.makedirs(LOG_DIR, exist_ok=True)

def _setup_logger(name: str = "classifier") -> logging.Logger:
    ...
```

#### `_setup_logger(name)` – Module-level function

| Aspect | Detail |
|---|---|
| **Purpose** | Creates (or retrieves) a named logger that writes to both a rotating file and stdout |
| **Parameters** | `name` – the logger name (e.g. `"classifier"`, `"main"`) |
| **Returns** | A configured `logging.Logger` instance |
| **Guard clause** | `if logger.handlers: return logger` – prevents duplicate handlers if called twice |

**Two handlers are attached:**

1. **`TimedRotatingFileHandler`** – writes to `logs/classifier.log`, rotates at midnight, keeps 14 days of history.
2. **`StreamHandler`** – mirrors `INFO` and above to stdout so `docker logs` still works.

**Log format:**
```
2026-04-29T05:52:55  INFO      classifier  Loading model on GPU...
│                    │         │           └─ message
│                    │         └─ logger name
│                    └─ level (padded to 8 chars)
└─ timestamp (ISO-8601)
```

> **Python concept – named loggers:** `logging.getLogger(name)` always returns the *same* object for the same name, so `_setup_logger("main")` in `main.py` and `_setup_logger("classifier")` in `classifier.py` produce two independent loggers that both write to the same file.

---

### 1.3 Constants & Configuration

```python
AGENTSTORE_URL = "https://agentstore.idoldemos.net:9150/action=Query..."

_DOCKER_CERT = "/usr/local/share/ca-certificates/agentstore.crt"
_LOCAL_CERT  = os.path.join(os.path.dirname(__file__), "ssl", "agentstore.crt")
SSL_CERT_PATH = (
    os.environ.get("AGENTSTORE_SSL_CERT")
    or (_DOCKER_CERT if os.path.exists(_DOCKER_CERT) else None)
    or (_LOCAL_CERT  if os.path.exists(_LOCAL_CERT)  else None)
    or True
)

LOCAL_XML_FALLBACK = os.environ.get(
    "AGENTSTORE_LOCAL_XML",
    os.path.join(os.path.dirname(__file__), "idx", "agentstore.xml"),
)
```

#### SSL Certificate Resolution (priority order)

```
1. AGENTSTORE_SSL_CERT env var  ← explicit override
2. /usr/local/share/ca-certificates/agentstore.crt  ← inside Docker
3. ./ssl/agentstore.crt  ← local development
4. True  ← use the OS system CA bundle
```

> **Python concept – short-circuit `or`:** Python evaluates `a or b or c` left-to-right and returns the first *truthy* value. `None` and `False` are falsy; a non-empty string or `True` is truthy. This is a compact way to express a priority chain.

> **Python concept – `os.path.dirname(__file__)`:** `__file__` is a special variable that holds the path of the current Python file. `dirname` strips the filename, giving the directory. This makes paths relative to the source file rather than the working directory.

---

## 2. Class: `EconomicClassifier`

```python
class EconomicClassifier:
    def __init__(self, model_name: str = "MoritzLaurer/deberta-v3-large-zeroshot-v1.1-all-33"):
        ...
```

This is the **central class** of the application. It encapsulates:
- The loaded ML model
- The classification hierarchy
- All logic for splitting, classifying, and recursing through the hierarchy

---

### 2.1 Constructor `__init__`

```python
def __init__(self, model_name: str = "MoritzLaurer/deberta-v3-large-zeroshot-v1.1-all-33"):
    self.device = 0 if torch.cuda.is_available() else -1
    self.classifier = pipeline("zero-shot-classification", ...)
    self.hierarchy = self._fetch_hierarchy()
```

| Step | What happens |
|---|---|
| `torch.cuda.is_available()` | Checks if a CUDA-capable GPU is present. Returns `True`/`False`. |
| `self.device = 0 or -1` | HuggingFace convention: `0` = first GPU, `-1` = CPU |
| `pipeline(...)` | Downloads (or loads from cache) the DeBERTa model and wraps it in a convenient callable |
| `torch_dtype=torch.bfloat16` | Uses 16-bit brain float precision – halves memory usage with minimal accuracy loss |
| `self._fetch_hierarchy()` | Calls the private method to load the category tree (see §2.2) |

> **Python concept – instance attributes:** `self.device`, `self.classifier`, `self.hierarchy` are **instance attributes** – each `EconomicClassifier` object has its own copy. They are set in `__init__` and used by all other methods.

> **Python concept – default parameter values:** `model_name: str = "..."` means the caller can omit this argument and the default model will be used. The type hint `str` documents what type is expected.

---

### 2.2 Method `_fetch_hierarchy`

```python
def _fetch_hierarchy(self) -> Dict[str, Any]:
```

**Return type:** `Dict[str, Any]` – a nested dictionary representing the category tree.

**Algorithm:**

```
1. Try HTTPS GET to Agentstore API
   ├── Success → parse XML → return hierarchy dict
   └── Failure → log warning → continue to step 2

2. Try reading local XML file
   ├── Success → parse XML → return hierarchy dict
   └── Failure → log error → continue to step 3

3. Return empty dict {} (classification will produce no results)
```

**Why the underscore prefix `_`?**  
By convention, a leading underscore means the method is **private** – it is an implementation detail not intended to be called from outside the class. Python does not enforce this, but it signals intent to other developers.

**Exception handling pattern:**

```python
try:
    resp = requests.get(AGENTSTORE_URL, timeout=10, verify=SSL_CERT_PATH)
    resp.raise_for_status()   # raises HTTPError for 4xx/5xx responses
    ...
except Exception as exc:
    log.warning("...", exc)
```

`except Exception as exc` catches *any* exception (network error, timeout, SSL error, HTTP error) and stores it in `exc` so it can be logged. The code then gracefully falls back rather than crashing.

---

### 2.3 Method `_parse_hierarchy_xml`

```python
def _parse_hierarchy_xml(self, xml_text: str) -> Dict[str, Any]:
```

**Input:** Raw XML string (either from the API or the local file).  
**Output:** Nested dictionary, e.g.:

```python
{
    "Economic Policies And Strategies": {
        "Future Economic Policies And Strategies": {
            "Digital Economy": {}   # empty dict = leaf node
        }
    },
    "Government Agency": {
        "Monetary Authority of Singapore": {
            "Monetary Policy": {}
        }
    }
}
```

**How it builds the nested dict:**

```python
node = hierarchy          # start at the root
for tier in tiers:        # e.g. ["Government Agency", "MAS", "Monetary Policy"]
    if tier not in node:
        node[tier] = {}   # create the node if it doesn't exist
    node = node[tier]     # move one level deeper
```

This is a classic **tree-building** pattern using a mutable reference (`node`) that walks down the dictionary.

**XML parsing with namespaces:**

```python
ns = {"autn": "http://schemas.autonomy.com/aci/"}
root.findall(".//autn:hit", ns)
```

The Agentstore XML uses the `autn:` namespace prefix. `ElementTree` requires you to declare the namespace mapping explicitly.

---

### 2.4 Method `split_text`

```python
def split_text(self, text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
```

**Why split text?**  
Transformer models have a maximum input length (typically 512 tokens). Long documents must be broken into smaller pieces.

**`RecursiveCharacterTextSplitter`** tries to split on natural boundaries in order:
1. `"\n\n"` – paragraph breaks (preferred)
2. `"\n"` – line breaks
3. `". "` – sentence ends
4. `" "` – word boundaries
5. `""` – character-by-character (last resort)

**Overlap:** Each chunk shares 200 characters with the next. This prevents a sentence that straddles a boundary from being missed entirely.

---

### 2.5 Method `classify`

```python
def classify(self, text: str, threshold: float = 0.25) -> List[Dict]:
```

**Public entry point** for classifying a document.

| Step | Code | Purpose |
|---|---|---|
| Guard | `if not text or len(text) < 100` | Skip trivially short inputs |
| Split | `self.split_text(text)` | Break document into chunks |
| Recurse | `self._classify_level(chunks, self.hierarchy, [], threshold)` | Walk the hierarchy |
| Sort | `results.sort(key=lambda x: x["score"], reverse=True)` | Best results first |
| Truncate | `results[:50]` | Return at most 50 predictions |

**Return value** – list of dicts:

```python
[
    {"path": "Government Agency > MAS > Monetary Policy", "score": 0.7254, "leaf": True},
    {"path": "Economic Policies And Strategies",          "score": 0.9975, "leaf": False},
    ...
]
```

> **Python concept – lambda:** `lambda x: x["score"]` is an anonymous (unnamed) function that takes one argument `x` and returns `x["score"]`. It is used here as the sort key.

---

### 2.6 Method `_classify_level`

```python
def _classify_level(
    self,
    chunks: List[str],
    node: Dict[str, Any],
    path: List[str],
    threshold: float,
) -> List[Dict]:
```

This is the **recursive heart** of the classifier.

**Parameters:**

| Parameter | Type | Description |
|---|---|---|
| `chunks` | `List[str]` | Text chunks from `split_text` |
| `node` | `Dict[str, Any]` | Current level of the hierarchy dict |
| `path` | `List[str]` | Breadcrumb of categories already traversed |
| `threshold` | `float` | Minimum score to keep a category |

**Algorithm:**

```
1. Get candidate labels = list of keys in current node
2. For each chunk:
   a. Call the zero-shot model: classifier(chunk, candidates)
   b. Accumulate scores (average across all chunks)
3. For each label with score >= threshold:
   a. Record the result (path + score + is_leaf)
   b. If the label has children → recurse into them
4. Return all collected results
```

**Score averaging:**

```python
label_scores: Dict[str, float] = defaultdict(float)
for chunk in chunks:
    result = self.classifier(chunk, candidates, multi_label=True)
    for label, score in zip(result["labels"], result["scores"]):
        label_scores[label] += score / len(chunks)
```

`defaultdict(float)` initialises missing keys to `0.0`, so `+= score / len(chunks)` works without a prior `if label not in label_scores` check.

**Recursion base case:**

```python
candidates = list(node.keys())
if not candidates:
    return []   # leaf node – nothing to classify against
```

> **Python concept – recursion:** A function that calls itself. Each call works on a *smaller* sub-problem (one level deeper in the hierarchy). The base case (`not candidates`) stops the recursion.

> **Python concept – `zip`:** `zip(result["labels"], result["scores"])` pairs up two lists element-by-element: `[("label_a", 0.9), ("label_b", 0.3), ...]`.

---

## 3. Data Structures

### Hierarchy Dictionary

```
{
    "Tier1_A": {
        "Tier2_A1": {
            "Tier3_A1a": {}   ← leaf (empty dict)
        },
        "Tier2_A2": {}        ← leaf
    },
    "Tier1_B": { ... }
}
```

- **Keys** are category names (strings).
- **Values** are nested dicts (children). An empty dict `{}` means the node is a leaf.
- This structure is built once at startup and reused for every classification request.

### Prediction Result Dict

```python
{
    "path":  "Tier1 > Tier2 > Tier3",   # str  – full breadcrumb
    "score": 0.7254,                     # float – confidence (0.0–1.0)
    "leaf":  True,                       # bool  – True if no children
}
```

---

## 4. Key Python Concepts Used

| Concept | Where used | Explanation |
|---|---|---|
| **Class** | `EconomicClassifier` | Blueprint for creating objects with shared state and behaviour |
| **Instance attributes** | `self.device`, `self.classifier`, `self.hierarchy` | Data stored on each object instance |
| **Private methods** | `_fetch_hierarchy`, `_parse_hierarchy_xml`, `_classify_level` | Convention: leading `_` = internal use only |
| **Type hints** | `-> Dict[str, Any]`, `List[str]` | Document expected types; enable IDE auto-complete |
| **Default arguments** | `threshold: float = 0.25` | Caller can omit the argument; default is used |
| **Exception handling** | `try/except Exception as exc` | Graceful degradation instead of crashing |
| **Recursion** | `_classify_level` calls itself | Traverses a tree of arbitrary depth |
| **`defaultdict`** | Score accumulation | Auto-initialises missing dict keys |
| **`lambda`** | Sort key | Inline anonymous function |
| **`zip`** | Pairing labels with scores | Iterates two sequences in parallel |
| **Short-circuit `or`** | `SSL_CERT_PATH` resolution | Returns first truthy value in a chain |
| **`os.path` utilities** | Path construction | Platform-independent file paths |
| **Logging** | Throughout | Structured, levelled output to file + stdout |
