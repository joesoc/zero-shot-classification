# Object-Oriented Design & Python Concepts

> **Purpose:** An educational guide to the OOP principles, design patterns, and Python-specific features used throughout the `llm-classifier` codebase.

---

## Table of Contents

1. [Object-Oriented Programming Fundamentals](#1-object-oriented-programming-fundamentals)
2. [The `EconomicClassifier` Class in Detail](#2-the-economicclassifier-class-in-detail)
3. [Encapsulation](#3-encapsulation)
4. [Abstraction](#4-abstraction)
5. [Design Patterns Used](#5-design-patterns-used)
6. [Python-Specific Features](#6-python-specific-features)
7. [Functional Programming Elements](#7-functional-programming-elements)
8. [Type System & Type Hints](#8-type-system--type-hints)
9. [Error Handling Strategy](#9-error-handling-strategy)
10. [Logging Architecture](#10-logging-architecture)
11. [Concept Summary Table](#11-concept-summary-table)

---

## 1. Object-Oriented Programming Fundamentals

Object-Oriented Programming (OOP) organises code around **objects** – bundles of data (attributes) and behaviour (methods) that model real-world concepts.

The four pillars of OOP are:

| Pillar | Definition | Used in this project? |
|---|---|---|
| **Encapsulation** | Bundling data and methods together; hiding internal details | ✅ Yes |
| **Abstraction** | Exposing only what is necessary; hiding complexity | ✅ Yes |
| **Inheritance** | A class inheriting attributes/methods from a parent class | ❌ Not used (single class) |
| **Polymorphism** | Different classes responding to the same interface | ❌ Not used (single class) |

This project uses a **single-class design** – `EconomicClassifier` – which is appropriate for a focused, single-responsibility service.

---

## 2. The `EconomicClassifier` Class in Detail

```python
class EconomicClassifier:
    def __init__(self, model_name: str = "MoritzLaurer/deberta-v3-large-zeroshot-v1.1-all-33"):
        self.device    = 0 if torch.cuda.is_available() else -1
        self.classifier = pipeline(...)
        self.hierarchy  = self._fetch_hierarchy()
```

### Class vs Instance

| Concept | Explanation | Example |
|---|---|---|
| **Class** | The blueprint/template | `EconomicClassifier` (the definition) |
| **Instance** | A concrete object created from the class | `classifier = EconomicClassifier()` |
| **Instance attribute** | Data belonging to one specific instance | `self.device`, `self.hierarchy` |
| **Method** | A function defined inside a class | `classify()`, `split_text()` |

### `self` – The Instance Reference

Every method in a class receives `self` as its first parameter. `self` is a reference to the specific instance the method is being called on.

```python
# When you write:
classifier.classify("some text")

# Python translates this to:
EconomicClassifier.classify(classifier, "some text")
#                            ↑ self
```

`self.hierarchy` means "the `hierarchy` attribute of *this particular* instance". If you created two `EconomicClassifier` objects, each would have its own `hierarchy`.

### `__init__` – The Constructor

`__init__` is a **dunder method** (double underscore = "magic method"). It is automatically called when you create a new instance:

```python
classifier = EconomicClassifier()
#                              ↑ this calls __init__
```

The constructor's job is to **initialise the instance's state** – set up all the attributes the object will need throughout its lifetime.

---

## 3. Encapsulation

Encapsulation means keeping related data and behaviour together, and controlling access to internal details.

### Public vs Private Methods

```python
class EconomicClassifier:

    # PUBLIC methods – intended to be called from outside the class
    def split_text(self, text, ...):   ...
    def classify(self, text, ...):     ...

    # PRIVATE methods – internal implementation details
    def _fetch_hierarchy(self):        ...   # leading underscore
    def _parse_hierarchy_xml(self, ...): ... # leading underscore
    def _classify_level(self, ...):    ...   # leading underscore
```

**Convention:** A single leading underscore `_` signals "this is private – don't call it from outside the class". Python does not enforce this, but it is a universally understood convention.

**Why does this matter?**
- Users of the class only need to know about `classify()` and `split_text()`
- The internal implementation (`_fetch_hierarchy`, `_classify_level`) can change without breaking external code
- It reduces the "surface area" of the API

### Information Hiding

The caller of `classify()` does not need to know:
- How the hierarchy is fetched (API vs local file)
- How the text is split into chunks
- How the recursion works
- Which model is used internally

All of this complexity is **hidden** inside the class.

```python
# From main.py – the caller only sees this:
predictions = classifier.classify(text, threshold=threshold)

# The complexity inside classify() is invisible to main.py
```

---

## 4. Abstraction

Abstraction means providing a **simple interface** that hides complex implementation.

### The `classify()` Method as an Abstraction

```python
def classify(self, text: str, threshold: float = 0.25) -> List[Dict]:
```

From the outside, this looks simple:
- **Input:** a string of text + optional threshold
- **Output:** a list of category predictions

The caller does not need to understand:
- Zero-shot NLP models
- Recursive tree traversal
- Score averaging across chunks
- XML parsing

This is abstraction in action – complex machinery hidden behind a clean interface.

### The Logging Function as an Abstraction

```python
log = _setup_logger("classifier")
log.info("Model loaded successfully!")
```

`_setup_logger()` hides the complexity of:
- Creating file handlers
- Setting up rotation
- Configuring formatters
- Preventing duplicate handlers

The caller just calls `log.info(...)`.

---

## 5. Design Patterns Used

### 5.1 Singleton-like Pattern (Module-level Instance)

```python
# In main.py – module level
classifier = EconomicClassifier()   # created ONCE

@app.post("/classify")
async def classify_document(...):
    predictions = classifier.classify(text)  # reused for every request
```

**Problem solved:** The DeBERTa model is ~1.5 GB and takes ~30 seconds to load. Creating a new instance per request would be unusably slow.

**Solution:** Create one instance at module load time and share it across all requests.

This is similar to the **Singleton pattern** – ensuring only one instance exists – but implemented using Python's module system rather than a formal Singleton class.

### 5.2 Strategy Pattern (SSL Certificate Resolution)

```python
SSL_CERT_PATH = (
    os.environ.get("AGENTSTORE_SSL_CERT")   # Strategy 1: env var
    or (_DOCKER_CERT if os.path.exists(_DOCKER_CERT) else None)  # Strategy 2: Docker path
    or (_LOCAL_CERT  if os.path.exists(_LOCAL_CERT)  else None)  # Strategy 3: local path
    or True                                  # Strategy 4: system bundle
)
```

Different "strategies" for finding the certificate are tried in priority order. The code selects the first one that works. This makes the application portable across environments (Docker, local dev, CI/CD) without code changes.

### 5.3 Template Method Pattern (Hierarchy Loading with Fallback)

```python
def _fetch_hierarchy(self):
    # Step 1: Try primary source
    try:
        return self._load_from_api()
    except:
        pass

    # Step 2: Try fallback source
    try:
        return self._load_from_file()
    except:
        pass

    # Step 3: Return safe default
    return {}
```

The overall algorithm (try primary → try fallback → return default) is fixed, but the specific sources can be changed independently. This is the essence of the **Template Method** pattern.

### 5.4 Recursive Decomposition

```python
def _classify_level(self, chunks, node, path, threshold):
    # Base case
    if not node:
        return []

    # Recursive case
    for label in passing_labels:
        results += self._classify_level(chunks, node[label], path + [label], threshold)

    return results
```

The hierarchy is a **tree** of arbitrary depth. Recursion is the natural way to traverse a tree because each subtree has the same structure as the whole tree.

**Recursion anatomy:**
- **Base case:** `if not candidates: return []` – stops the recursion when there are no more children
- **Recursive case:** `self._classify_level(chunks, children, full_path, threshold)` – calls itself with a smaller problem (one level deeper)
- **Progress toward base case:** Each call goes one level deeper in the hierarchy, which has finite depth

---

## 6. Python-Specific Features

### 6.1 Type Hints

```python
def classify(self, text: str, threshold: float = 0.25) -> List[Dict]:
```

Type hints are **annotations** that document what types a function expects and returns. They are:
- Not enforced at runtime (Python is dynamically typed)
- Used by IDEs for auto-complete and error detection
- Used by tools like `mypy` for static type checking
- Essential documentation for other developers

```python
from typing import List, Dict, Any, Optional

List[str]        # a list where every element is a string
Dict[str, Any]   # a dict with string keys and any-type values
Optional[str]    # either a string or None
```

### 6.2 `defaultdict` – Smart Dictionary

```python
from collections import defaultdict

label_scores: Dict[str, float] = defaultdict(float)
label_scores["new_key"] += 0.5   # works! default is 0.0
```

A regular `dict` would raise `KeyError` on `label_scores["new_key"] += 0.5` if `"new_key"` doesn't exist yet. `defaultdict(float)` automatically creates the key with value `0.0` (the default for `float()`).

### 6.3 List Comprehension & Slicing

```python
candidates = list(node.keys())   # dict_keys → list
results[:50]                     # slice: first 50 elements
```

`list(node.keys())` converts the dictionary's key view into a plain list, which the HuggingFace model requires.

`results[:50]` is Python **slice notation**: `[start:stop:step]`. `[:50]` means "from the beginning up to (but not including) index 50".

### 6.4 `zip` – Parallel Iteration

```python
for label, score in zip(result["labels"], result["scores"]):
    label_scores[label] += score / len(chunks)
```

`zip` takes two (or more) iterables and pairs them up:
```python
zip(["A", "B", "C"], [0.9, 0.3, 0.1])
# → [("A", 0.9), ("B", 0.3), ("C", 0.1)]
```

This is cleaner than using index-based access (`result["labels"][i]`, `result["scores"][i]`).

### 6.5 `lambda` – Anonymous Functions

```python
results.sort(key=lambda x: x["score"], reverse=True)
```

`lambda x: x["score"]` is equivalent to:
```python
def get_score(x):
    return x["score"]
results.sort(key=get_score, reverse=True)
```

`lambda` is used when a function is simple enough to write inline and won't be reused elsewhere.

### 6.6 `__file__` – Module Path

```python
os.path.dirname(__file__)
```

`__file__` is a special variable Python sets to the path of the current source file. `dirname` strips the filename, leaving the directory. This makes paths relative to the source file, not the current working directory.

```
__file__                    = "/app/classifier.py"
os.path.dirname(__file__)   = "/app"
os.path.join("/app", "ssl", "agentstore.crt")  = "/app/ssl/agentstore.crt"
```

### 6.7 `os.makedirs(exist_ok=True)`

```python
os.makedirs(LOG_DIR, exist_ok=True)
```

Creates the directory and all intermediate directories. `exist_ok=True` means "don't raise an error if the directory already exists". Without this flag, running the code twice would crash on the second run.

### 6.8 Short-circuit Boolean Evaluation

```python
SSL_CERT_PATH = (
    os.environ.get("AGENTSTORE_SSL_CERT")
    or (_DOCKER_CERT if os.path.exists(_DOCKER_CERT) else None)
    or True
)
```

Python's `or` operator returns the **first truthy value** it encounters:
- `None or "hello"` → `"hello"`
- `"" or "hello"` → `"hello"`
- `"first" or "second"` → `"first"`

This is used as a compact priority chain: try each option in order, use the first one that is not `None`/`False`/empty.

---

## 7. Functional Programming Elements

Although this project is primarily OOP, it uses some **functional programming** concepts:

| Concept | Example | Explanation |
|---|---|---|
| **Pure function** | `_parse_hierarchy_xml(xml_text)` | Same input always produces same output; no side effects |
| **Higher-order function** | `results.sort(key=lambda x: ...)` | `sort` takes a function as an argument |
| **Immutable data** | `path + [label]` | Creates a new list instead of modifying the existing one |
| **Recursion** | `_classify_level` | Functional alternative to loops for tree traversal |

### Why `path + [label]` instead of `path.append(label)`?

```python
# WRONG approach (mutates the list):
path.append(label)
child_results = self._classify_level(chunks, children, path, threshold)
path.pop()   # must undo the mutation!

# CORRECT approach (creates a new list):
full_path = path + [label]
child_results = self._classify_level(chunks, children, full_path, threshold)
# path is unchanged – no cleanup needed
```

Creating a new list (`path + [label]`) is safer in recursive code because each recursive call gets its own independent copy of the path. Mutating a shared list would cause bugs where sibling branches contaminate each other's paths.

---

## 8. Type System & Type Hints

### The Hierarchy Type

```python
Dict[str, Any]
```

The hierarchy is a nested dictionary of arbitrary depth. `Any` is used because the value type is recursive (a `Dict[str, Any]` contains more `Dict[str, Any]` values). Python's type system doesn't easily express recursive types without `TypeAlias` (Python 3.10+).

A more precise type would be:
```python
# Conceptually:
HierarchyNode = Dict[str, "HierarchyNode"]  # recursive type alias
```

### Return Type Annotations

```python
def _fetch_hierarchy(self) -> Dict[str, Any]:
def split_text(self, ...) -> List[str]:
def classify(self, ...) -> List[Dict]:
def _classify_level(self, ...) -> List[Dict]:
```

These annotations serve as **machine-readable documentation**. An IDE can warn you if you accidentally pass the wrong type or ignore the return value.

---

## 9. Error Handling Strategy

### Defensive Programming

The code uses a **defensive** approach: assume things can go wrong and handle failures gracefully.

```python
# Level 1: Network might fail
try:
    resp = requests.get(AGENTSTORE_URL, timeout=10, verify=SSL_CERT_PATH)
    resp.raise_for_status()
    ...
except Exception as exc:
    log.warning("API unreachable: %s", exc)
    # → fall through to Level 2

# Level 2: File might not exist or be malformed
if os.path.exists(LOCAL_XML_FALLBACK):
    try:
        ...
    except Exception as exc2:
        log.error("Cannot parse XML: %s", exc2)
        # → fall through to Level 3

# Level 3: Safe default
return {}
```

**Why `except Exception` (broad catch)?**  
The code doesn't care *why* the API failed (network error, SSL error, timeout, HTTP 500, etc.) – it just needs to know it failed and try the fallback. A broad catch is appropriate here.

**Why not `except Exception` everywhere?**  
In the classification logic, exceptions are *not* caught – if the model crashes, we want to know about it immediately (it would propagate up to FastAPI which returns a 500 error).

### HTTP Error Handling in `main.py`

```python
raise HTTPException(400, detail="Only .txt, .md, .pdf supported")
raise HTTPException(413, detail="Document too large")
```

`HTTPException` is a **controlled exception** – it is caught by FastAPI's exception handler and converted to a proper HTTP error response. This is different from an unexpected exception (which would return a 500 Internal Server Error).

---

## 10. Logging Architecture

### Named Logger Hierarchy

```
Root logger
    └── "classifier"  (classifier.py)
    └── "main"        (main.py)
```

Both loggers write to the same file handler (because `LOG_DIR` and the file path are the same). This means `logs/classifier.log` contains interleaved entries from both loggers, identified by the logger name column.

### Log Levels

| Level | Numeric | Used for |
|---|---|---|
| `DEBUG` | 10 | Detailed diagnostic info (individual scores, HTTP URLs) |
| `INFO` | 20 | Normal operational events (model loaded, request completed) |
| `WARNING` | 30 | Something unexpected but recoverable (API unreachable, bad file type) |
| `ERROR` | 40 | Something failed (XML parse error) |
| `CRITICAL` | 50 | Not used in this project |

**File handler:** captures `DEBUG` and above (everything)  
**Stream handler (stdout):** captures `INFO` and above (less noise in `docker logs`)

### Guard Clause in Logger Setup

```python
def _setup_logger(name: str = "classifier") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # already configured – don't add duplicate handlers
```

`logging.getLogger(name)` always returns the **same object** for the same name (loggers are singletons in Python's logging system). Without the guard, calling `_setup_logger("main")` twice would add duplicate handlers, causing every log message to appear twice.

---

## 11. Concept Summary Table

| Concept | Category | Where in code | Key takeaway |
|---|---|---|---|
| Class | OOP | `EconomicClassifier` | Blueprint for objects |
| Constructor `__init__` | OOP | `EconomicClassifier.__init__` | Initialises instance state |
| Instance attributes | OOP | `self.device`, `self.hierarchy` | Data owned by each object |
| `self` | OOP | All methods | Reference to the current instance |
| Encapsulation | OOP | Private `_` methods | Hide implementation details |
| Abstraction | OOP | `classify()` public interface | Simple API over complex logic |
| Singleton-like | Design Pattern | `classifier = EconomicClassifier()` | One shared instance |
| Strategy | Design Pattern | `SSL_CERT_PATH` resolution | Priority chain of options |
| Recursion | Algorithm | `_classify_level` | Tree traversal |
| Type hints | Python | `-> List[Dict]`, `str` | Self-documenting code |
| `defaultdict` | Python stdlib | Score accumulation | Auto-initialise dict keys |
| `lambda` | Python | Sort key | Inline anonymous function |
| `zip` | Python | Label/score pairing | Parallel iteration |
| Short-circuit `or` | Python | SSL path resolution | First truthy value wins |
| `__file__` | Python | Path construction | Relative-to-source paths |
| `async def` / `await` | Python async | `classify_document` | Non-blocking I/O |
| Decorator `@app.post` | Python | Route registration | Modify function behaviour |
| `if __name__ == "__main__"` | Python | Entry point guard | Prevent import side-effects |
| `try/except` | Python | Hierarchy loading | Graceful degradation |
| `HTTPException` | FastAPI | Input validation | Controlled HTTP errors |
| Named loggers | Python logging | `_setup_logger` | Separate loggers, shared file |
| `TimedRotatingFileHandler` | Python logging | Log rotation | Daily files, 14-day retention |
