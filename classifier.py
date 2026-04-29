# classifier.py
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

# ------------------------------------------------------------------
# Logging setup – writes to /app/logs/ (mounted to host via docker-compose)
# ------------------------------------------------------------------

LOG_DIR = os.environ.get("LOG_DIR", os.path.join(os.path.dirname(__file__), "logs"))
os.makedirs(LOG_DIR, exist_ok=True)

def _setup_logger(name: str = "classifier") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # already configured

    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    # Rotating file handler – one log file per day, keep 14 days
    log_file = os.path.join(LOG_DIR, "classifier.log")
    fh = logging.handlers.TimedRotatingFileHandler(
        log_file,
        when="midnight",
        backupCount=14,
        encoding="utf-8",
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # Also mirror to stdout so `docker logs` still works
    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    return logger

log = _setup_logger()

# ------------------------------------------------------------------
# Agentstore URL
# ------------------------------------------------------------------

AGENTSTORE_URL = (
    "https://agentstore.idoldemos.net:9150/action=Query"
    "&text=*"
    "&databasematch=ECONOMIC_CLASSIFICATION_HIERARCHY"
    "&anylanguage=true"
    "&print=all"
)

# Path to the SSL certificate for verifying the Agentstore HTTPS connection.
# Inside Docker the cert is installed system-wide; on the host we fall back to
# the local ssl/ directory so the code works in both environments.
_DOCKER_CERT = "/usr/local/share/ca-certificates/agentstore.crt"
_LOCAL_CERT  = os.path.join(os.path.dirname(__file__), "ssl", "agentstore.crt")
SSL_CERT_PATH = (
    os.environ.get("AGENTSTORE_SSL_CERT")          # explicit override wins
    or (_DOCKER_CERT if os.path.exists(_DOCKER_CERT) else None)
    or (_LOCAL_CERT  if os.path.exists(_LOCAL_CERT)  else None)
    or True                                         # fall back to system bundle
)

# Path to local XML fallback (relative to this file, or set via env var)
LOCAL_XML_FALLBACK = os.environ.get(
    "AGENTSTORE_LOCAL_XML",
    os.path.join(os.path.dirname(__file__), "idx", "agentstore.xml"),
)


class EconomicClassifier:
    def __init__(self, model_name: str = "MoritzLaurer/deberta-v3-large-zeroshot-v1.1-all-33"):
        self.device = 0 if torch.cuda.is_available() else -1
        log.info("Loading model on %s...", "GPU" if self.device == 0 else "CPU")

        self.classifier = pipeline(
            "zero-shot-classification",
            model=model_name,
            device=self.device,
            multi_label=True,
            torch_dtype=torch.bfloat16,
        )
        log.info("Model loaded successfully!")

        log.info("Fetching hierarchy from Agentstore...")
        self.hierarchy = self._fetch_hierarchy()
        log.info("Hierarchy loaded: %d top-level categories.", len(self.hierarchy))

    # ------------------------------------------------------------------
    # Hierarchy loading
    # ------------------------------------------------------------------

    def _fetch_hierarchy(self) -> Dict[str, Any]:
        """
        Try to fetch the classification hierarchy from the Agentstore API.
        Falls back to the local XML file if the API is unreachable.
        Returns a nested dict of arbitrary depth, e.g.:
            {
              "Key Economic Sector": {
                "Green Economy": {
                  "Circular Economy": {}   # leaf -> empty dict
                }
              },
              ...
            }
        """
        # 1. Try live API
        try:
            log.debug("GET %s  (verify=%s)", AGENTSTORE_URL, SSL_CERT_PATH)
            resp = requests.get(AGENTSTORE_URL, timeout=10, verify=SSL_CERT_PATH)
            resp.raise_for_status()
            hierarchy = self._parse_hierarchy_xml(resp.text)
            if hierarchy:
                log.info("Hierarchy fetched from live Agentstore API.")
                return hierarchy
            log.warning("Live API returned empty hierarchy, trying local fallback...")
        except Exception as exc:
            log.warning("Agentstore API unreachable (%s). Trying local XML fallback...", exc)

        # 2. Fall back to local XML
        if os.path.exists(LOCAL_XML_FALLBACK):
            try:
                with open(LOCAL_XML_FALLBACK, "r", encoding="utf-8") as fh:
                    xml_text = fh.read()
                hierarchy = self._parse_hierarchy_xml(xml_text)
                if hierarchy:
                    log.info("Hierarchy loaded from local file: %s", LOCAL_XML_FALLBACK)
                    return hierarchy
            except Exception as exc2:
                log.error("Could not parse local XML: %s", exc2)

        log.warning("No hierarchy available. Classification will return empty results.")
        return {}

    def _parse_hierarchy_xml(self, xml_text: str) -> Dict[str, Any]:
        """
        Parse the Autonomy/IDOL ACI XML response.

        Each <DOCUMENT> contains TIER1, TIER2, TIER3 … TIERn fields that
        describe one path through the hierarchy.  We build a nested dict
        from those paths so the classifier can drill down to any depth.
        """
        root = ET.fromstring(xml_text)
        ns = {"autn": "http://schemas.autonomy.com/aci/"}

        hierarchy: Dict[str, Any] = {}

        for hit in root.findall(".//autn:hit", ns):
            content = hit.find("autn:content", ns)
            if content is None:
                continue
            doc = content.find("DOCUMENT")
            if doc is None:
                continue

            # Collect all TIERn values in order
            tiers: List[str] = []
            tier_num = 1
            while True:
                tag = f"TIER{tier_num}"
                elem = doc.find(tag)
                if elem is None or not (elem.text or "").strip():
                    break
                tiers.append(elem.text.strip())
                tier_num += 1

            if not tiers:
                continue

            # Insert path into nested dict
            node = hierarchy
            for tier in tiers:
                if tier not in node:
                    node[tier] = {}
                node = node[tier]

        return hierarchy

    # ------------------------------------------------------------------
    # Text splitting
    # ------------------------------------------------------------------

    def split_text(self, text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        return splitter.split_text(text)

    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------

    def classify(self, text: str, threshold: float = 0.25) -> List[Dict]:
        """
        Classify *text* against the dynamic n-tier hierarchy fetched from
        Agentstore.  Returns a list of dicts sorted by score (descending),
        each with keys:
            path   – full breadcrumb, e.g. "Tier1 > Tier2 > Tier3"
            score  – float confidence
            leaf   – bool, True when no children exist for this node
        """
        if not text or len(text) < 100:
            log.debug("classify() called with text too short (%d chars), skipping.", len(text) if text else 0)
            return []

        chunks = self.split_text(text)
        log.info("Classifying document: %d chunks, threshold=%.2f", len(chunks), threshold)
        results = self._classify_level(chunks, self.hierarchy, [], threshold)
        results.sort(key=lambda x: x["score"], reverse=True)
        top = results[:50]
        log.info("Classification complete: %d results above threshold.", len(top))
        return top

    def _classify_level(
        self,
        chunks: List[str],
        node: Dict[str, Any],
        path: List[str],
        threshold: float,
    ) -> List[Dict]:
        """
        Recursively classify *chunks* against the children of *node*.

        - Averages scores across all chunks for each candidate label.
        - For every label that exceeds *threshold*, recurse into its children.
        - Leaf nodes (empty child dict) are always included in results.
        """
        candidates = list(node.keys())
        if not candidates:
            return []

        # Average scores across all chunks
        label_scores: Dict[str, float] = defaultdict(float)
        for chunk in chunks:
            result = self.classifier(chunk, candidates, multi_label=True)
            for label, score in zip(result["labels"], result["scores"]):
                label_scores[label] += score / len(chunks)

        output: List[Dict] = []
        for label, score in label_scores.items():
            if score < threshold:
                continue

            full_path = path + [label]
            children = node.get(label, {})
            is_leaf = len(children) == 0

            log.debug("  %s  score=%.4f  leaf=%s", " > ".join(full_path), score, is_leaf)

            # Always record this node
            output.append({
                "path": " > ".join(full_path),
                "score": round(float(score), 4),
                "leaf": is_leaf,
            })

            # Recurse into children if they exist
            if not is_leaf:
                child_results = self._classify_level(
                    chunks, children, full_path, threshold
                )
                output.extend(child_results)

        return output
