"""Generate business semantic layer from app telemetry.

Five-stage pipeline:
1. Data Preparation - column importance scoring + enumeration normalization
2. Business Feature Identification - LLM + industry knowledge
3. Candidate Rule Retrieval - RAG (dense embedding + BM25)
4. Candidate Rule Filtering - hard rules + LLM semantic evaluation
5. Business Node Clustering and Naming - canonical naming
"""

from __future__ import annotations

import json
import os
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from column_importance import filter_tracking_logs_by_columns, score_column_importance
from enumeration_normalizer import deduplicate_tracking_logs, normalize_tracking_logs
from rag_retrieval import LightweightVectorStore, retrieve_candidate_rules


DEFAULT_BLOCK_EVENTS = ["application_error"]

DEFAULT_PRIORITY_FOR_VIEWS = [
    "page_view",
    "screen_view",
    "link_click",
    "network_request",
]

DEFAULT_PRIORITY_FOR_OTHERS = [
    "link_click",
    "button_click",
    "div_click",
    "network_request",
]


@dataclass(frozen=True)
class OpenAIConfig:
    api_key: str | None = None
    base_url: str | None = None
    model: str = "gpt-4o"
    temperature: float = 0.0
    top_p: float = 1.0


@dataclass(frozen=True)
class RetrievalConfig:
    top_k_raw_logs: int = 20
    dense_weight: float = 0.7
    bm25_weight: float = 0.3
    embedding_model: str = "all-MiniLM-L6-v2"


@dataclass(frozen=True)
class DataPrepConfig:
    column_importance_threshold: float = 3.0


@dataclass(frozen=True)
class PipelineConfig:
    industry: str
    industry_business_features: list[str]
    client_id: str
    client_name: str
    llm: OpenAIConfig
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    data_prep: DataPrepConfig = field(default_factory=DataPrepConfig)
    tracking_logs_path: str | None = None
    output_path: str | None = None
    max_business_feature_iters: int = 5
    block_events: list[str] = field(default_factory=lambda: DEFAULT_BLOCK_EVENTS.copy())
    priority_for_views: list[str] = field(default_factory=lambda: DEFAULT_PRIORITY_FOR_VIEWS.copy())
    priority_for_others: list[str] = field(default_factory=lambda: DEFAULT_PRIORITY_FOR_OTHERS.copy())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PipelineConfig":
        llm_data = data.get("llm", {})

        return cls(
            industry=data["industry"],
            industry_business_features=list(data.get("industry_business_features", [])),
            client_id=str(data["client_id"]),
            client_name=data["client_name"],
            llm=OpenAIConfig(**llm_data),
            retrieval=RetrievalConfig(**data.get("retrieval", {})),
            data_prep=DataPrepConfig(**data.get("data_prep", {})),
            tracking_logs_path=data.get("tracking_logs_path"),
            output_path=data.get("output_path"),
            max_business_feature_iters=int(data.get("max_business_feature_iters", 5)),
            block_events=list(data.get("block_events", DEFAULT_BLOCK_EVENTS)),
            priority_for_views=list(data.get("priority_for_views", DEFAULT_PRIORITY_FOR_VIEWS)),
            priority_for_others=list(data.get("priority_for_others", DEFAULT_PRIORITY_FOR_OTHERS)),
        )

    @classmethod
    def from_json_file(cls, path: str | Path) -> "PipelineConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class OpenAIClient:
    def __init__(self, config: OpenAIConfig) -> None:
        self.config = config
        self._client: Any | None = None

        if config.api_key:
            os.environ["OPENAI_API_KEY"] = config.api_key
        if config.base_url:
            os.environ["OPENAI_BASE_URL"] = config.base_url

    def generate(self, prompt: str, random_seed: int) -> tuple[int, str]:
        from openai import OpenAI

        if self._client is None:
            kwargs: dict[str, Any] = {}
            if self.config.api_key:
                kwargs["api_key"] = self.config.api_key
            if self.config.base_url:
                kwargs["base_url"] = self.config.base_url
            self._client = OpenAI(**kwargs)

        response = self._client.chat.completions.create(
            model=self.config.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            seed=random_seed,
        )
        return random_seed, response.choices[0].message.content or ""


def parse_llm_output(llm_output: str) -> Any:
    inner = re.sub(r"^```[a-zA-Z]*\n|\n```$", "", llm_output.strip())
    return json.loads(inner)


def parse_rule(rule: str) -> dict[str, Any]:
    match = re.search(r"'eventName'\s*=\s*'([^']+)'", rule)
    event_name = match.group(1) if match else None

    conditions: list[dict[str, str]] = []
    for key_match in re.finditer(r"\('([^']+)'\s*(=|LIKE)\s*'([^']*)'\)", rule):
        key, op, value = key_match.group(1), key_match.group(2), key_match.group(3)
        if key == "eventName":
            continue
        conditions.append({"key": key, "value": value.replace("%", "*"), "operator": op})

    return {"event_name": event_name, "conditions": conditions}


def split_sql_rules(sql: str) -> list[str]:
    normalized = sql.strip().replace('"', "'")
    if not normalized:
        return []

    rules: list[str] = []
    start = 0
    depth = 0
    in_quote = False
    i = 0

    while i < len(normalized):
        char = normalized[i]

        if char == "'":
            if in_quote and i + 1 < len(normalized) and normalized[i + 1] == "'":
                i += 2
                continue
            in_quote = not in_quote
        elif not in_quote:
            if char == "(":
                depth += 1
            elif char == ")":
                depth = max(depth - 1, 0)
            elif depth == 0 and normalized[i : i + 2].upper() == "OR":
                before = normalized[i - 1] if i > 0 else " "
                after = normalized[i + 2] if i + 2 < len(normalized) else " "
                if before.isspace() and after.isspace():
                    rule = normalized[start:i].strip()
                    if rule:
                        rules.append(rule)
                    start = i + 2
                    i += 2
                    continue

        i += 1

    final_rule = normalized[start:].strip()
    if final_rule:
        rules.append(final_rule)
    return rules


def get_name_similarity(name_list: list[str]) -> float:
    if len(name_list) < 2:
        return 0.0

    import numpy as np
    from sentence_transformers import SentenceTransformer, util

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    embeddings = model.encode(name_list, convert_to_tensor=True, normalize_embeddings=True)
    sim_matrix = util.cos_sim(embeddings, embeddings).cpu().numpy()

    similarities = [
        sim_matrix[i][j]
        for i in range(len(name_list))
        for j in range(i + 1, len(name_list))
    ]
    return float(np.average(similarities).round(3))


class SemanticLayerPipeline:
    def __init__(self, config: PipelineConfig, llm_client: OpenAIClient | None = None) -> None:
        self.config = config
        self.llm_client = llm_client or OpenAIClient(config.llm)
        self._vector_store: LightweightVectorStore | None = None

    def load_tracking_logs(self, path: str | Path | None = None) -> list[dict[str, Any]]:
        import pandas as pd

        logs_path = path or self.config.tracking_logs_path
        if not logs_path:
            raise ValueError("tracking logs path is required")

        df_tracking_logs = pd.read_json(logs_path)
        return df_tracking_logs[["event_id", "event_name", "event_tags"]].to_dict(orient="records")

    def prepare_data(
        self,
        tracking_logs: list[dict[str, Any]],
        random_seed: int,
    ) -> tuple[int, list[dict[str, Any]], list[str], dict[str, int]]:
        seed, important_columns, column_scores = score_column_importance(
            tracking_logs,
            self.config.industry,
            self.config.industry_business_features,
            self.llm_client,
            random_seed,
            threshold=self.config.data_prep.column_importance_threshold,
        )

        filtered = filter_tracking_logs_by_columns(tracking_logs, important_columns)
        normalized, _ = normalize_tracking_logs(filtered, important_columns)
        refined = deduplicate_tracking_logs(normalized)

        return seed, refined, important_columns, column_scores

    def get_business_features(
        self,
        tracking_logs: list[dict[str, Any]],
        random_seed: int,
    ) -> tuple[int, list[str]]:
        prompt = f"""
# Task
Given a list of tracking logs, produce a deduplicated list of **business feature names** for a **{self.config.industry}** app.

## Tracking Logs
Each tracking log is a JSON object with keys: "event_id", "event_name" and "event_tags" (key-value pairs).
{tracking_logs}

## 1) Business Feature Selection (STRICT)
For each tracking log, consider it a **business feature** if it is a:
- page navigation,
- user click, or
- API/network call
**that indicates core functionalities driving user engagement and success**.

## 2) Business Feature Naming (STRICT)
### Naming Rules (STRICT)
- The name must consist of **1-2 nouns** (prefer 1).
- Use **general** names (e.g., use "Signup" rather than "Email Signup").
- Avoid UI nouns (e.g., "Page", "Button", "Link", "Form").
- Use **single spaces** between words (e.g., "Product Detail").

### Canonicalization (STRICT)
- If the generated name semantically matches an existing business feature in **{self.config.industry_business_features}**, **use the existing name**.
- If there is **no match**, **create a new name** that best represents the function.

## Output Format (STRICT)
- Return **only a JSON array** of **unique business feature names**.
- The list should include:
    - Names from **{self.config.industry_business_features}** (if matched).
    - Any **newly generated names**.
- **Do not** output any comments, explanations, or additional text.
"""
        seed, llm_output = self.llm_client.generate(prompt, random_seed)
        return seed, parse_llm_output(llm_output)

    def business_feature_loop_until_pass(
        self,
        tracking_logs: list[dict[str, Any]],
        max_iters: int | None = None,
    ) -> tuple[int, int, list[str]]:
        for iteration in range(max_iters or self.config.max_business_feature_iters):
            seed, business_features = self.get_business_features(
                tracking_logs, random.randint(0, 10000)
            )
            if not business_features:
                return iteration, seed, []

            industry_features = self.config.industry_business_features
            if (
                all(feature in business_features for feature in industry_features)
                and all(len(feature.split()) < 3 for feature in business_features)
                and len(business_features) >= int(len(industry_features) * 1.5)
                and get_name_similarity(business_features) <= 0.3
            ):
                return iteration, seed, business_features

        raise RuntimeError("Did not meet the business feature quality gate.")

    def _build_vector_store(self, refined_logs: list[dict[str, Any]]) -> LightweightVectorStore:
        if self._vector_store is None:
            store = LightweightVectorStore(
                embedding_model_name=self.config.retrieval.embedding_model
            )
            store.build_index(refined_logs)
            self._vector_store = store
        return self._vector_store

    def _candidate_rules_for_business_feature(
        self,
        business_feature: str,
        refined_logs: list[dict[str, Any]],
    ) -> list[str]:
        store = self._build_vector_store(refined_logs)
        rules = retrieve_candidate_rules(
            business_feature,
            store,
            refined_logs,
            top_k=self.config.retrieval.top_k_raw_logs,
        )
        rules = [rule for rule in rules if not any(block in rule for block in self.config.block_events)]
        return [
            rule
            for rule in rules
            if rule and not ("network_request" in rule and "network_request_url_path" not in rule)
        ]

    def filter_rules_by_llm(
        self,
        rules: list[str],
        business_feature: str,
        random_seed: int,
    ) -> tuple[int, list[dict[str, Any]]]:
        prompt = f"""
# Task
Evaluate each tracking log and determine if it should occur in the **{business_feature}** process of an **{self.config.industry}** app.

## Tracking Logs
{rules}

## Instructions (STRICT)
- **Evaluate each tracking log independently**, and respond with a **"Yes"** or **"No"** for each tracking log.
- Respond **"No"** if the tracking log is a **pure user input** (e.g., search keywords), or **API call that purely submit data**.

## Output Format (STRICT)
- Return **only a JSON array** of "Yes" or "No" values for each tracking log.
- **Do not** output any comments, explanations, or additional text.
"""
        seed, llm_output = self.llm_client.generate(prompt, random_seed)
        labels = parse_llm_output(llm_output)
        if len(labels) != len(rules):
            raise ValueError(f"LLM returned {len(labels)} labels for {len(rules)} rules.")

        filtered = [rule for rule, label in zip(rules, labels) if str(label).strip() == "Yes"]
        return seed, [{"event_id": i, "tracking_log": log} for i, log in enumerate(filtered)]

    def name_business_nodes(
        self,
        filtered_rules: list[dict[str, Any]],
        business_feature: str,
        random_seed: int,
    ) -> tuple[int, list[dict[str, Any]]]:
        prompt = f"""
# Task
For each tracking log, assign a canonical **"business_node_name"** that best represents the **core user behavior** in the app.

## Tracking Logs
Each tracking log is a JSON object for a **{business_feature}**-related action in a **{self.config.industry}** app.
{filtered_rules}

## 1) Business Node Naming (STRICT)
The "business_node_name" must be: **[noun] [verb]** with **single spaces** between words (e.g., "Product Detail View").

### [noun] (STRICT)
- [noun] must **consist of one or two nouns**.
- [noun] must **begin with "{business_feature}"**.

### [verb] (STRICT)
- [verb] must be **exactly 1 word**.
- [verb] must be **base form** (present tense).
- [verb] must **not use ongoing-state verbs** (e.g., "Continue", "Proceed").

## 2) Canonicalization (STRICT)
Before finalizing names:
- If multiple tracking logs reflect the same user behavior, they must **have the exact same "business_node_name"**.
- If two candidate names remain similar, choose the **shorter, more general "business_node_name"** (e.g., use only "Signup Submit" not also "Signup Email Submit").

## Output Format (STRICT)
- Return **only a JSON array of objects**.
- Each JSON object must contain **exactly two keys**:
    - **"event_id"**: original "event_id".
    - **"business_node_name"**: assigned canonical name.
- **Do not** output any comments, explanations, or additional text.
"""
        seed, llm_output = self.llm_client.generate(prompt, random_seed)
        return seed, parse_llm_output(llm_output)

    def generate(self, tracking_logs: list[dict[str, Any]]) -> dict[str, Any]:
        import pandas as pd
        from tqdm import tqdm

        _, refined_logs, _, _ = self.prepare_data(tracking_logs, random.randint(0, 10000))
        _, _, business_features = self.business_feature_loop_until_pass(refined_logs)

        self._build_vector_store(refined_logs)

        df_result = pd.DataFrame()
        node_counter = 0

        for business_feature in tqdm(business_features, desc="business node generating"):
            rules = self._candidate_rules_for_business_feature(business_feature, refined_logs)
            if not rules:
                continue

            _, filtered_rules = self.filter_rules_by_llm(
                rules,
                business_feature,
                random.randint(0, 10000),
            )
            _, business_nodes = self.name_business_nodes(
                filtered_rules,
                business_feature,
                random.randint(0, 10000),
            )

            df_filtered_rules = pd.DataFrame(filtered_rules)
            df_business_nodes = pd.DataFrame(business_nodes)
            if "event_id" not in df_filtered_rules.columns or "event_id" not in df_business_nodes.columns:
                continue

            df = pd.merge(df_filtered_rules, df_business_nodes, on="event_id")
            df = df.groupby("business_node_name")["tracking_log"].apply(list).reset_index()
            df["business_feature"] = business_feature
            df_result = pd.concat([df, df_result], ignore_index=True)

        if df_result.empty:
            return {}

        df_result["tracking_log"] = df_result.apply(self._filter_rules_for_views, axis=1)
        df_result["tracking_log"] = df_result.apply(self._filter_rules_for_others, axis=1)
        return self._to_export_json(df_result)

    def run(
        self,
        tracking_logs_path: str | Path | None = None,
        output_path: str | Path | None = None,
    ) -> dict[str, Any]:
        tracking_logs = self.load_tracking_logs(tracking_logs_path)
        result = self.generate(tracking_logs)
        target = output_path or self.config.output_path or f"{self.config.client_name}_semantic_layer.json"
        target_path = Path(target)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(json.dumps(result, indent=4), encoding="utf-8")
        return result

    def _filter_rules_for_views(self, row: Any) -> list[str]:
        return self._filter_rules_by_priority(row, suffix="view", priority=self.config.priority_for_views)

    def _filter_rules_for_others(self, row: Any) -> list[str]:
        return self._filter_rules_by_priority(row, suffix="view", priority=self.config.priority_for_others, invert=True)

    @staticmethod
    def _filter_rules_by_priority(
        row: Any,
        suffix: str,
        priority: list[str],
        invert: bool = False,
    ) -> list[str]:
        name = str(row["business_node_name"])
        raw_list = row["tracking_log"]
        is_matching_suffix = name.lower().endswith(suffix)
        if is_matching_suffix == invert:
            return raw_list

        chosen = next((token for token in priority if any(token in str(rule) for rule in raw_list)), None)
        if chosen is None:
            return raw_list
        return [rule for rule in raw_list if chosen in str(rule)]

    @staticmethod
    def _to_export_json(df_result: Any) -> dict[str, Any]:
        result: dict[str, Any] = {}
        node_counter = 0

        for _, row in df_result.iterrows():
            node_id = f"n{node_counter}"
            node_counter += 1
            node_name = row["business_node_name"]
            tracking_log = row["tracking_log"]
            rules = json.loads(tracking_log) if isinstance(tracking_log, str) else tracking_log
            business_feature = row.get("business_feature", "")

            result[node_id] = {
                "node_name": node_name,
                "business_feature": business_feature,
                "node_rule": [parse_rule(rule) for rule in rules],
            }

        return result
