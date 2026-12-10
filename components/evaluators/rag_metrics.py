"""
RAG (Retrieval-Augmented Generation) Evaluation Metrics.

Based on best practices from "Application-Centric AI Evals" by Shankar & Husain.
Includes retrieval quality metrics and generation faithfulness evaluation.
"""

from typing import List, Optional, Dict, Any
from .base import BaseEvaluator
import hashlib
import json
import math
import numpy as np

try:
    from sentence_transformers import SentenceTransformer, util
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False


class RetrievalPrecisionEvaluator(BaseEvaluator):
    """
    Evaluates Precision@k for retrieval quality.

    Measures what fraction of retrieved documents are relevant.
    Precision@k = (# relevant docs in top k) / k
    """

    @property
    def name(self) -> str:
        return "Retrieval Precision@k"

    @property
    def requires_reference(self) -> bool:
        return True

    def __init__(self, k: int = 5):
        self.k = k

    def evaluate_single(
        self,
        output: str,  # Retrieved doc IDs or texts, comma-separated
        reference: str = None,  # Relevant doc IDs or texts, comma-separated
        input_text: str = None
    ) -> dict:
        if reference is None:
            return {"precision_at_k": None, "error": "Reference required"}

        retrieved = [x.strip() for x in str(output).split(",") if x.strip()]
        relevant = set(x.strip() for x in str(reference).split(",") if x.strip())

        if not retrieved:
            return {"precision_at_k": 0.0, "k": self.k}

        top_k = retrieved[:self.k]
        relevant_in_top_k = sum(1 for doc in top_k if doc in relevant)
        precision = relevant_in_top_k / len(top_k)

        return {
            "precision_at_k": precision,
            "k": self.k,
            "retrieved_count": len(top_k),
            "relevant_in_top_k": relevant_in_top_k,
        }


class RetrievalRecallEvaluator(BaseEvaluator):
    """
    Evaluates Recall@k for retrieval quality.

    Measures what fraction of all relevant documents were retrieved.
    Recall@k = (# relevant docs in top k) / (total # relevant docs)
    """

    @property
    def name(self) -> str:
        return "Retrieval Recall@k"

    @property
    def requires_reference(self) -> bool:
        return True

    def __init__(self, k: int = 5):
        self.k = k

    def evaluate_single(
        self,
        output: str,  # Retrieved doc IDs, comma-separated
        reference: str = None,  # Relevant doc IDs, comma-separated
        input_text: str = None
    ) -> dict:
        if reference is None:
            return {"recall_at_k": None, "error": "Reference required"}

        retrieved = [x.strip() for x in str(output).split(",") if x.strip()]
        relevant = set(x.strip() for x in str(reference).split(",") if x.strip())

        if not relevant:
            return {"recall_at_k": 1.0 if not retrieved else 0.0, "k": self.k}

        top_k = retrieved[:self.k]
        relevant_in_top_k = sum(1 for doc in top_k if doc in relevant)
        recall = relevant_in_top_k / len(relevant)

        return {
            "recall_at_k": recall,
            "k": self.k,
            "total_relevant": len(relevant),
            "relevant_in_top_k": relevant_in_top_k,
        }


class MRREvaluator(BaseEvaluator):
    """
    Evaluates Mean Reciprocal Rank (MRR) for retrieval quality.

    MRR = 1/rank of first relevant document.
    Higher is better (1.0 = first doc is relevant).
    """

    @property
    def name(self) -> str:
        return "Mean Reciprocal Rank (MRR)"

    @property
    def requires_reference(self) -> bool:
        return True

    def evaluate_single(
        self,
        output: str,  # Retrieved doc IDs, comma-separated
        reference: str = None,  # Relevant doc IDs, comma-separated
        input_text: str = None
    ) -> dict:
        if reference is None:
            return {"mrr": None, "error": "Reference required"}

        retrieved = [x.strip() for x in str(output).split(",") if x.strip()]
        relevant = set(x.strip() for x in str(reference).split(",") if x.strip())

        if not retrieved or not relevant:
            return {"mrr": 0.0, "first_relevant_rank": None}

        for rank, doc in enumerate(retrieved, start=1):
            if doc in relevant:
                return {
                    "mrr": 1.0 / rank,
                    "first_relevant_rank": rank,
                }

        return {"mrr": 0.0, "first_relevant_rank": None}


class NDCGEvaluator(BaseEvaluator):
    """
    Evaluates Normalized Discounted Cumulative Gain (NDCG).

    Accounts for position-weighted relevance (top results matter more).
    """

    @property
    def name(self) -> str:
        return "NDCG@k"

    @property
    def requires_reference(self) -> bool:
        return True

    def __init__(self, k: int = 5):
        self.k = k

    def _dcg(self, relevances: List[float]) -> float:
        """Compute DCG for a list of relevance scores."""
        dcg = 0.0
        for i, rel in enumerate(relevances):
            dcg += rel / np.log2(i + 2)  # +2 because i is 0-indexed
        return dcg

    def evaluate_single(
        self,
        output: str,  # Retrieved doc IDs, comma-separated
        reference: str = None,  # Relevant doc IDs with optional scores: "doc1:3,doc2:2,doc3:1"
        input_text: str = None
    ) -> dict:
        if reference is None:
            return {"ndcg_at_k": None, "error": "Reference required"}

        retrieved = [x.strip() for x in str(output).split(",") if x.strip()][:self.k]

        # Parse reference with optional relevance scores
        relevance_map = {}
        for item in str(reference).split(","):
            item = item.strip()
            if not item:
                continue
            if ":" in item:
                doc, score = item.rsplit(":", 1)
                relevance_map[doc.strip()] = float(score)
            else:
                relevance_map[item] = 1.0  # Binary relevance

        if not relevance_map:
            return {"ndcg_at_k": 0.0, "k": self.k}

        # Get relevance scores for retrieved docs
        retrieved_relevances = [relevance_map.get(doc, 0.0) for doc in retrieved]

        # Ideal relevances (sorted descending)
        ideal_relevances = sorted(relevance_map.values(), reverse=True)[:self.k]

        dcg = self._dcg(retrieved_relevances)
        idcg = self._dcg(ideal_relevances)

        ndcg = dcg / idcg if idcg > 0 else 0.0

        return {
            "ndcg_at_k": ndcg,
            "dcg": dcg,
            "idcg": idcg,
            "k": self.k,
        }


class ContextRelevanceEvaluator(BaseEvaluator):
    """
    Evaluates semantic relevance between retrieved context and the query.

    Uses sentence embeddings to compute similarity.
    Reference-free: only needs the query (input) and retrieved context (output).
    """

    @property
    def name(self) -> str:
        return "Context Relevance"

    @property
    def requires_reference(self) -> bool:
        return False

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", threshold: float = 0.5):
        self.threshold = threshold
        self.model = None
        self.model_name = model_name

    def _load_model(self):
        if self.model is None and SENTENCE_TRANSFORMERS_AVAILABLE:
            self.model = SentenceTransformer(self.model_name)

    def evaluate_single(
        self,
        output: str,  # Retrieved context
        reference: str = None,
        input_text: str = None  # Query
    ) -> dict:
        if not input_text:
            return {"context_relevance": None, "error": "Input query required"}

        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            return {"context_relevance": None, "error": "sentence-transformers not installed"}

        self._load_model()

        try:
            query_embedding = self.model.encode(input_text, convert_to_tensor=True)
            context_embedding = self.model.encode(str(output), convert_to_tensor=True)

            similarity = util.cos_sim(query_embedding, context_embedding).item()

            return {
                "context_relevance": similarity,
                "is_relevant": similarity >= self.threshold,
                "threshold": self.threshold,
            }
        except Exception as e:
            return {"context_relevance": None, "error": str(e)}


class AnswerFaithfulnessEvaluator(BaseEvaluator):
    """
    Evaluates if the generated answer is faithful to the retrieved context.

    Checks if claims in the answer are supported by the context.
    Uses semantic similarity as a proxy for faithfulness.
    """

    @property
    def name(self) -> str:
        return "Answer Faithfulness"

    @property
    def requires_reference(self) -> bool:
        return True  # Context is passed as reference

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", threshold: float = 0.6):
        self.threshold = threshold
        self.model = None
        self.model_name = model_name

    def _load_model(self):
        if self.model is None and SENTENCE_TRANSFORMERS_AVAILABLE:
            self.model = SentenceTransformer(self.model_name)

    def evaluate_single(
        self,
        output: str,  # Generated answer
        reference: str = None,  # Retrieved context
        input_text: str = None
    ) -> dict:
        if reference is None:
            return {"faithfulness": None, "error": "Context (reference) required"}

        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            return {"faithfulness": None, "error": "sentence-transformers not installed"}

        self._load_model()

        try:
            # Split answer into sentences/claims
            answer_sentences = [s.strip() for s in str(output).split(".") if s.strip()]
            if not answer_sentences:
                return {"faithfulness": 1.0, "supported_ratio": 1.0}

            context = str(reference)
            context_embedding = self.model.encode(context, convert_to_tensor=True)

            supported_count = 0
            sentence_scores = []

            for sentence in answer_sentences:
                sentence_embedding = self.model.encode(sentence, convert_to_tensor=True)
                similarity = util.cos_sim(sentence_embedding, context_embedding).item()
                sentence_scores.append(similarity)
                if similarity >= self.threshold:
                    supported_count += 1

            faithfulness = supported_count / len(answer_sentences)
            avg_similarity = sum(sentence_scores) / len(sentence_scores)

            return {
                "faithfulness": faithfulness,
                "avg_similarity": avg_similarity,
                "supported_sentences": supported_count,
                "total_sentences": len(answer_sentences),
                "threshold": self.threshold,
            }
        except Exception as e:
            return {"faithfulness": None, "error": str(e)}


class AnswerCompletenessEvaluator(BaseEvaluator):
    """
    Evaluates if the answer covers all key aspects from the query.

    Uses keyword/entity overlap as a proxy for completeness.
    """

    @property
    def name(self) -> str:
        return "Answer Completeness"

    @property
    def requires_reference(self) -> bool:
        return False

    def evaluate_single(
        self,
        output: str,  # Generated answer
        reference: str = None,
        input_text: str = None  # Query
    ) -> dict:
        if not input_text:
            return {"completeness": None, "error": "Input query required"}

        # Extract significant words (simple heuristic)
        def get_keywords(text: str) -> set:
            words = text.lower().split()
            # Filter out common stop words
            stopwords = {
                "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
                "have", "has", "had", "do", "does", "did", "will", "would", "could",
                "should", "may", "might", "must", "shall", "can", "to", "of", "in",
                "for", "on", "with", "at", "by", "from", "as", "into", "through",
                "during", "before", "after", "above", "below", "between", "under",
                "again", "further", "then", "once", "here", "there", "when", "where",
                "why", "how", "all", "each", "few", "more", "most", "other", "some",
                "such", "no", "nor", "not", "only", "own", "same", "so", "than",
                "too", "very", "just", "and", "but", "if", "or", "because", "until",
                "while", "about", "what", "which", "who", "whom", "this", "that",
                "these", "those", "am", "i", "me", "my", "we", "our", "you", "your",
            }
            return {w for w in words if len(w) > 2 and w not in stopwords}

        query_keywords = get_keywords(input_text)
        answer_keywords = get_keywords(str(output))

        if not query_keywords:
            return {"completeness": 1.0, "coverage_ratio": 1.0}

        covered = query_keywords.intersection(answer_keywords)
        completeness = len(covered) / len(query_keywords)

        return {
            "completeness": completeness,
            "query_keywords": len(query_keywords),
            "covered_keywords": len(covered),
            "missing_keywords": list(query_keywords - covered),
        }


# ============================================================================
# Dataset-level retrieval scoring
# ============================================================================

# The ranking metrics every scored query carries, in reporting order.
RETRIEVAL_METRIC_KEYS = ("precision_at_k", "recall_at_k", "reciprocal_rank", "ndcg_at_k")

DEFAULT_RETRIEVED_FIELD = "retrieved_ids"
DEFAULT_RELEVANT_FIELD = "relevant_ids"


def _split_cell(text: str) -> List[Any]:
    """Split one text cell into its document ids.

    A CSV column holds either a comma-separated string or the JSON text of a list, which
    is what a CSV export of a JSON dataset writes. Bracketed text is therefore decoded as
    JSON first, so its ids arrive whole instead of carrying the brackets and quotes that
    comma splitting would leave on them. The decoded entries are returned as they were
    written, so a non-scalar entry is refused by the caller rather than stringified into
    an id that names no document. Text that only looks like a list, such as an id pair of
    the form ``"[a],[b]"``, does not decode and is split on its commas as before.
    """
    stripped = text.strip()
    if stripped.startswith("[") and stripped.endswith("]"):
        try:
            decoded = json.loads(stripped)
        except ValueError:
            pass
        else:
            if isinstance(decoded, list):
                return decoded
    return text.split(",")


def parse_document_ids(value: Any) -> List[str]:
    """Normalize one retrieved or relevant cell into an ordered list of document ids.

    A JSON record carries a list, a CSV column carries a comma-separated string or the
    JSON text of a list, and a missing cell carries null or NaN. Blank entries are
    dropped. An id containing a comma is refused instead of being split into two ids that
    name no document, and so is an entry that is not a text or numeric identifier: a
    nested object or list names no document either, and stringifying it would invent an id
    that silently matches nothing and lowers every metric.
    """
    if value is None:
        return []
    if isinstance(value, float) and value != value:  # a missing cell arrives as NaN
        return []
    items = value if isinstance(value, (list, tuple)) else _split_cell(str(value))
    ids = []
    for item in items:
        if not isinstance(item, (str, int, float)) or (
            isinstance(item, float) and item != item  # a missing entry arrives as NaN
        ):
            raise ValueError(
                f"Document id {item!r} is not a text or numeric identifier, so it names "
                "no document"
            )
        identifier = str(item).strip()
        if not identifier:
            continue
        if "," in identifier:
            raise ValueError(
                f"Document id {identifier!r} contains a comma, which separates ids"
            )
        ids.append(identifier)
    return ids


def parse_relevance(value: Any) -> Dict[str, float]:
    """Return the graded relevance of each relevant document id.

    ``"doc1:3,doc2"`` grades doc1 at 3 and falls back to binary relevance for doc2. A
    trailing segment that is not a number stays part of the id, so a namespaced id such
    as ``"policy:refunds"`` is not mistaken for a grade. A numeric last segment is always
    read as the grade, which is what makes a label mean one thing: an id that itself ends
    in a number, such as ``"policy:2024"``, is written with its grade spelled out, as
    ``"policy:2024:1"``. Grades of zero or less mark a judged but non-relevant document
    and are dropped, because none of these metrics rewards retrieving one.

    Nothing here looks at what the retriever returned: the ground truth has to mean the
    same thing whatever the system under evaluation did, or two runs over one dataset
    would not be comparable.

    A document labelled more than once keeps its highest positive grade, so a label list
    and the same labels in another order grade the dataset identically instead of letting
    whichever duplicate was written last decide NDCG.
    """
    grades: Dict[str, float] = {}
    for identifier in parse_document_ids(value):
        document, separator, grade = identifier.rpartition(":")
        document = document.strip()
        if not separator or not document:
            document, relevance = identifier, 1.0
        else:
            try:
                relevance = float(grade)
            except ValueError:
                document, relevance = identifier, 1.0
            else:
                if not math.isfinite(relevance):
                    raise ValueError(
                        f"Relevance grade in {identifier!r} must be a finite number"
                    )
        if relevance > 0:
            grades[document] = max(grades.get(document, relevance), relevance)
    return grades


def score_retrieval_query(output: Any, reference: Any, k: int = 5) -> dict:
    """Score one query's ranking with precision@k, recall@k, reciprocal rank and NDCG@k.

    All four metrics are measured over the same top-k window, so a query whose first
    relevant document ranks below k scores zero on every one of them instead of being
    credited for a hit nobody saw. Precision divides by the number of documents actually
    returned, so a short ranking is not penalized for the slots it left empty.

    A query with no relevant ids is left unscored, with every metric null: with an empty
    ground truth there is nothing to be precise about, and scoring it zero or one would
    move the dataset means reported beside it.
    """
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be an integer of at least 1")

    returned = parse_document_ids(output)
    # A document returned twice is one document: keep its best position so a repeated id
    # cannot earn precision or gain twice, and report how many repeats were collapsed.
    ranking = list(dict.fromkeys(returned))
    grades = parse_relevance(reference)
    top_k = ranking[:k]
    row = {
        "k": k,
        "retrieved": len(ranking),
        "duplicate_retrieved": len(returned) - len(ranking),
        "retrieved_in_top_k": len(top_k),
        "relevant": len(grades),
        "relevant_in_top_k": sum(1 for document in top_k if document in grades),
        "first_relevant_rank": None,
        "scored": bool(grades),
    }
    if not grades:
        row.update({key: None for key in RETRIEVAL_METRIC_KEYS})
        return row

    # Reuse the evaluators so the CLI, the app, and the library share one implementation
    # of the ranking math. Their contract is comma-separated text, which is why an id
    # containing a comma is refused above.
    ranking_text = ",".join(ranking)
    relevant_text = ",".join(grades)
    graded_text = ",".join(f"{document}:{grade:g}" for document, grade in grades.items())
    precision = RetrievalPrecisionEvaluator(k=k).evaluate_single(ranking_text, relevant_text)
    recall = RetrievalRecallEvaluator(k=k).evaluate_single(ranking_text, relevant_text)
    # The reciprocal rank scans the whole list it is given, so it sees the top-k window only.
    rank = MRREvaluator().evaluate_single(",".join(top_k), relevant_text)
    ndcg = NDCGEvaluator(k=k).evaluate_single(ranking_text, graded_text)
    row.update(
        {
            "precision_at_k": precision["precision_at_k"],
            "recall_at_k": recall["recall_at_k"],
            "reciprocal_rank": rank["mrr"],
            "ndcg_at_k": ndcg["ndcg_at_k"],
            "first_relevant_rank": rank["first_relevant_rank"],
        }
    )
    return row


def score_retrieval_records(
    records: List[Dict[str, Any]],
    retrieved_field: str = DEFAULT_RETRIEVED_FIELD,
    relevant_field: str = DEFAULT_RELEVANT_FIELD,
    k: int = 5,
    id_field: Optional[str] = None,
) -> List[dict]:
    """Score every query in a loaded dataset, keeping the dataset's row order."""
    rows = []
    for index, record in enumerate(records):
        missing = [field for field in (retrieved_field, relevant_field) if field not in record]
        if missing:
            raise ValueError(
                f"Row {index} has no {' or '.join(repr(field) for field in missing)} "
                f"column; available columns: {', '.join(sorted(map(str, record)))}"
            )
        row: Dict[str, Any] = {"index": index}
        if id_field:
            row["id"] = record.get(id_field)
        row.update(score_retrieval_query(record[retrieved_field], record[relevant_field], k=k))
        rows.append(row)
    return rows


def aggregate_retrieval_scores(scores: List[Dict[str, Any]]) -> dict:
    """Average each retrieval metric over the queries that carried a ground truth.

    MRR is the mean of the per-query reciprocal ranks, so a query with no relevant
    document inside the top k contributes a zero instead of being skipped. The report is
    derived only from the supplied scores and carries no timestamps, so two runs over the
    same dataset produce byte-identical JSON.
    """
    rows = list(scores)
    cutoffs = {row["k"] for row in rows}
    if len(cutoffs) > 1:
        raise ValueError(
            "All query scores must share one k; averaging different cutoffs would "
            f"report a mean of unrelated metrics (found: {sorted(cutoffs)})"
        )
    scored = [row for row in rows if row.get("scored")]

    def mean(key: str) -> Optional[float]:
        values = [float(row[key]) for row in scored]
        return sum(values) / len(values) if values else None

    return {
        "schema_version": "1.0",
        "k": cutoffs.pop() if cutoffs else None,
        "queries": len(rows),
        "scored_queries": len(scored),
        "unscored_queries": len(rows) - len(scored),
        "queries_without_retrieved_ids": sum(1 for row in scored if not row["retrieved"]),
        "queries_without_relevant_in_top_k": sum(
            1 for row in scored if not row["relevant_in_top_k"]
        ),
        "mean_precision_at_k": mean("precision_at_k"),
        "mean_recall_at_k": mean("recall_at_k"),
        "mrr": mean("reciprocal_rank"),
        "mean_ndcg_at_k": mean("ndcg_at_k"),
    }


def retrieval_inputs_fingerprint(
    records: List[Dict[str, Any]],
    retrieved_field: str = DEFAULT_RETRIEVED_FIELD,
    relevant_field: str = DEFAULT_RELEVANT_FIELD,
    k: int = 5,
    id_field: Optional[str] = None,
) -> str:
    """Fingerprint the inputs a retrieval report was scored from.

    A report describes only the rows, columns, and cutoff it was computed over. A caller
    that keeps a report between interactions - the Metrics page keeps one in session
    state, which outlives the dataset that produced it - compares this fingerprint with
    the current selection and drops the report once the two differ, so an earlier run is
    never read as the current one. Unchanged inputs always fingerprint the same, so a
    rerun that selects the same columns and cutoff keeps its scores.
    """
    fields = [retrieved_field, relevant_field] + ([id_field] if id_field else [])
    digest = hashlib.sha256()
    digest.update(json.dumps([k, fields], default=str).encode("utf-8"))
    for record in records:
        cells = [record.get(field) for field in fields]
        digest.update(json.dumps(cells, default=str).encode("utf-8"))
    return digest.hexdigest()


def get_rag_evaluators() -> dict:
    """Return a dictionary of all RAG evaluators."""
    return {
        "precision_at_k": RetrievalPrecisionEvaluator,
        "recall_at_k": RetrievalRecallEvaluator,
        "mrr": MRREvaluator,
        "ndcg": NDCGEvaluator,
        "context_relevance": ContextRelevanceEvaluator,
        "answer_faithfulness": AnswerFaithfulnessEvaluator,
        "answer_completeness": AnswerCompletenessEvaluator,
    }
