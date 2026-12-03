
"""
Agentic RAG Data Auditor
- Ingests COCO annotations and training metrics.
- Retrieves relevant context using TF-IDF.
- Uses Gemini for grounded analysis.
- Exposes a Python bounding-box analysis tool.
"""

import os
import json
import argparse
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from google import genai


# ---------------- CONFIGURATION ----------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ANNOTATION_PATH = PROJECT_ROOT / "data" / "annotations" / "instances.json"
METRICS_PATH = PROJECT_ROOT / "outputs" / "logs" / "training_metrics.csv"

MODEL_NAME = "gemini-3.5-flash-lite"
TOP_K = 5

load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise EnvironmentError(
        "GEMINI_API_KEY not found. Configure it in the project .env file."
    )

client = genai.Client(api_key=API_KEY)


# ---------------- DOCUMENT INGESTION ----------------

def load_coco_annotations(path):
    """Load COCO annotations from a JSON file."""

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_training_metrics(path):
    """Load training metrics from a CSV file."""

    if not path.exists():
        print(f"Warning: Metrics file not found: {path}")
        return pd.DataFrame()

    return pd.read_csv(path)


def chunk_coco_data(coco_data):
    """
    Convert COCO annotation data into retrievable text chunks.
    Each chunk contains information about an image and its annotations.
    """

    images = {
        image["id"]: image
        for image in coco_data.get("images", [])
    }

    categories = {
        category["id"]: category["name"]
        for category in coco_data.get("categories", [])
    }

    annotations_by_image = {}

    for annotation in coco_data.get("annotations", []):
        image_id = annotation["image_id"]

        annotations_by_image.setdefault(
            image_id, []
        ).append(annotation)

    chunks = []

    for image_id, image in images.items():

        image_annotations = annotations_by_image.get(
            image_id, []
        )

        details = []

        for annotation in image_annotations:

            category_name = categories.get(
                annotation["category_id"],
                "unknown"
            )

            bbox = annotation.get("bbox", [])

            if len(bbox) == 4:
                x, y, width, height = bbox

                details.append(
                    f"Object category: {category_name}, "
                    f"bbox: x={x}, y={y}, "
                    f"width={width}, height={height}, "
                    f"area={width * height:.2f}"
                )

        chunk = (
            f"Image ID: {image_id}\n"
            f"Filename: {image.get('file_name', 'unknown')}\n"
            f"Image dimensions: "
            f"{image.get('width')} x {image.get('height')}\n"
            f"Number of annotations: {len(image_annotations)}\n"
            + "\n".join(details)
        )

        chunks.append(chunk)

    return chunks


def chunk_training_metrics(metrics_df):
    """Convert training metrics rows into text chunks."""

    chunks = []

    if metrics_df.empty:
        return chunks

    for index, row in metrics_df.iterrows():

        metric_text = ", ".join(
            f"{column}: {value}"
            for column, value in row.items()
        )

        chunks.append(
            f"Training metrics record {index + 1}: "
            f"{metric_text}"
        )

    return chunks


# ---------------- VECTOR STORE / RETRIEVAL ----------------

class TfidfVectorStore:
    """
    Lightweight local vector store using TF-IDF vectors
    and cosine similarity.
    """

    def __init__(self):
        self.documents = []
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            max_features=10000
        )
        self.document_vectors = None

    def add_documents(self, documents):
        """Add documents and build the vector index."""

        self.documents.extend(documents)

        if not self.documents:
            raise ValueError("No documents available for indexing.")

        self.document_vectors = self.vectorizer.fit_transform(
            self.documents
        )

    def retrieve(self, query, top_k=TOP_K):
        """Retrieve the most relevant documents."""

        if self.document_vectors is None:
            raise RuntimeError("Vector store has not been indexed.")

        query_vector = self.vectorizer.transform([query])

        similarities = cosine_similarity(
            query_vector,
            self.document_vectors
        ).flatten()

        top_indices = similarities.argsort()[::-1][:top_k]

        results = []

        for index in top_indices:

            score = float(similarities[index])

            if score > 0:
                results.append(
                    {
                        "document": self.documents[index],
                        "score": score
                    }
                )

        return results


# ---------------- PYTHON AUDIT TOOL ----------------

def analyze_bbox_annotations():
    min_area = 0.0
    max_area = 100000000.0
    """
    Analyze COCO bounding-box areas.

    Args:
        min_area: Minimum acceptable bounding-box area in pixels.
        max_area: Maximum acceptable bounding-box area in pixels.

    Returns:
        Statistics about bounding-box areas and suspicious annotations.
    """

    coco_data = load_coco_annotations(ANNOTATION_PATH)

    categories = {
        category["id"]: category["name"]
        for category in coco_data.get("categories", [])
    }

    annotations = coco_data.get("annotations", [])

    if not annotations:
        return {
            "error": "No annotations found in the COCO dataset."
        }

    areas = []
    suspicious_boxes = []
    category_counts = {}

    for annotation in annotations:

        bbox = annotation.get("bbox", [])

        if len(bbox) != 4:
            suspicious_boxes.append(
                {
                    "annotation_id": annotation.get("id"),
                    "reason": "Invalid bbox format"
                }
            )
            continue

        x, y, width, height = bbox

        category_name = categories.get(
            annotation.get("category_id"),
            "unknown"
        )

        category_counts[category_name] = (
            category_counts.get(category_name, 0) + 1
        )

        area = width * height

        areas.append(area)

        if (
            width <= 0
            or height <= 0
            or area < min_area
            or area > max_area
        ):
            suspicious_boxes.append(
                {
                    "annotation_id": annotation.get("id"),
                    "image_id": annotation.get("image_id"),
                    "category": category_name,
                    "bbox": bbox,
                    "area": round(area, 2),
                    "reason": "Outside acceptable area range"
                }
            )

    if not areas:
        return {
            "error": "No valid bounding-box areas found."
        }

    return {
        "total_annotations": len(annotations),
        "valid_bbox_count": len(areas),
        "category_distribution": category_counts,
        "minimum_area": round(min(areas), 2),
        "maximum_area": round(max(areas), 2),
        "mean_area": round(sum(areas) / len(areas), 2),
        "suspicious_box_count": len(suspicious_boxes),
        "suspicious_boxes": suspicious_boxes[:20]
    }
def analyze_training_metrics():
    """
    Analyze training and validation metrics to identify
    best performance, convergence, and possible overfitting.
    """
    metrics_df = load_training_metrics(METRICS_PATH)

    if metrics_df.empty:
        return {
            "error": "Training metrics CSV is empty."
        }

    best_val_dice_row = metrics_df.loc[metrics_df["val_dice"].idxmax()]
    best_val_iou_row = metrics_df.loc[metrics_df["val_iou"].idxmax()]
    best_val_loss_row = metrics_df.loc[metrics_df["val_loss"].idxmin()]

    final_row = metrics_df.iloc[-1]

    loss_gap = float(final_row["val_loss"] - final_row["train_loss"])
    dice_gap = float(final_row["train_dice"] - final_row["val_dice"])
    iou_gap = float(final_row["train_iou"] - final_row["val_iou"])

    possible_overfitting = (
        loss_gap > 0
        and dice_gap > 0.10
        and iou_gap > 0.10
    )

    result = {
        "total_epochs": int(len(metrics_df)),
        "best_validation_dice": {
            "epoch": int(best_val_dice_row["epoch"]),
            "value": float(best_val_dice_row["val_dice"])
        },
        "best_validation_iou": {
            "epoch": int(best_val_iou_row["epoch"]),
            "value": float(best_val_iou_row["val_iou"])
        },
        "lowest_validation_loss": {
            "epoch": int(best_val_loss_row["epoch"]),
            "value": float(best_val_loss_row["val_loss"])
        },
        "final_epoch_metrics": {
            "epoch": int(final_row["epoch"]),
            "train_loss": float(final_row["train_loss"]),
            "val_loss": float(final_row["val_loss"]),
            "train_dice": float(final_row["train_dice"]),
            "val_dice": float(final_row["val_dice"]),
            "train_iou": float(final_row["train_iou"]),
            "val_iou": float(final_row["val_iou"]),
            "learning_rate": float(final_row["learning_rate"])
        },
        "final_train_validation_gaps": {
            "loss_gap": loss_gap,
            "dice_gap": dice_gap,
            "iou_gap": iou_gap
        },
        "possible_overfitting": possible_overfitting
    }

    return result

# ---------------- GEMINI RAG AUDITOR ----------------

def build_auditor():
    """Build the RAG index from annotations and metrics."""

    coco_data = load_coco_annotations(ANNOTATION_PATH)

    metrics_df = load_training_metrics(METRICS_PATH)

    annotation_chunks = chunk_coco_data(coco_data)

    metric_chunks = chunk_training_metrics(metrics_df)

    all_documents = (
        annotation_chunks + metric_chunks
    )

    vector_store = TfidfVectorStore()

    vector_store.add_documents(all_documents)

    print("\nRAG INGESTION COMPLETED")
    print(f"Annotation chunks: {len(annotation_chunks)}")
    print(f"Metrics chunks: {len(metric_chunks)}")
    print(f"Total indexed documents: {len(all_documents)}")

    return vector_store


def ask_auditor(vector_store, question):
    """Retrieve relevant evidence and ask Gemini to audit it."""

    retrieved_documents = vector_store.retrieve(
        question,
        top_k=TOP_K
    )

    context = "\n\n".join(
        (
            f"Relevance score: {item['score']:.4f}\n"
            f"{item['document']}"
        )
        for item in retrieved_documents
    )

    if not context:
        context = (
            "No relevant documents were retrieved. "
            "Do not invent dataset-specific facts."
        )

    prompt = f"""
You are an expert AI/ML Data Quality Auditor.

Your task is to audit a robotic-arm segmentation dataset
and its model training results.

Use the retrieved context as evidence.
Do not invent numerical results.
Clearly distinguish evidence from recommendations.

When appropriate, use the Python tool
analyze_bbox_annotations to calculate bbox statistics.

Retrieved Context:
{context}

User Question:
{question}

Provide:
1. Direct answer
2. Evidence from retrieved context
3. Data quality concerns
4. Actionable recommendations
"""

    chat = client.chats.create(
    model=MODEL_NAME,
    config={
        "tools": [
            analyze_bbox_annotations,
            analyze_training_metrics
        ],
        "temperature": 0.2
    }
)

    response = chat.send_message(prompt)

    return response.text


# ---------------- DEMONSTRATION SCENARIOS ----------------

DEMO_SCENARIOS = {
    "1": (
        "Analyze the statistical health of the COCO dataset. "
        "Identify suspiciously small bounding boxes, "
        "describe the category distribution, and explain "
        "possible annotation quality issues. "
        "Use the Python bounding-box analysis tool."
    ),

    "2": (
    "Audit the training metrics using the Python "
    "analyze_training_metrics tool. "
    "Report the total epochs, best validation Dice, "
    "best validation IoU, and lowest validation loss "
    "with their corresponding epochs. "
    "Compare final training and validation metrics. "
    "Determine whether possible overfitting is detected "
    "by the Python tool, and explain the evidence. "
    "Recommend specific improvements based on the "
    "computed results and retrieved context. "
    "Do not invent metric values."
)
}


def main():
    """Run the interactive auditor."""

    parser = argparse.ArgumentParser(
        description="Agentic RAG Data Auditor"
    )

    parser.add_argument(
        "--demo",
        choices=["1", "2"],
        help="Run demo scenario 1 or 2."
    )

    args = parser.parse_args()

    vector_store = build_auditor()

    if args.demo:

        question = DEMO_SCENARIOS[args.demo]

        print(f"\nRunning Demo Scenario {args.demo}...\n")

        answer = ask_auditor(
            vector_store,
            question
        )

        print("\nAUDITOR RESPONSE")
        print("=" * 60)
        print(answer)

    else:

        print("\nAgentic RAG Auditor is ready.")
        print("Type 'exit' to stop.\n")

        while True:

            question = input(
                "Ask your dataset auditor: "
            ).strip()

            if question.lower() in {"exit", "quit"}:
                break

            if not question:
                continue

            try:

                answer = ask_auditor(
                    vector_store,
                    question
                )

                print("\nAUDITOR RESPONSE")
                print("=" * 60)
                print(answer)
                print("=" * 60 + "\n")

            except Exception as error:

                print(
                    f"\nAuditor error: {error}\n"
                )


if __name__ == "__main__":
    main()
