"""
Entry point for RAGAS evaluation.

Run from the project root:
    python -m evaluation.run_eval
"""

import os
import yaml
from evaluation.evaluator import run_evaluation
from utils.logger import get_logger

logger = get_logger(__name__)


def main():
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    logger.info("Starting RAGAS evaluation...")
    result = run_evaluation(config)

    print("\n" + "=" * 50)
    print("RAGAS Evaluation Results")
    print("=" * 50)
    print(f"  Context Precision  : {result['llm_context_precision_with_reference']:.4f}")
    print(f"  Context Recall     : {result['llm_context_recall']:.4f}")
    print(f"  Faithfulness       : {result['faithfulness']:.4f}")
    print(f"  Response Relevancy : {result['response_relevancy']:.4f}")
    print("=" * 50)

    avg = sum([
        result['llm_context_precision_with_reference'],
        result['llm_context_recall'],
        result['faithfulness'],
        result['response_relevancy'],
    ]) / 4
    print(f"  Overall Average    : {avg:.4f}")
    print("=" * 50 + "\n")

    return result


if __name__ == "__main__":
    main()
