"""
Lesson 01 - Model Comparison in LangChain
This example shows how to compare different AI models.
"""

import os
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_ollama import ChatOllama

load_dotenv(Path(__file__).with_name(".env"))


def compare_models():
    print("Comparing Ollama Models\n")

    prompt = "Explain recursion in programming in one sentence."
    results = []
    base_url = os.getenv("AI_ENDPOINT", "http://localhost:11434")
    model_names = os.getenv(
        "OLLAMA_COMPARISON_MODELS",
        "tinyllama:latest,llama3.2:latest",
    ).split(",")
    model_names = [name.strip() for name in model_names if name.strip()]

    for model_name in model_names:
        print(f"\nTesting: {model_name}")
        print("-" * 50)

        model = ChatOllama(
            model=model_name,
            base_url=base_url,
            temperature=0,
        )

        start_time = time.perf_counter()
        try:
            response = model.invoke(prompt)
            duration = (time.perf_counter() - start_time) * 1000
            content = str(response.content)
            results.append((model_name, duration, len(content)))

            print(f"Response: {content}")
            print(f"Time: {duration:.0f}ms")
        except Exception as exc:
            print(f"Error: {exc}")

    print("\nComparison complete!")
    print("\nKey Observations:")
    if not results:
        print("   - No model produced a successful response.")
        return

    fastest = min(results, key=lambda result: result[1])
    longest = max(results, key=lambda result: result[2])

    print(f"   - Fastest: {fastest[0]} ({fastest[1]:.0f}ms)")
    print(f"   - Longest response: {longest[0]} ({longest[2]} characters)")
    print("   - Set OLLAMA_COMPARISON_MODELS in .env to choose models")


if __name__ == "__main__":
    compare_models()