
from pathlib import Path
from setuptools import setup, find_namespace_packages

readme = Path(__file__).parent / "README.md"

setup(
    name="buysmart-agent",
    version="1.0.0",

    description=(
        "An agentic AI shopping assistant with adaptive "
        "search, preference-aware ranking, pricing risk "
        "analysis and LLM observability."
    ),

    long_description=(
        readme.read_text(encoding="utf-8")
        if readme.exists()
        else ""
    ),

    long_description_content_type="text/markdown",

    package_dir={"": "src"},

    packages=find_namespace_packages(
        where="src",
        include=["shopping_agent", "shopping_agent.*"],
    ),

    python_requires=">=3.11",

    install_requires=[
        "langgraph",
        "langchain-groq",
        "langchain-core",
        "google-search-results",
        "streamlit",
        "python-dotenv",
        "pydantic>=2.0",
    ],

    extras_require={
        "dev": ["pytest"],
    },

    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3.11",
    ],

    keywords=[
        "agentic-ai",
        "langgraph",
        "langchain",
        "groq",
        "shopping-assistant",
        "streamlit",
        "serpapi",
        "llm-observability",
    ],
)
