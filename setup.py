"""Setup configuration for NanoServe."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="nanoserve",
    version="0.1.0",
    author="NanoServe Contributors",
    description="A production-grade LLM serving engine built from scratch",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Siddhesh-source/nanoserve",
    packages=find_packages(exclude=["tests", "benchmarks", "examples"]),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.35.0",
        "fastapi>=0.104.0",
        "uvicorn[standard]>=0.24.0",
        "pydantic>=2.0.0",
        "numpy>=1.24.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "pytest-asyncio>=0.21.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.5.0",
            "pre-commit>=3.4.0",
        ],
        "benchmark": [
            "matplotlib>=3.7.0",
            "pandas>=2.0.0",
            "psutil>=5.9.0",
        ],
        "triton": [
            "triton>=2.1.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "nanoserve=nanoserve.api:main",
        ],
    },
)
