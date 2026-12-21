"""Setup configuration for NanoServe."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="nanoserve",
    version="0.1.0",
    author="NanoServe Contributors",
    description="LLM serving engine with modern inference optimizations",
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
        "torch>=2.7.1,<2.8.0",
        "transformers>=4.41.2,<4.42.0",
        "fastapi>=0.110.0,<0.111.0",
        "uvicorn[standard]>=0.28.0,<0.29.0",
        "pydantic>=2.13.4,<3.0.0",
        "numpy>=1.26.4,<2.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=9.0.2,<10.0.0",
            "pytest-cov>=6.0.0,<7.0.0",
            "pytest-asyncio>=0.21.1,<1.0.0",
            "black>=26.10.1,<27.0.0",
            "flake8>=6.1.0,<7.0.0",
            "mypy>=1.7.1,<2.0.0",
            "pre-commit>=3.4.0,<5.0.0",
        ],
        "benchmark": [
            "matplotlib>=3.10.0,<4.0.0",
            "pandas>=2.1.4,<3.0.0",
            "psutil>=7.1.3,<8.0.0",
        ],
        "triton": [
            "triton>=3.3.1,<3.4.0; platform_system == 'Linux' and platform_machine == 'x86_64'",
        ],
        "quantization": [
            "bitsandbytes>=0.48.2,<0.49.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "nanoserve=nanoserve.api:main",
        ],
    },
)
