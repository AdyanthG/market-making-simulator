"""Setup configuration for market-making-simulator."""

from setuptools import setup, find_packages

setup(
    name="market-making-simulator",
    version="1.0.0",
    author="Adyanth Ganesh",
    author_email="adyanthganesh2025@gmail.com",
    description=(
        "Avellaneda-Stoikov optimal market-making simulator with inventory "
        "risk control, adverse selection modeling, and baseline benchmarking."
    ),
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/AdyanthG/market-making-simulator",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24",
        "pandas>=2.0",
        "matplotlib>=3.7",
        "scipy>=1.10",
    ],
    extras_require={
        "dev": ["pytest>=7.0"],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Office/Business :: Financial",
    ],
)
