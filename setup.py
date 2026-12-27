from setuptools import find_packages, setup

with open("requirements.txt") as f:
    install_requires = [line for line in f.read().splitlines() if not line.startswith("#")]

setup(
    name="unpaired_align",
    version="0.1.0",
    packages=find_packages(exclude=["tests"]),
    license="MIT",
    install_requires=install_requires,
    extras_require={"dev": ["pytest", "ruff"]},
    author="Rob van Gastel",
    description="Aligning image and text embeddings without image-text pairs.",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.10",
)
