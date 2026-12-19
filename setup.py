from setuptools import setup

setup(
    name="qwen_sparse_attn",
    version="1.0.1+mars3.10.2.6torch2.13",
    description=(
        "QSA sparse paged GQA attention for BF16 paged K/V caches -- "
        "Mars X201 / HTHPCC source port"
    ),
    long_description=(
        "Source port of the qwen_sparse_attn API (sparse paged GQA attention "
        "over paged BF16 K/V caches) to the Mars X201 GPU / HTHPCC "
        "(hpcc/mars) stack. Pure-Python + Triton package implementing the "
        "Triton qsa_sparse_paged_attention reference dataflow; no native "
        "extension, no cu-bridge build required."
    ),
    packages=["qwen_sparse_attn"],
    python_requires=">=3.10",
    install_requires=["torch", "triton"],
    classifiers=[
        "Operating System :: OS Independent",
        "Intended Audience :: Developers",
    ],
)