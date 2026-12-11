{
  "nbformat": 4,
  "nbformat_minor": 5,
  "metadata": {
    "jupytext": {
      "notebook_metadata_filter": "-all",
      "cell_metadata_filter": "-all",
      "text_representation": {
        "extension": ".md",
        "format_name": "markdown"
      }
    },
    "kernelspec": {
      "name": "python3",
      "language": "python",
      "display_name": "Python 3 (ipykernel)"
    }
  },
  "cells": [
    {
      "id": "f5031fac",
      "cell_type": "markdown",
      "source": "| suite | rev | turns | out tok | TTFT p50 (ms) | decode tok/s (weighted) | decode tok/s (mean) | tok/verify | prefix hit % | JCT (s) |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n| `humaneval` | `7dce6050` | 5 | 640 | 547.6 | **64.34** | 64.45 | 1.38 | 0.0% | 14.28 |\n| `mt-bench` | `e3a795c5` | 8 | 1024 | 528.3 | **61.73** | 65.09 | 2.34 | 6.3% | 21.39 |\n| `zeta-edit` | `main` | 5 | 640 | 534.7 | **74.95** | 78.97 | 1.88 | 0.0% | 11.13 |\n| `swe-multiturn` | `continuum-swe-v1` | 4 | 512 | 694.9 | **56.04** | 56.52 | 1.36 | 62.4% | 11.97 |",
      "metadata": {}
    }
  ]
}