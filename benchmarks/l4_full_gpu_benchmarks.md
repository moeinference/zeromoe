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
      "id": "5547e23e",
      "cell_type": "markdown",
      "source": "| suite | rev | turns | out tok | TTFT p50 (ms) | decode tok/s (weighted) | decode tok/s (mean) | tok/verify | prefix hit % | JCT (s) |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n| `humaneval` | `7dce6050` | 5 | 640 | 300.2 | **80.71** | 80.85 | 1.39 | 0.0% | 9.63 |\n| `mt-bench` | `e3a795c5` | 8 | 1024 | 288.7 | **79.01** | 79.53 | 1.39 | 6.3% | 15.21 |\n| `zeta-edit` | `main` | 5 | 640 | 269.9 | **105.78** | 110.46 | 2.18 | 0.0% | 7.53 |\n| `swe-multiturn` | `continuum-swe-v1` | 4 | 512 | 549.5 | **85.12** | 89.80 | 1.92 | 62.4% | 8.25 |",
      "metadata": {}
    }
  ]
}