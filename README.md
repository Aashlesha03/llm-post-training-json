# LLM Sequential Post-Training Pipeline

This project implements a two-stage fine-tuning pipeline for improving structured output (JSON) in large language models.

## Overview

* Stage 1: Instruction tuning using Alpaca dataset
* Stage 2: JSON-specific tuning using teacher-generated data
* Evaluation across three checkpoints:

  * Base model
  * After Stage 1
  * After Stage 2

## Results

* Base Model: 23.23% JSON validity
* Stage 1: 51.52%
* Stage 2: 51.52%

## Key Features

* LoRA-based efficient fine-tuning
* Multi-stage training pipeline
* Structured output optimization
* JSON validity evaluation

## Project Structure

* scripts/ → training, inference, evaluation
* outputs/ → results and metrics
* prompts/ → dataset generation
* configs/ → API configs
* REPORT.md → full report

## Notes

* Model weights and large datasets are excluded
* This project focuses on training pipeline + evaluation

