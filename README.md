# EW-KD: Entropy-Weighted Knowledge Distillation

Entropy-Weighted Knowledge Distillation is a method that assigns dynamic importance weights to intermediate layers based on their output entropy during knowledge transfer.

## Core Idea

Standard distillation methods treat all intermediate layers equally. In this method, layers with higher entropy (more information) receive higher weights during distillation, enabling more targeted knowledge transfer.


## How to Run

```bash
pip install -r requirements.txt
cd distillation
python3 experiment_ewkd.py
