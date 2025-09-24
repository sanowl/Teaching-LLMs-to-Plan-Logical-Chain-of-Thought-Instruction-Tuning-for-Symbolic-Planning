Teaching LLMs to Plan: Logical Chain-of-Thought Instruction Tuning for Symbolic Planning

Purpose
- This repository provides a compact, reproducible implementation for instruction tuning language models to produce logically grounded chain-of-thought (CoT) and valid action sequences for symbolic planning. It combines a classical STRIPS planner (for ground-truth supervision) with data generation, verification, and LoRA-based supervised fine-tuning.

Scope and Components
- STRIPS engine with BFS search to compute optimal reference plans.
- BlocksWorld domain (PickUp, PutDown, Unstack, Stack) with standard preconditions and effects.
- Dataset generator that emits CoT traces by verifying preconditions and enumerating add/delete effects per step.
- Verifier that checks executability and goal satisfaction of predicted plans.
- Training (LoRA), inference, and evaluation scripts built on widely used open-source libraries.

Method Overview
- Data generation: STRIPS + BFS → optimal plan π* and logical CoT traces (state-checked preconditions and add/delete effects at each step).
- Supervision: SFT with LoRA on targets containing CoT + plan.
- Inference: model produces reasoning and a grounded action list under the header `Plan:`.
- Evaluation: exact simulation for executability and goal satisfaction; compute exact match and optimality gap with respect to π*.

```
Domain/Problem  ──► BFS Planner ──► CoT+Plan Dataset ──► LoRA SFT ──► Inference ──► Simulation & Metrics
   (STRIPS)         (optimal π*)     (verified steps)      (HF/PEFT)        (LLM)        (success, exec, gap)
```

Mathematical Formulation
- A STRIPS planning problem is P = (S, A, γ, s₀, G):
  - S: set of states; each state s ∈ S is a set of ground atoms.
  - A: set of ground actions; each a ∈ A is a triple (pre(a), add(a), del(a)).
  - γ: transition function; s₀: initial state; G ⊆ S: goal atoms.
- Applicability: a is applicable in s iff pre(a) ⊆ s.
- Transition: γ(s, a) = (s \ del(a)) ∪ add(a).
- Plan validity: For π = (a₁, …, a_k), let s_t = γ(s_{t−1}, a_t) with s_0 = s₀; π is valid if each a_t is applicable in s_{t−1}.
- Goal satisfaction: π succeeds if G ⊆ s_k. BFS on the unweighted state graph returns a plan of minimal length k* when a solution exists.
- Logical CoT: At step t, we record (i) precondition checks p ∈ pre(a_t) with indicator 1[p ∈ s_{t−1}], and (ii) effects via Δ⁺_t = s_t \ s_{t−1}, Δ⁻_t = s_{t−1} \ s_t.

Worked Example (BlocksWorld)
- Initial stacks (bottom→top): [A], [B, C]
- Initial atoms: { OnTable(A), OnTable(B), On(C,B), Clear(A), Clear(C), HandEmpty }
- Goal stacks (bottom→top): [A, B, C]
- Goal atoms: { OnTable(A), On(B,A), On(C,B) }

Minimal optimal plan π* (length 6):
  1. Unstack(C,B)
  2. PutDown(C)
  3. PickUp(B)
  4. Stack(B,A)
  5. PickUp(C)
  6. Stack(C,B)

Selected step traces (preconditions and deltas):

Step 1: Unstack(C,B)
  Preconditions: { On(C,B), Clear(C), HandEmpty } = all satisfied
  Δ⁺: { Holding(C), Clear(B) }
  Δ⁻: { On(C,B), Clear(C), HandEmpty }

Step 4: Stack(B,A)
  Preconditions: { Holding(B), Clear(A) } = all satisfied
  Δ⁺: { On(B,A), HandEmpty, Clear(B) }
  Δ⁻: { Holding(B), Clear(A) }

Final: G ⊆ s₆ holds with OnTable(A), On(B,A), On(C,B).

Metrics (reported by `scripts/eval.py`)
- Success rate: (1/N) ∑_i 1[G_i ⊆ s_{i,final}].
- Executability rate: (1/N) ∑_i 1[all predicted steps are applicable].
- Valid-action fraction: (1/N) ∑_i (valid_steps_i / predicted_steps_i).
- Exact match: (1/N) ∑_i 1[π̂_i = π*_i] where π*_i is the BFS plan.
- Optimality gap (all): (1/N) ∑_i (|π̂_i| − |π*_i|); also reported over executable predictions only.

Quickstart
1) Create dataset (JSONL):
   - `python scripts/generate_dataset.py --out data/train.jsonl --n-problems 500 --min-blocks 3 --max-blocks 5`
   - `python scripts/generate_dataset.py --out data/val.jsonl   --n-problems 100 --min-blocks 3 --max-blocks 5 --seed 1234`

2) Verify a generated sample:
   - `python scripts/verify_plan.py --sample data/train.jsonl`

3) Train with LoRA (ready configs):
   - Small model: `python scripts/train_lora.py --config configs/train_tinyllama.yaml`
   - 7B model: `python scripts/train_lora.py --config configs/train_mistral7b.yaml`
   - Example (same as tinyllama): `python scripts/train_lora.py --config configs/train_lora.example.yaml`

4) Evaluate on held-out set:
   - `python scripts/eval.py --model checkpoints/tinyllama_blocks --data data/val.jsonl`
   - Outputs JSON with: `success_rate`, `exec_ok_rate`, `avg_valid_action_fraction`, `avg_invalid_steps`, `avg_pred_plan_len`, `avg_opt_plan_len`, `exact_match_rate`, `avg_optimality_gap_all`, `avg_optimality_gap_exec_only`.

Data Format
- Each JSONL record contains:
  - `input`: domain, initial state, and goal specification as a prompt.
  - `target`: logical CoT (explicit precondition/effect checks) and the final plan.
  - `meta`: domain metadata and the BFS-optimal plan for evaluation.

Base Models and Hyperparameters
- TinyLlama 1.1B Chat: `configs/train_tinyllama.yaml` (lr=2e-4, r=16, alpha=32, dropout=0.05, max_length=1024; batch=2, grad_accum=8).
- Mistral 7B Instruct v0.2: `configs/train_mistral7b.yaml` (lr=1.5e-4, r=16, alpha=32, dropout=0.05; batch=1, grad_accum=16).
- Adjust batch size and gradient accumulation according to hardware; LoRA target modules default to q/k/v/o projections.

Notes
- BlocksWorld instances are solved with BFS on the STRIPS state space to obtain optimal supervision and verifiable intermediate steps.
- Additional classical domains (e.g., Gripper, Logistics) can be added by defining their schemas and registering them with the generator.

Reproducibility
- Use `--seed` for dataset generation and set training seeds (see configs) to stabilize results.
- Start with shorter plans and scale to larger instances.
- Use `verify_plan.py` to confirm executability and exact goal satisfaction of targets.

Citation
- Please cite the original paper proposing this approach:

  Pulkit Verma, Ngoc La, Anthony Favier, Swaroop Mishra, and Julie A. Shah. “Teaching LLMs to Plan: Logical Chain-of-Thought Instruction Tuning for Symbolic Planning.” arXiv:2509.13351 (2025). DOI: 10.48550/arXiv.2509.13351.

  BibTeX:

  ```bibtex
  @article{verma2025teaching,
    title   = {Teaching LLMs to Plan: Logical Chain-of-Thought Instruction Tuning for Symbolic Planning},
    author  = {Verma, Pulkit and La, Ngoc and Favier, Anthony and Mishra, Swaroop and Shah, Julie A.},
    journal = {arXiv preprint arXiv:2509.13351},
    year    = {2025},
    doi     = {10.48550/arXiv.2509.13351}
  }
  ```

License
- No explicit license is included. Add a license if you intend to distribute or modify this work.
