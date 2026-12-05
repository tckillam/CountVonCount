# CountVonCount architecture

CountVonCount (CVC) extends Neural Task Programming (NTP) with a state-evolution memory so a policy can act on information that is not in the current observation, such as how many times a button has already been pressed.
It keeps the NTP network, program hierarchy and interpreter unchanged and adds one extra input, a fixed-size context vector assembled from what has happened so far in the episode.
This document describes how CVC is built.
Results are in `results/latest_results.md`, datasets in `docs/datasets.md`, the training and evaluation protocol in `docs/training_and_eval.md`, and the published checkpoints on [Hugging Face](https://huggingface.co/CSC2626/cvc).

## 1. NTP refresher

NTP is a reactive hierarchical policy in which a demonstration serves as the task spec and a call stack of programs executes the task.
At each step one shared network sees the current program, a scoped slice of the demo and the current state, and emits the next program, its arguments when it is a primitive, the demo sub-window for a non-primitive child and whether the current program ends after the call.
The recursion lives in the interpreter rather than the network, so the forward pass is a pure batched function and training is ordinary supervised learning over single decisions.
The core has no recurrent state, so the position within the task must be inferable from the state and the scoped demo.

## 2. Why a memory

That assumption fails whenever the same state demands different actions.
Pressing a button n times is the clearest case because every press leaves the scene looking the same, so pressing again and stopping have identical inputs but different targets and a reactive network loops.
The same ambiguity appears in long orderings and after a disturbance, when the state no longer says how far along the task the run is.
CVC resolves it by making history explicit with a compact non-learned buffer of states, visual changes and completed program calls, plus a small learned projection that turns the buffer into the extra context the NTP core consumes.

## 3. Architecture at a glance

![CVC architecture — trained and frozen components](countvoncount_state_based_architecture.png)

The NTP pathway is unchanged, while the CVC pathway feeds logged image pairs through frozen DINOv3 and DeltaTok into memory slots, projects the slots and concatenates the result into the core network's first layer.
Blue boxes are trained and grey boxes are frozen or pretrained.

## 4. The memory

![Memory slots and their projections](state_based_memory_with_program_history.png)

The 33 slots are one cover slot holding the reset state, six rolling-window slots holding three state and delta pairs at a fixed lag, ten keyframe-album slots holding five delta and state pairs and sixteen program-history slots holding program, argument and success entries.
Every row carries a valid bit and empty slots are zeroed.
Visual change is encoded by frozen DINOv3 ViT-B/16 features passed to DeltaTok gDelta, giving one 768-dimensional token per frame pair.
Two kinds of pair are stored, namely rolling pairs at a fixed lag and one album pair per primitive call end.
The lag is fixed at 25 for the counting tasks and 15 for the others and is not re-tuned per dataset.
SlotProjection is the only learned memory component.
State rows pass through a linear map to 32 values, delta rows through a linear map from 768 to 32 values and history rows through embeddings of program, argument and success flag to 32 values.
Each row's 32 values plus its valid bit give 33 values, and 33 slots flatten to a 1089-value context that is concatenated into the core's first fully connected layer.
State normalisation is fitted on training states and stored with the checkpoint.

## 5. How the memory is driven

The buffer is non-learned and driven by a fixed protocol that is identical in training and inference, so the context at any decision is the same in both.
It is reset with the cover state once per episode, refreshed with the current state and frame on every control step, and updated once per program call when that call returns, with children recorded before their parent.
A primitive call also appends one album pair, and every completed call appends one history entry carrying its success flag.
The interpreter replays each primitive call's per-step states and frames through the buffer during a rollout.
For counting, the number of press entries in the history is the number of presses performed, which is the signal a reactive core has nowhere to keep.

## 6. Training and evaluation paths

The only difference between training and rollout is where the delta tokens come from.
Training reads cached tokens embedded in the dataset, so no images are loaded and the memory context is rebuilt by replaying each episode's logged timeline.
Evaluation computes tokens live from the rollout camera with DINOv3 and DeltaTok, because closed-loop frame pairs were never seen during training and cannot be looked up.
The memory and its projection are shared, and only the token source changes.

## 7. What CVC changes

CVC adds the 33-slot buffer, its driving protocol, frozen DINOv3 and DeltaTok, SlotProjection and the 1089-value context input.
The single-component ablation keeps this layout and zeroes inactive slot groups in the projected context; see `docs/ablation_plan.md`.
The NTP network, program vocabulary, scoping, training objective and interpreter are unchanged.
Models are trained with context and history dropout of 0.15, gradient clipping, best-validation checkpointing, two seeds per task and fixed lags without re-probing.

## References

The paper is Xu et al., Neural Task Programming: Learning to Generalize Across Hierarchical Tasks, ICRA 2018, available at [arXiv:1710.01813](https://arxiv.org/abs/1710.01813).
The authors' network diagram is available at [StanfordVL/ntp/implementation.pdf](https://github.com/StanfordVL/ntp/blob/master/implementation.pdf).
