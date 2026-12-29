# What the maps can identify

## A and F

For each observation the frozen transformer computes H in R^(8×7×4096) from instruction, two images and proprioception. Cached learning estimates f(H) in R^(8×7). Slots represent planned commands, not future images. Inference is deterministic given H and weights in evaluation mode. The chunk is open loop within each replan. Mixing slots is permissible for this policy and would violate a streaming command-prefix requirement for a dynamics predictor. Distillation estimates an available teacher. Demonstration L1 estimates coordinatewise conditional medians under the sampled window weights. Hidden state aliasing, clipping and multimodal demonstration choices obstruct identification of a unique optimal policy.

Fixed and warped trunks evaluate finite expansions on a specified grid. The integrated head selects a smooth XYZ rate in an eight-dimensional subspace of L²([0,0.4],R³). Training identifies cell measurements at best. Functions integrating to zero on all supervised cells remain invisible outside that ansatz. The learned branch always sees a fixed token array. A coordinate input or interpolation routine alone supplies no convergence theorem.

Projection diagnostics map (T,Y,mask) to fitted coefficients with access to labels. Coordinate controls instead map fixed 128-dimensional GRU summaries augmented by 1 to 28 coefficients. No future labels are available during closed-loop action prediction.

## B

The physical target is a sampled solution map (x₀, u, controller, parameters) ↦ y(t). Commands are piecewise constant with discrete goal updates. In 4-5 the learner receives R^51 × R^(8×16) and returns R^(8×23). The 51 entries include nine positions and velocities each, TCP position, rotation matrix and twist, gripper memory, OSC goal offsets in translation and rotation, and seven reference joints. At each slot u concatenates seven clipped held commands, seven update-only values, age and period measured in 50 ms units. States are sampled every 25 simulator ticks. Outputs relative to the initial value concatenate seven joint angles, seven joint velocities, TCP translation, log(R_t R₀ᵀ) and linear velocity. See scripts/s45_data.py lines 48–135 and diagnostics/stage45/schema.json.

A simulator restored with full integration state and controller memory can be replayed under fixed assets and settings. The reduced x₀ omits object, contact and other simulator state. Distinct scenes can map to identical inputs. Prediction from this encoding need not be single valued physically. The causal restriction is equality of output prefixes for equal input prefixes at fixed x₀. Full-sequence regression is allowed to violate it. The rate split changes actual command updates and age/period, retaining the eight output times. V2 varies controller gains, mass, friction and limits, task, rate and horizon. These are collection factors. No model performance follows from their presence.

## C, D, E and G

Inverse tracking would require a desired trajectory, feasible command set, initial conditions, cost and selection among equivalent controls. Saturation alone can make the inverse many-to-one in the forward direction. Geometry conditioning would require a specified aligned scene representation. No empirical function class or identifiability claim is assigned to either. Controlled projection tests operate in masked finite Euclidean spaces. General input-grid convergence remains open.

G composes policy, unnormalization, OSC, environment and repeated observation. Outcomes are binary simulator predicates conditional on a scene, instruction, checkpoint and execution schedule. A paired difference estimates a finite-panel contrast. The distribution over states changes with the policy. Offline loss and closed-loop utility are different estimands.

## Active 4-6-B preprocessing

scripts/s46b_data.py lines 14–46 downsamples 500 Hz boundaries to 100 Hz. X has the same 51 fields, U repeats seven native command channels for H=100/hz samples, Y records 23 changes and tau records signed maximum-absolute torque per joint over each five-tick block. Padded arrays have 160 rows with valid lengths L=40,80,160. This is an input/target cache. Which channels a final model uses needs separate verification. IDs 46 and 47 and reserved protocols are skipped. Sine and selected .18 amplitudes are filtered outside test. The reason for the ID exclusions is unresolved. Version 1 is appended as external data. scripts/s46b_reference.py lines 1–25 replays full privileged physics and asserts equality of seven fields. An exact simulator replay with known scene and parameters cannot serve as evidence of a learned model's generalization.
