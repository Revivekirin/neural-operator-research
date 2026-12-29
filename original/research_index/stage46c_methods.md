# Stage 4-6-C technical registry

## Dataset lineage and evaluation coverage

Identifiers below are relative to action_operator_research. SHA-256 identifies the manifest bytes.

|Identifier|SHA-256|Role|
|---|---|---|
|manifests/execution_operator.json|2e5348d1719aee182664d158a7e63711bbda1308b4d240fbc985c5b23336bedb|Previously inspected v1 transfer, 432 paths, 24 states, four sources|
|manifests/execution_operator_v2.json|8fb6efb738167c186b4840f6824dd2bba1bccee2efa5e30a158711e84e8b03de|Nominal robot data, physics shifts and source-disjoint partitions|
|manifests/stage46c_confirmation.json|6b3b44e3c1599d0b84a1591fc884e3f9d3e667048a9c32bdad936270d9803af0|New pre-opening comparison rule, sources 46 and 47, weights and data hashes|

The development tensor is diagnostics/stage46b/data.npz with its rows.json. Stage 4-6-B's 2,768 train and 640 validation paths exclude sine and synthetic design amplitude 0.18. The inspected v2 panel has 720 nominal runs including 48 novel states, 96 each at 25 and 5 Hz and 240 parameter changes. The new confirmation panel has 180, 24, 24 and 60 respectively from two resets of one task. There are 12 new states. All 2,808 reserved rows remain outside these fits and evaluations. The five rates give 20, 10, 5, 4 or 2 output intervals per policy step for 5, 10, 20, 25 or 50 Hz. Each interval is 0.01 s and contains five MuJoCo steps. Horizon lengths are 40, 80 and 160 intervals. The long cases use composite commands only.

[Loader](../scripts/s46b_data.py) and [audit](../scripts/s46c_audit.py) define reset X as q and v including fingers (9 each), world TCP position, row-major orientation, angular then linear TCP velocity, gripper memory (2), previous OSC translation and rotation error, and initial arm joint reference (7). Input A at each interval contains the seven clipped environmental commands, the same seven masked by policy update, and elapsed and period in units of 0.1 s. Targets Y are changes from the initial arm q and v (7+7), TCP position (3), rotation vector log(R R₀ᵀ) (3) and linear velocity (3). X uses train mean and coordinate standard deviations floored at 0.015. S contains the train RMS of each target block over valid points, repeated per coordinate. The training objective averages squared errors divided by S² over channels and time. Validation first averages within each path then across paths. Distances use SI before metric conversion.

## Mechanics

See [factors and simulate](../models/mechanical_causal_operator/physics.py), [refresh](../scripts/s46c_dynamic.py), [physical residual integration](../models/mechanical_causal_operator/__init__.py). Let Q=q−q₀, V=q̇, P be a six-component relative TCP position and small-angle rotation, b the gravity/velocity bias, D joint damping, and qᵣ the recorded initial arm reference. With identity matrices of the corresponding sizes,

    A = M⁻¹
    G = Jᵀ (J A Jᵀ + 0.001 I)⁻¹
    N = (I − G J A) M
    T = b + G [150 (g − P) − 2√150 J V] + N [10 (qᵣ − q₀ − Q) − 2√10 V] + rτ
    V⁺ = V + 0.002 A [clip(T,−l,l) − b − D V]
    Q⁺ = Q + 0.002 V⁺

Torque limits l are [80,80,80,80,80,12,12] Nm. At policy boundaries g_xyz = P_xyz + 0.05 u_xyz. For nonzero rotation g_rot = P_rot + 0.5 u_rot, otherwise the previous target persists. Initial g comes from controller state. Fixed J uses P=JQ. Changing J uses P⁺=P+0.002 J V⁺. The final three output channels are (JV)_xyz minus initial TCP velocity. Every 50 ms, except at t=0, refresh computes candidate M,J,b at predicted q,V with initial finger state held fixed. B adopts J, C adopts M, D adopts both, E adopts all three. A is frozen. New M,J imply new G,N. Bias cancels away from torque saturation. F is privileged replay of the full scene with simulator parameters, contact solver and controller restored. It is a reproducibility check. The [OSC control predictor](../scripts/s46c_predict.py) applies the existing ridge map to normalized predicted state, normalized X, A, (g_xyz−P_xyz)/0.05 and a constant. It uses its own predicted TCP at policy updates.

## Residual families and optimization

[Operator](../models/physics_causal_operator/__init__.py), [fit](../scripts/s46c_fit.py), [freeze](../scripts/s46c_freeze.py), [prediction](../scripts/s46c_predict.py).

    φ(t) = [t,sin(4t),cos(4t),sin(12t),cos(12t)]
    hᵢ = 0.04 Σⱼ≤ᵢ (W Aⱼ) ⊙ [1 + sin(tⱼ [1,…,32])]
    zᵢ = Σₖ₌₁⁴ Branchₖ(X_std,hᵢ,Aᵢ) Trunkₖ(φ(tᵢ))
    Ŷᵢ = Ybase,ᵢ + S ⊙ zᵢ

Time is in seconds and 0.04 is a feature scale. Branch is a two-hidden-layer SiLU MLP of width 64 with 4×23 outputs and Trunk has width 32. MLP control uses width 80 with X_std, Aᵢ, 0.01 Σⱼ≤ᵢ Aⱼ[0:14] and φ. GRU uses 48 hidden units on X_std and Aᵢ and a linear readout. Fixed POD uses the top four eigenvectors of the uncentered temporal Gram matrix of complete 160-step training residuals. Its coefficients depend on X_std, final h and 0.04 Σ A over the entire input. It is an offline comparator. The three bases are zero, frozen mechanical and OSC linear. Hybrid readouts start at zero.

Placement experiments share the mechanical causal network. Velocity uses dᵢ = ΔV_base,ᵢ + S_v zᵢ[7:14]. Acceleration replaces the second term by 0.01 Σⱼ≤ᵢ 10 S_v zⱼ[7:14] with 10 in s⁻¹. In both cases d₀=0, Qᵢ=0.01 [i V₀ + Σⱼ≤ᵢ dⱼ − dᵢ/2], Pᵢ=JQᵢ and Δv_tcp=(Jdᵢ)_xyz. Force uses rτ = [4,4,4,4,4,0.6,0.6] ⊙ tanh(zᵢ[0:7]) Nm for five substeps before clipping. Other variants use rτ=0. Unused readout channels do not affect the loss. Force is a latent control-equivalent correction, with no contact-force supervision.

AdamW at 0.003, default weight decay 0.01, gradient norm cap 1, seeds 42–44, 48 paths sampled with replacement per update at a shared duration drawn in proportion to training frequency, 800 updates, evaluation every 40. The minimum validation normalized MSE selects each checkpoint. Stage 4-6-B optimizer state was unavailable. Replaying from seed reproduced all 10 recorded losses and validation values for each of 24 comparable fits. Full and residual POD use different training targets and were excluded from the continuation comparison. [Evaluation](../scripts/s46c_eval.py) reports prediction errors and [subspace analysis](../scripts/s46c_spectrum.py) reports separate uncentered temporal projections by duration. For tensor Z stacked as channel-path rows, σ=svd(Z), p=σ/Σσ, effective rank=exp(−Σp log p). POD relative error is ‖Z−Z Uₖ Uₖᵀ‖F/‖Z‖F with training temporal eigenvectors U. The oracle substitutes evaluation eigenvectors. Absolute error multiplies by the block RMS magnitude. Frequency power is the one-sided real FFT periodogram including DC. Group dependence is between-group squared deviation divided by total squared deviation of paths, descriptive and unadjusted.
