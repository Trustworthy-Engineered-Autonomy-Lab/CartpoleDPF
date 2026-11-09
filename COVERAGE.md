# Corrected likelihood ("coverage") for the CartPole DPF

This document explains how the corrected likelihood is computed, what every
parameter means, and what each script does. The method follows Section 4 of
the L4DC 2027 draft (*Robust DPF*); equation numbers below refer to that draft.

Files involved:

| file | role |
|---|---|
| [coverage.py](coverage.py) | the `CoverageModel`: fitting, ID/OOD labels, the corrected likelihood |
| [coverage_fit.py](coverage_fit.py) | fits a `CoverageModel` for a trained checkpoint and saves it |
| [dpf.py](dpf.py) | the particle filter; calls the correction inside `compute_likelihoods` |
| [evaluate.py](evaluate.py) | risk of the nominal vs corrected filter, label rates, β sweep, ablations |
| [evaluate_plots.py](evaluate_plots.py) | error-vs-state and likelihood-divergence figures |
| [visualize_corrected.py](visualize_corrected.py) | side-by-side animation of the two filters on one trajectory |
| [config/config.yaml](config/config.yaml) | the `coverage:` section holds all fitting parameters |

---

## 1. The idea in one paragraph

The DPF weights each particle by a learned likelihood ℓθ(y | x). Training only
constrains ℓθ where training data are dense, so on unfamiliar states or images
ℓθ can be confidently wrong, and because weights are normalised, one wrongly
high value can take most of the weight. The correction keeps the filter and
changes only the likelihood. It labels every state and every image as
**in distribution (ID)** or **out of distribution (OOD)** using
highest-density regions of the training data. It keeps ℓθ where both are ID,
and elsewhere replaces it with a value derived under explicit assumptions.

## 2. Notation: paper ↔ code

In CartPole the likelihood network only reads the **pose** (cart position `x`,
pole angle `θ`), never the velocities. So everywhere below, "state" means the
pose (x, θ), with θ treated as periodic on [−π, π].

| paper | meaning | code |
|---|---|---|
| x | state (here: pose (x, θ)) | `x`, `theta` |
| y | observation (image) | encoder output `encoding` |
| ℓθ(y \| x) | learned likelihood | `dpf.likelihood_xtheta(enc, x, theta)` |
| p_train(x) | density of training states | `CoverageModel.state_logdensity` (log) |
| q_train(y) | density of training images | `CoverageModel.image_logdensity` (log, of encoder features) |
| τ_x, τ_y | HDR thresholds | `log_tau_x`, `log_tau_y` (stored as logs) |
| z_x(x) | OOD label of a state, in [0, 1] (0/1 with hard labels) | `CoverageModel.state_ood` |
| z_y(y) | OOD label of an image, in [0, 1] (0/1 with hard labels) | `CoverageModel.image_ood` |
| κ_x, κ_y | sigmoid sharpness of the labels (not in the paper; ∞ = paper's hard labels) | config `kappa_x`, `kappa_y` |
| δ_x, δ_y | HDR levels | config `delta_x`, `delta_y` |
| α | rate of OOD images at ID states | `alpha` (estimated: `alpha_hat`) |
| β | rate of OOD images at OOD states | `beta` (hyperparameter) |
| ℓ̄(y) | likelihood of a typical ID state | `CoverageModel.reference_likelihood` |
| x̄(x) | nearest ID state | `CoverageModel.nearest_id_state` |

Note: an image is OOD if its **encoder features** are in a low-density region;
the raw pixels are never used directly.

## 3. The corrected likelihood (eqs. 10 and 11)

### Labels: sigmoid or hard

The paper labels states and images with hard indicators, z = 1[density < τ].
The code by default uses a **sigmoid of the log-density margin** instead:

    z_x(x) = sigmoid( k_x · [log τ_x − log p̂_train(x)] )
    z_y(y) = sigmoid( k_y · [log τ_y − log q̂_train(y)] )
    k_x = κ_x / std(log p̂_train over held-out states),   k_y likewise

- z = 0.5 exactly on the HDR boundary, tends to 1 deep outside it (OOD) and to
  0 deep inside it (ID).
- κ is in units of the spread of held-out log densities, so it does not depend
  on the scale of the densities. At κ = 3, a state one standard deviation of
  log density below the threshold gets z_x ≈ 0.95.
- `kappa: null` gives the paper's hard indicator (the limit κ → ∞).

### The four cells

For an image y and a particle at state x, with hard labels:

| | ID image (z_y = 0) | OOD image (z_y = 1) |
|---|---|---|
| **ID state** (z_x = 0) | ℓθ(y \| x) | ℓ̄(y) |
| **OOD state** (z_x = 1) | (1 − β)/(1 − α) · ℓθ(y \| x̄(x)) | (β / α) · ℓ̄(y) |

How to read each cell:

- **ID state, ID image.** The learned likelihood is trusted unchanged (Assumption 1).
- **ID state, OOD image.** The image can't be read, so every ID-state particle
  gets the same value ℓ̄(y). The image gives no preference among them.
- **OOD state, ID image.** ℓθ was never trained at this state, so it is
  evaluated at the nearest ID state x̄(x) instead (Assumption 3). Then it is
  scaled by (1 − β)/(1 − α), the ratio of "this kind of state produces an ID
  image" probabilities.
- **OOD state, OOD image.** Flat value ℓ̄(y), scaled by β/α. This is how much
  more likely an OOD image is at an OOD state than at an ID state.

Within one image, only **ratios between particles** matter (weights are
normalised). So the practical effect of the rates is:

- On an **OOD image**, every OOD-state particle gets β/α times the weight of
  every ID-state particle.
- On an **ID image**, OOD-state particles are scaled by (1 − β)/(1 − α)
  relative to ℓθ.

### Soft labels: the one-line form (eq. 11)

The code always evaluates the paper's one-line form, which is linear in z_x
and z_y:

    ℓcorr = (1−z_x)(1−z_y) ℓθ(y|x) + (1−z_x) z_y ℓ̄(y)
          + z_x (1−z_y) (1−β)/(1−α) ℓθ(y|x̄(x)) + z_x z_y (β/α) ℓ̄(y)

With hard labels exactly one term is non-zero and this is the table above.
With sigmoid labels every particle is a **blend of the four cells**, weighted
by how far its state and the image lie outside the HDRs. Near the boundary
the correction switches on gradually instead of jumping.

x̄(x) is x itself for states inside the HDR, so the third term only changes
anything for states outside it.

**Exactness property (hard labels only).** If every particle's state and the
image are ID, the output is exactly ℓθ (checked bit-for-bit). So the corrected
filter matches the nominal filter, given the same random numbers, until the
first OOD image or OOD particle. With sigmoid labels this holds only
approximately: z is never exactly 0, and frames near the boundary are partly
corrected (up to a 30% change on in-distribution right-policy frames at κ = 3
in a test fit).

## 4. How it plugs into the filter

[dpf.py](dpf.py), `DifferentiableParticleFilter`:

1. `set_coverage(cov, enabled)` attaches a fitted `CoverageModel`. It is kept
   in a plain list, so it is **not** part of the model's `state_dict` and
   checkpoints are unaffected.
2. `use_correction` (bool) switches the correction on or off at any time.
3. In every filter step, `compute_likelihoods(encoding, particles)` computes
   ℓθ for every particle. If `use_correction` is on **and the model is in eval
   mode**, it then passes the result through `cov.correct(...)`. Training is
   never affected.
4. `likelihood_xtheta(enc, x, theta)` is the single entry point to the learned
   likelihood. It converts θ to (sin θ, cos θ), which is what the network
   expects. The correction calls it to evaluate ℓθ at reference states and at
   x̄(x).

## 5. Fitting, step by step (`CoverageModel.fit_from_split` → `fit`)

**Inputs:** a trained checkpoint and the split manifest it was **trained on**.
The labels describe what *this* model saw during training, so fitting on a
different split is meaningless.

### Step 1: choose and split trajectories

- **Which files:** the split's `train_files` (optionally a random subset of
  `max_files`), shuffled with the seed.
- **The split:** done **by trajectory**, not by frame.
  - `held_out_frac` (default 10%) of trajectories form the **held-out part H**,
    used for the thresholds and α.
  - The rest form the **fit part**, used for the density estimates, ℓ̄ and x̄.
- **Why by trajectory:** consecutive frames of one trajectory are
  near-duplicates, so a frame-level split would leak.

### Step 2: encode every frame

- **How:** `encode_files` loads one `.npz` at a time, runs the model's encoder
  (eval mode, dropout off) on every frame, and keeps:
  - the pose (x, wrapped θ),
  - the 128-dim encoder features,
  - the trajectory index.
- **Memory:** images are never all in RAM, so `max_files: null` (use all
  trajectories) is feasible. The right split gives 720,000 fit + 80,000
  held-out frames.

### Step 3: state density p̂_train (KDE on fit poses)

- **Support:** a random `max_kde` fit poses. They are taken only from
  "support trajectories"; 20% of fit trajectories are reserved for bandwidth
  validation.
- **Kernel:** Gaussian in x (bandwidth h_x) × von Mises in θ (concentration
  1/h_θ²). The von Mises is the circular analogue of a Gaussian, so θ = π and
  θ = −π are the same angle.
- **Bandwidths** (`bandwidth_x`, `bandwidth_theta`), each one of:
  - a number: used as is (metres / radians);
  - `scott`: Scott's rule, 1.06 · std · M^(−1/6). The circular std is used for θ.
  - `cv`: Scott's value times the factor from {0.1, 0.15, 0.25, 0.35, 0.5,
    0.7, 1, 1.4, 2} that maximises the mean log-likelihood of 5,000 frames
    from the validation trajectories.
- **Default is `scott`.** For a deterministic training policy, every trajectory
  traces nearly the same curve, so `cv` always picks the smallest factor and
  makes the ID region a very thin tube.

### Step 4: image density q̂_train (KDE on encoder features)

1. **PCA whitening.** Compute the covariance of the fit encodings and keep the
   top `image_pca_dim` principal components (16 by default, about 99.6% of the
   variance). Components with essentially zero variance (≤ 1e−8 × the largest)
   are always dropped. Each kept component is scaled to unit variance.
2. **KDE.** An isotropic Gaussian KDE in that whitened space, on `max_kde_image`
   support encodings.
3. **Bandwidth** (`bandwidth_image`): a number, `scott` (M^(−1/(d+4)) for
   unit-variance data), or `cv` (same validation procedure as for states).
   The default `cv` picks an interior value.

The whitening Jacobian is a constant. It shifts every log q̂ by the same
amount and doesn't affect the labels.

### Step 5: HDR thresholds on the held-out part (eq. 4)

- **Thresholds:**
  - log τ̂_x = the δ_x-quantile of log p̂_train over held-out states.
  - log τ̂_y = the δ_y-quantile of log q̂_train over held-out images.
- **Labels:** z_x(x) = 1[log p̂(x) < log τ̂_x], and likewise z_y.
- **Consequence:** by construction, about δ_x of held-out training states and
  δ_y of held-out training images are outside the HDR (z > 0.5), even though
  the model was trained on such data.
- **Sigmoid scale:** k_x = κ_x / std(log p̂ over held-out states), and
  likewise k_y. Skipped when κ is null (hard labels).

### Step 6: α̂ on the held-out part

- **Estimate:** α̂ = (number of held-out frames with an ID state and an OOD
  image) / (number of held-out frames with an ID state). With sigmoid labels
  the counts are soft: α̂ = Σ (1 − z_x) z_y / Σ (1 − z_x) over held-out frames.
- **Clipping:** for the division in eq. 10, α is clipped to [1e−4, 1 − 1e−4].
  The unclipped value is stored as `alpha_hat`.

### Step 7: β

β is **not estimated**. The paper treats it as a hyperparameter to sweep. It
is read from config `beta` and can be changed after fitting with
`cov.set_beta(b)` or the scripts' `--beta` / `--betas` options. No refit is
needed.

### Step 8: ID fit states for ℓ̄ and x̄

- **ID fit states:** fit poses inside the HDR (log p̂ ≥ log τ̂_x).
- **ℓ̄(y) reference poses:** a random `num_ref` of them, each weighted by
  1 − z_x(x_n) (all weights 1 with hard labels). At filter time, ℓ̄(y) = the
  weighted mean of ℓθ(y | x_n) over these poses.
- **x̄(x) search bank:** a random `max_nn` of them. x̄(x) is the nearest bank
  pose in standardized coordinates. The distance is
  ((Δx)/std_x)² + (wrap(Δθ)/circstd_θ)², with stds from the fit poses.

### Step 9: label tables (paper Table 1)

`label_table` counts n, n(Z_x=1), n(Z_y=1), n(Z_x=1, Z_y=1) and n(Z_x=0, Z_y=1),
and the empirical α and β, for the fit part and the held-out part. These are
printed and saved inside the model as `label_tables`. With sigmoid labels the
counts are sums of soft labels.

### What is saved (`coverage_<run-id>.pt`)

- **State KDE:** support poses, h_x, h_θ, log τ̂_x, κ_x and the sigmoid scale k_x.
- **Image KDE:** PCA mean, whitening matrix, support features, h_y,
  log τ̂_y, κ_y and k_y, number of PCA dimensions kept.
- **Rates:** α (clipped), α̂, β.
- **ℓ̄ and x̄:** reference poses and their weights, the x̄ search bank, std_x, circstd_θ.
- **Settings and diagnostics:** δ_x, δ_y, and the label tables.

Files saved before the sigmoid was added load as hard-label models.

## 6. At filter time, per step (`CoverageModel.correct`)

For a batch of images (B) and particles (B × N):

1. **State labels** z_x for every particle: evaluate the state KDE at its pose,
   then the sigmoid of the margin to log τ̂_x (or the hard comparison).
2. **Image labels** z_y for every image: whiten its encoding, evaluate the
   image KDE, then the sigmoid (or the hard comparison) against log τ̂_y.
3. **x̄(x)** for particles outside the state HDR whose third term
   z_x (1 − z_y) is non-zero: nearest-neighbour search in the bank, then
   ℓθ(y | x̄(x)). Inside the HDR, ℓθ(y | x̄(x)) = ℓθ(y | x).
4. **ℓ̄(y)** per image, if any image has z_y > 0 (`num_ref` likelihood
   evaluations per image). With sigmoid labels this is every image.
5. **Combine** with eq. 11 (Section 3).

Precomputed `zx` and `xbar` can be passed in when the same poses are reused
for many images. `evaluate_plots.py` does this for its fixed pose grid.

### Ablation switches (paper Sec. 5.2)

These are attributes of a loaded `CoverageModel`. They aren't saved, and they
default to `True`.

| switch | when `False` |
|---|---|
| `use_zx` | every state is treated as ID |
| `use_zy` | every image is treated as ID |
| `use_rates` | (1 − β)/(1 − α) and β/α are replaced by 1 |

## 7. Parameters

### `coverage:` section of `config/config.yaml`

| parameter | default | meaning | effect of increasing it |
|---|---|---|---|
| `enabled` | true | `coverage_fit.py` exits immediately if false | n/a |
| `delta_x` | 0.05 | state HDR level: the share of held-out training states labelled OOD | more states labelled OOD; smaller ID region |
| `delta_y` | 0.05 | image HDR level: the share of held-out training images labelled OOD | more images labelled OOD |
| `beta` | 0.5 | assumed rate of OOD images at OOD states (hyperparameter) | on OOD images, OOD-state particles gain weight (β/α); on ID images, they lose weight ((1 − β)/(1 − α)) |
| `kappa_x` | 3.0 | sigmoid sharpness of z_x, in standard deviations of held-out log p̂ (null = hard labels) | sharper switch at the HDR boundary; fewer states partly corrected |
| `kappa_y` | 3.0 | sigmoid sharpness of z_y, in standard deviations of held-out log q̂ (null = hard labels) | sharper switch for images |
| `held_out_frac` | 0.1 | fraction of training trajectories held out for τ̂_x, τ̂_y, α̂ | better threshold estimates, fewer fit frames |
| `max_files` | null | random subset of training trajectories used (null = all) | more data, longer fit |
| `max_kde` | 4000 | support points of the state KDE | finer density, slower evaluation |
| `max_kde_image` | 4000 | support points of the image KDE | finer density, slower evaluation |
| `image_pca_dim` | 16 | whitened encoder dimensions in the image KDE (null = all non-degenerate) | more detail, but KDEs degrade in high dimension |
| `bandwidth_x` | scott | state kernel width in x (m): number / `scott` / `cv` | wider ID region in x |
| `bandwidth_theta` | scott | state kernel width in θ (rad): number / `scott` / `cv` | wider ID region in θ |
| `bandwidth_image` | cv | image kernel width (whitened units): number / `scott` / `cv` | smoother image density |
| `num_ref` | 512 | ID fit states averaged for ℓ̄(y) | more accurate ℓ̄, more likelihood calls per OOD image |
| `max_nn` | 20000 | ID fit states searched for x̄(x) | more accurate x̄, slower search |

### Fixed in code (`coverage.py`)

| constant | value | meaning |
|---|---|---|
| `BANDWIDTH_FACTORS` | 0.1 … 2.0 | multipliers of the rule-of-thumb bandwidth tried by `cv` |
| `n_val` | 5000 | validation frames used to score each bandwidth |
| `val_traj_frac` | 0.2 | share of fit trajectories reserved for bandwidth validation |
| α clip | [1e−4, 1 − 1e−4] | keeps β/α and (1 − β)/(1 − α) finite |
| PCA cutoff | 1e−8 × largest eigenvalue | drops degenerate encoder directions |

### Other settings that matter

- **`filter.process_noise_*`** in the config. The evaluation scripts build the
  filter from the **config**, not from the checkpoint. Keep these equal to the
  values the model was trained with (currently 0.05).
- **Seed.** `coverage_fit.py --seed` (default 42) fixes the trajectory split,
  the KDE support and the reference poses. The scripts' refit path uses their
  own `--seed` (default 0).

## 8. The scripts, step by step

### `coverage_fit.py`: fit and save a coverage model

```bash
python coverage_fit.py --split splits/split_cartpole_right_decoupled_blur.json --run-id right
```

1. Reads the config, builds the DPF, and loads the checkpoint. The default is
   `<checkpoint_dir>/best_model_<run-id>.pt`; pass `--checkpoint` for another.
2. Runs Steps 1–9 of Section 5 on the split's training trajectories.
3. Prints the bandwidths, thresholds, α̂, β and the label table.
4. Saves to `--output`, defaulting to `coverage_<run-id>.pt` next to the
   checkpoint.

Options:
- `--config`
- `--no-proposer`
- `--device`
- `--seed`

### `evaluate.py`: risk of nominal vs corrected (Problem 1)

```bash
python evaluate.py --split splits/split_cartpole_right_decoupled_blur.json \
    --checkpoint output/checkpoints/best_model_right.pt \
    --coverage   output/checkpoints/coverage_right.pt \
    --ood-split  splits/split_cartpole_left_decoupled_blur.json \
    --betas 0.05 0.2 0.5 0.8 --ablations no_zx no_zy no_rates
```

1. Loads the model and the coverage model. It refits if `--coverage` is
   missing or `--refit-coverage` is given.
2. Builds the evaluation sets:
   - **training distribution:** the split's `test_files` (at most
     `--max-test-files`);
   - **shifted policy** (optional): all files of `--ood-split` and/or matches
     of `--ood-glob` (at most `--max-ood-files`).
3. **Label table** for each set: encodes every frame and reports n, the
   counts, and the empirical α and β. Comparing a set's α and β with α̂ tests
   Assumption 2.
4. **Variants:** the nominal filter, the corrected filter at each `--betas`
   value (default: the fitted β), and each ablation at the fitted β.
5. **Risk.** For each variant and set, filters **whole trajectories from t = 0**
   (trajectories grouped by length, `--batch-size` at a time, `--repeats`
   times with the same seeds for every variant). Reports the risk R of eq. 2:
   - R = mean of dx² + dθ²,
   - its x part (m²),
   - its θ part (rad²),
   - R − R_nominal.

   The estimate is the weighted particle mean, with a circular mean for θ.
6. **The constraint** of Problem 1, R_train(F) ≤ R_train(F_θ) + ε, is the
   `R − R_nominal` column on the training-distribution rows.

Other options:
- `--num-particles` (default: the config's `filter.num_particles`)
- `--no-proposer`
- `--device`
- `--seed`

### `evaluate_plots.py`: figures

```bash
python evaluate_plots.py --split-train splits/split_cartpole_right_decoupled_blur.json \
    --eval-split splits/split_cartpole_left_decoupled_blur.json \
    --checkpoint output/checkpoints/best_model_right.pt \
    --coverage   output/checkpoints/coverage_right.pt \
    --checkpoint-ref output/checkpoints/best_model_left.pt --out-dir output/plots
```

1. Loads the main model and its coverage model (`--beta` overrides β), plus an
   optional reference model trained on the evaluation data (`--checkpoint-ref`).
2. Picks up to `--max-files` evaluation trajectories (`--test-only`: test files
   only).

**Figure 1, `mse_vs_state.png` / `.csv`:**

1. Runs the original, corrected and (optionally) reference filters on each
   trajectory (`--repeats` times).
2. Plots the mean squared pose error, binned three ways:
   - by true cart position x,
   - by true pole angle θ,
   - by the **HDR margin** log p̂(x, θ) − log τ̂_x at the true state. Below 0
     means the true state is OOD.
3. Grey bars show the training-pose density (from up to `--max-train-files`
   training files).

**Figure 2, `likelihood_divergence.png` / `.csv`:**

1. Samples up to `--max-frames` images.
2. For each image, evaluates each model's likelihood on a uniform
   `--grid-x` × `--grid-theta` pose grid and normalises it into a distribution
   over poses.
3. For each pair of models, computes:
   - KL divergence (joint),
   - W1 of the x marginals,
   - circular W1 of the θ marginals.
4. Plots these binned by true x, true θ and HDR margin.

The grid's state labels and x̄ are computed once and reused for every image.

Other options:
- `--bins`
- `--mse-yscale log|linear`
- `--label`, `--ref-label`
- `--num-particles`

### `visualize_corrected.py`: animation

```bash
python visualize_corrected.py --split splits/split_cartpole_right_decoupled_blur.json \
    --eval-split splits/split_cartpole_left_decoupled_blur.json \
    --checkpoint output/checkpoints/best_model_right.pt \
    --coverage   output/checkpoints/coverage_right.pt
```

1. Loads the model and coverage model (`--beta` overrides β).
2. Picks a trajectory from `--eval-split`:
   - `--pick ood` (default): the one with the most frames at OOD states. This
     is a worst case, and the same trajectory on every run.
   - `--pick random`: a random one, different on every run. The script prints
     the seed it used; pass it back with `--pick-seed` to reproduce the run.
   - `--trajectory` gives an explicit file instead.
3. Runs the original and corrected filters step by step, with the same initial
   particles and the same random numbers at every step.
4. Renders 8 panels per frame:

   | panel | contents |
   |---|---|
   | image | the observation, with its ID/OOD labels |
   | x(t), θ(t) | true value and both filters' estimates over time |
   | labels | z_x of the true state, z_y of the image, and the share of the corrected filter's weight on OOD-state particles |
   | particles (×2) | both filters' weighted particles in the (x, θ) plane, over the ID region (green) |
   | ESS | effective sample size over time |
   | error | pose error over time |

5. Saves an MP4 (or a GIF if FFmpeg is missing) to `--output-video`.

Other options:
- `--fps`
- `--num-particles`
- `--live`: also shows the window while rendering.

## 9. Typical workflow

1. Train the model: `train.py --split ... --run-id right`.
2. Fit coverage: `coverage_fit.py --split <same split> --run-id right`.
3. Get numbers: `evaluate.py ... --ood-split <other policy> --betas ... --ablations ...`.
4. Make figures: `evaluate_plots.py ...`.
5. Inspect individual failures: `visualize_corrected.py ...`.

After changing anything in the `coverage:` config section (except `beta`),
refit with step 2. After retraining the model, refit as well: the image labels
depend on the encoder.

## 10. Known behaviour and caveats

- **Soft labels partly correct ID data.** With sigmoid labels, frames near
  the HDR boundary are partly corrected even on training-distribution data.
  Set `kappa_x` / `kappa_y` to null to recover the paper's hard labels and the
  exactness property.
- **Labels by construction.** δ_x and δ_y label that share of *training* data
  OOD, even though the model handles it well. On training-distribution data,
  any frame in a non-ID/ID cell is a frame where the correction replaces a
  good ℓθ. This is the main source of R_train(F) > R_train(F_θ).
- **α may not transfer (Assumption 2).** α̂ is measured on held-out training
  data. On the right model evaluated on left-policy data (2026-11-04 run):
  - α = 0.45 on the left data, against α̂ = 0.031 on held-out training data
    (hard labels);
  - in the ID-state / OOD-image cell (30% of left frames), β/α̂ ≈ 16 moved 97%
    of the weight to OOD-state particles, and the pose MSE rose from about
    0.06 to over 3.
- **Bandwidth `cv` for states** degenerates for a deterministic training
  policy (see Step 3). The choice of state bandwidth directly sets how wide the
  ID region is.
- **The x bound.** `motion_update` clips x to ±2.4 m. When every particle is
  OOD-state with an OOD image, all particles get the same weight, so particles
  drifting outward pile up at the wall.
- **Process noise** in the config must match training (see Section 7).
