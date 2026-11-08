# Wulver Exploration Report (Milestone 2)

## 1. Access
- **Date:** Sunday, Nov 8, 2026
- **How I connected:** I connected the NJIT VPN (Cisco Secure Client, `vpn.njit.edu`, Duo), then logged in to Open OnDemand (`ondemand.njit.edu`) and used **Clusters -> Wulver Shell Access** (login node `login01`).
- **Account (from the OnDemand dashboard):** `2026-fall-ds-677-ikoutis-kp2233`. This is a different identifier from my UCID `kp2233`.
- **Allocation:** 5K SUs.
- **Storage:** home 50 GB; course directory `/course/2026/fall/ds/677/ikoutis/kp2233` 100 GB.

## 2. What I looked at
| Command | What it showed |
|---|---|
| `sinfo -p course,course_gpu -s` | `course`: 62 CPU nodes; `course_gpu`: 3 nodes (n0802, n0807-n0808) with A100 MIG slices |
| `module -t avail Miniforge3 CUDA` | `Miniforge3/24.11.3-0`, `CUDA/12.6.0`, `CUDA/12.8.0`, cuDNN 9.x |
| OnDemand system status | `course_gpu`: 24 MIG slices (10 GB A100), all free when I checked |
| `squeue -u $USER`, `sacct` | how to check whether my jobs are pending, running or finished |

**Course job settings:** `--partition=course` (CPU) or `course_gpu` + `--gres=gpu:a100_10g:1` (GPU), `--qos=course`, `--account=2026-fall-ds-677-ikoutis-kp2233`, and the first line `#!/bin/bash -l`. Each GPU job gets one 10 GB A100 MIG slice. That's enough for SD-Turbo / SDXL-Turbo in fp16 at 512x512.

## 3. Environment build (batch mode)
I built the environment with `-p` (by path) in the course directory, not with `-n`, because the home quota is small:
`/course/2026/fall/ds/677/ikoutis/kp2233/envs/ds677`

- **Package list:** `ds677.yml` from the course guide, plus `diffusers` for my project.
- **Build job:** `sbatch install_ds677.sh` -> **job 1544240** on the `course` partition (node n0803), about 8 minutes.
- **Hook:** I installed the libstdc++ activation hook (`$CONDA_PREFIX/etc/conda/activate.d/libstdcxx.sh`).
- **Verify job:** `sbatch verify_ds677.sh` -> **job 1544271** on `course_gpu` (node n0802).
  - Result: **`=== All checks passed ===`**. All 21 packages imported. Key versions: torch 2.15.0+cu132, transformers 5.22.2, diffusers 0.42.1, datasets 1.1.1, numpy 1.26.4.
    ```
    torch.version.cuda  : 13.2
    cuda.is_available() : True
    device 0 name       : NVIDIA A100-PCIE-40GB MIG 2g.10gb
    4096x4096 matmul: 1.066 s, shape (4096, 4096)
    autograd OK, grad norm: 2046.827
    ```

## 4. What I learned / issues
- My first build attempt ran from my home directory instead of the course directory, so it couldn't find `ds677.yml` (job 1544238 ended without building anything). Running `sbatch` from the course directory fixed it, because `%x.%j.out` logs and relative paths are relative to where you submit from.
- I accidentally submitted the verify job twice and cancelled the duplicate with `scancel <jobid>`.
- The course GPU nodes were powered down when idle, so the first GPU job sat in state `CF` (configuring) for about 6 minutes while the node booted. The test itself then took about 2 minutes, mostly for the first imports.

## 5. Plan for Milestone 3
Image generation (`experiments/wulver/generate.slurm`: a 6-task array, one per model x prompt-wording) and object counting (`experiments/wulver/count.slurm`) will run on `course_gpu` in batch mode. This is the perturbation study (component D).
