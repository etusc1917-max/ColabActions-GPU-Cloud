
# ColabActions GPU Cloud v0.3

GitHub Actions + Google Colab GPU integration.

## Architecture

- GitHub Actions: workflow orchestration.
- Google Colab: remote Python execution.
- GPU: CUDA acceleration when available.
- GitHub Issues: task queue and result reporting.
- Python: GPU diagnostics.

## Installation

1. Create the GitHub repository.
2. Add the workflow.
3. Add scripts/gpu_test.py.
4. Create the Colab worker notebook.
5. Configure GH_TOKEN and GH_REPO in Colab Secrets.
6. Start the Colab worker.
7. Execute the GitHub Actions workflow.

## Execution

GitHub Actions creates a job.
Colab receives the job.
Colab executes the GPU test.
Colab reports the result to GitHub.

## Limitations

The Colab runtime must remain connected.
GPU allocation depends on account eligibility
and available resources.
GitHub Actions cannot guarantee GPU access.
