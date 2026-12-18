import subprocess
import os

commands = [



[
        "python", "my_code/atac.py",
        "--batch_size", "8",
        "--max_batches", "1",        # Change this to a big value for full evaluation!
        "--test_set",   'cifar10',
        "--test_attack_type", "pgd",
        "--test_eps", "4",
        "--test_numsteps", "10",
        "--test_stepsize", "1",
        "--outdir", "demo",
        "--seed", "541",
        "--tau", "0.85",
        "--alpha", "7",
    ],

    [
        "python", "my_code/atac.py",
        "--batch_size", "8",
        "--max_batches", "1",
        "--test_set",   'cifar10',
        "--test_attack_type", "CW",
        "--test_eps", "4",
        "--test_numsteps", "10",
        "--test_stepsize", "1",
        "--outdir", "demo",
        "--seed", "21",
        "--tau", "0.85",
        "--alpha", "7",
    ],

    [
        "python", "my_code/atac.py",
        "--batch_size", "8",
        "--max_batches", "1",
        "--test_set",   'cifar10',
        "--test_attack_type", "unsup",
        "--test_eps", "4",
        "--test_numsteps", "10",
        "--test_stepsize", "1",
        "--outdir", "demo",
        "--seed", "1",
        "--tau", "0.85",
        "--alpha", "7",
    ],
]


# Change this if you're running on a server with multiple GPUs!
cuda_devices = "7"

for i, cmd in enumerate(commands, start=1):
    print(f"\n===== Running command {i}/{len(commands)} =====")
    print(" ".join(cmd))
    
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = cuda_devices
    
    subprocess.run(cmd, check=True, env=env)