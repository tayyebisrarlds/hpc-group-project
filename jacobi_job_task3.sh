#!/bin/bash
#SBATCH --job-name=jacobi_mpi_benchmark
#SBATCH --output=output_%j.out
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=32
#SBATCH --time=00:30:00
#SBATCH --mem=150G
#SBATCH --partition=teachingnodes
#SBATCH --account=2026COMP3270

# Task 3: n = 100000 with distributed generation (job script from the lab manual, straight quotes in awk).
# A is 1e10 doubles = 80 GB; with 32 tasks per node every p <= 32 keeps all of it on node 1.
# 150G per node is allowed: the 2026comp3270_qos limit is mem=300G per user (checked 30 Nov 2026).
# --time is 30 min (the QOS MaxWall) instead of the manual's 20, because the full sweep was estimated at 16-20 min.
# --display map prints which node each rank ran on (evidence for the p > 32 = two nodes explanation).
module load openmpi

N=100000
MARGIN=1.0
RESULTS=jacobi_mpi_benchmark_results0.txt
echo "procs runtime" > $RESULTS

for p in 1 2 4 8 16 24 32 48 64
do
    echo "Running jacobi_mpi with $p processes"
    OUT=$(mpirun --display map -n $p ./jacobi_mpi $N $MARGIN)
    echo "$OUT"
    RUNTIME=$(echo "$OUT" | grep "Total run time" | awk '{print $4}')
    echo "$p $RUNTIME" >> $RESULTS
done
