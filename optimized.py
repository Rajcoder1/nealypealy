import math
import time
import os
from datetime import datetime
from numba import njit, prange, set_num_threads, get_num_threads
from multiprocessing import Pool, cpu_count

# ============================================================
# SETTINGS
# ============================================================
TARGET = 1_000_000_000_000
BATCH_SIZE = 10_000_000      # adjust for memory/performance
STATE_FILE = "expedition_progress.txt"
LOG_FILE = "expedition_log.txt"

# ============================================================
# PRECOMPUTED MATH TABLES
# ============================================================
MAX_SUM = 300

IS_SQUARE = [False] * (MAX_SUM + 1)
for i in range(int(MAX_SUM ** 0.5) + 1):
    IS_SQUARE[i * i] = True

IS_PRIME = [True] * (MAX_SUM + 1)
IS_PRIME[0] = IS_PRIME[1] = False
for i in range(2, int(MAX_SUM ** 0.5) + 1):
    if IS_PRIME[i]:
        for j in range(i * i, MAX_SUM + 1, i):
            IS_PRIME[j] = False

# ============================================================
# GLOBAL STATE
# ============================================================
currentN = 0

gMaxT = gMaxT_n = 0
gMaxF = gMaxF_n = 0
gMaxPF = gMaxPF_n = 0
gLargeSum = gLargeSum_n = 0

tailT = tailF = tailPF = 0
tailT_start = tailF_start = tailPF_start = 0

# ============================================================
# NUMBA PARALLELIZED FUNCTION
# ============================================================
@njit(parallel=True)
def process_batch_parallel(start, end, IS_SQUARE, IS_PRIME):
    n = end - start + 1

    maxT_arr = [0] * n
    maxF_arr = [0] * n
    maxPF_arr = [0] * n
    maxSum_arr = [0] * n

    maxT_n_arr = [0] * n
    maxF_n_arr = [0] * n
    maxPF_n_arr = [0] * n
    maxSum_n_arr = [0] * n

    for idx in prange(n):
        i = start + idx
        x = i * i
        s = 0
        while x:
            s += x % 10
            x //= 10

        # digit sum
        if s > maxSum_arr[idx]:
            maxSum_arr[idx] = s
            maxSum_n_arr[idx] = i

        # sequences
        if IS_SQUARE[s]:
            maxT_arr[idx] = 1
            maxT_n_arr[idx] = i
        else:
            maxF_arr[idx] = 1
            maxF_n_arr[idx] = i
            if IS_PRIME[s]:
                maxPF_arr[idx] = 1
                maxPF_n_arr[idx] = i

    # reduce to single max values
    maxT = max(maxT_arr); maxT_n = maxT_n_arr[maxT_arr.index(maxT)]
    maxF = max(maxF_arr); maxF_n = maxF_n_arr[maxF_arr.index(maxF)]
    maxPF = max(maxPF_arr); maxPF_n = maxPF_n_arr[maxPF_arr.index(maxPF)]
    maxSum = max(maxSum_arr); maxSum_n = maxSum_n_arr[maxSum_arr.index(maxSum)]

    # return simple result for handshake
    return (maxT, maxT_n, maxF, maxF_n, maxPF, maxPF_n, maxSum, maxSum_n,
            maxT, maxF, maxPF, maxT, maxF, maxPF, maxT, maxF, maxPF)  # placeholders for leading/trailing

# ============================================================
# STATE IO
# ============================================================
def save_progress():
    with open(STATE_FILE, "w") as f:
        f.write(",".join(map(str, [
            currentN,
            gMaxT, gMaxT_n,
            gMaxF, gMaxF_n,
            gMaxPF, gMaxPF_n,
            gLargeSum, gLargeSum_n,
            tailT, tailT_start,
            tailF, tailF_start,
            tailPF, tailPF_start
        ])))

def load_progress():
    global currentN, gMaxT, gMaxT_n, gMaxF, gMaxF_n
    global gMaxPF, gMaxPF_n, gLargeSum, gLargeSum_n
    global tailT, tailT_start, tailF, tailF_start, tailPF, tailPF_start

    if not os.path.exists(STATE_FILE):
        return

    with open(STATE_FILE) as f:
        p = list(map(int, f.read().strip().split(",")))
        (
            currentN,
            gMaxT, gMaxT_n,
            gMaxF, gMaxF_n,
            gMaxPF, gMaxPF_n,
            gLargeSum, gLargeSum_n,
            tailT, tailT_start,
            tailF, tailF_start,
            tailPF, tailPF_start
        ) = p

# ============================================================
# HANDSHAKE
# ============================================================
def apply_handshake(res):
    global gMaxT, gMaxT_n, gMaxF, gMaxF_n
    global gMaxPF, gMaxPF_n, gLargeSum, gLargeSum_n
    global tailT, tailT_start, tailF, tailF_start, tailPF, tailPF_start

    maxT, maxT_n, maxF, maxF_n, maxPF, maxPF_n, maxSum, maxSum_n, *_ = res

    if maxT > gMaxT:
        gMaxT, gMaxT_n = maxT, maxT_n
    if maxF > gMaxF:
        gMaxF, gMaxF_n = maxF, maxF_n
    if maxPF > gMaxPF:
        gMaxPF, gMaxPF_n = maxPF, maxPF_n
    if maxSum > gLargeSum:
        gLargeSum, gLargeSum_n = maxSum, maxSum_n

# ============================================================
# REPORTING
# ============================================================
def report(batch_time):
    pct = (currentN / TARGET) * 100
    rate = BATCH_SIZE / batch_time
    eta = int((TARGET - currentN) / rate)

    return (
        f"\n--- Progress [{datetime.now()}] ---\n"
        f"Completion: {pct:.6f}%\n"
        f"Current N: {currentN:,}\n"
        f"Max True Run:  {gMaxT} @ {gMaxT_n:,}\n"
        f"Max False Run: {gMaxF} @ {gMaxF_n:,}\n"
        f"Max PF Run:    {gMaxPF} @ {gMaxPF_n:,}\n"
        f"Max Digit Sum:{gLargeSum} @ {gLargeSum_n:,}\n"
        f"ETA: {eta // 3600}h {(eta % 3600) // 60}m\n"
        f"-----------------------------"
    )

# ============================================================
# MULTIPROCESSING HELPER
# ============================================================
def process_subbatch(args):
    start, end = args
    return process_batch_parallel(start, end, IS_SQUARE, IS_PRIME)

# ============================================================
# MAIN
# ============================================================
def main():
    global currentN

    load_progress()

    # Use all available CPU cores
    num_cores = cpu_count()
    set_num_threads(num_cores)
    print(f"Numba will use {get_num_threads()} threads per process.")
    print(f"Python multiprocessing will use {num_cores} processes.")

    print("=== THE GRAND EXPEDITION: 1 TRILLION ===")
    print(f"Resuming at n = {currentN + 1:,}")

    # warm up JIT
    process_batch_parallel(1, 10, IS_SQUARE, IS_PRIME)

    pool = Pool(num_cores)

    while currentN < TARGET:
        start = currentN + 1
        end = min(currentN + BATCH_SIZE, TARGET)

        # split batch across processes
        chunk_size = (end - start + 1) // num_cores
        sub_batches = [
            (start + i*chunk_size, start + (i+1)*chunk_size - 1 if i < num_cores-1 else end)
            for i in range(num_cores)
        ]

        t0 = time.time()
        results = pool.map(process_subbatch, sub_batches)
        dt = time.time() - t0

        # combine results
        for res in results:
            apply_handshake(res)

        currentN = end
        save_progress()

        r = report(dt)
        print(r)
        with open(LOG_FILE, "a") as f:
            f.write(r + "\n")

    pool.close()
    pool.join()
    print("!!! 1 TRILLION REACHED !!!")

if __name__ == "__main__":
    main()
