import math
import time
import os
from datetime import datetime
from numba import njit
from multiprocessing import get_context

# ============================================================
# SETTINGS
# ============================================================
CORES = os.cpu_count()  # automatically use all available CPU cores
TARGET = 1_000_000_000_000
BATCH_SIZE = 10_000_000      # reduce while testing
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
# NUMBA CORE
# ============================================================
@njit
def process_batch(start, end, IS_SQUARE, IS_PRIME):
    maxT = maxF = maxPF = maxSum = 0
    maxT_n = maxF_n = maxPF_n = maxSum_n = 0

    currT = currF = currPF = 0
    currT_s = currF_s = currPF_s = 0

    leadingT = leadingF = leadingPF = 0
    trailingT = trailingF = trailingPF = 0
    trailingT_s = trailingF_s = trailingPF_s = 0

    first = True

    for i in range(start, end + 1):
        x = i * i
        s = 0
        while x:
            s += x % 10
            x //= 10

        if s > maxSum:
            maxSum = s
            maxSum_n = i

        if IS_SQUARE[s]:
            if currT == 0:
                currT_s = i
            currT += 1
            currF = 0
            currPF = 0
        else:
            if currF == 0:
                currF_s = i
            currF += 1
            currT = 0

            if IS_PRIME[s]:
                if currPF == 0:
                    currPF_s = i
                currPF += 1
            else:
                currPF = 0

        if currT > maxT:
            maxT = currT
            maxT_n = currT_s
        if currF > maxF:
            maxF = currF
            maxF_n = currF_s
        if currPF > maxPF:
            maxPF = currPF
            maxPF_n = currPF_s

        if first:
            leadingT = currT
            leadingF = currF
            leadingPF = currPF
            first = False

        trailingT = currT
        trailingF = currF
        trailingPF = currPF
        trailingT_s = currT_s
        trailingF_s = currF_s
        trailingPF_s = currPF_s

    return (
        maxT, maxT_n,
        maxF, maxF_n,
        maxPF, maxPF_n,
        maxSum, maxSum_n,
        leadingT, leadingF, leadingPF,
        trailingT, trailingT_s,
        trailingF, trailingF_s,
        trailingPF, trailingPF_s
    )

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

    (
        maxT, maxT_n,
        maxF, maxF_n,
        maxPF, maxPF_n,
        maxSum, maxSum_n,
        leadingT, leadingF, leadingPF,
        trailingT, trailingT_s,
        trailingF, trailingF_s,
        trailingPF, trailingPF_s
    ) = res

    if tailT > 0 and leadingT > 0:
        c = tailT + leadingT
        if c > gMaxT:
            gMaxT = c
            gMaxT_n = tailT_start

    if tailF > 0 and leadingF > 0:
        c = tailF + leadingF
        if c > gMaxF:
            gMaxF = c
            gMaxF_n = tailF_start

    if tailPF > 0 and leadingPF > 0:
        pc = tailPF + leadingPF
        if pc > gMaxPF:
            gMaxPF = pc
            gMaxPF_n = tailPF_start

    if maxT > gMaxT:
        gMaxT, gMaxT_n = maxT, maxT_n
    if maxF > gMaxF:
        gMaxF, gMaxF_n = maxF, maxF_n
    if maxPF > gMaxPF:
        gMaxPF, gMaxPF_n = maxPF, maxPF_n
    if maxSum > gLargeSum:
        gLargeSum, gLargeSum_n = maxSum, maxSum_n

    tailT, tailT_start = trailingT, trailingT_s
    tailF, tailF_start = trailingF, trailingF_s
    tailPF, tailPF_start = trailingPF, trailingPF_s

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
    return process_batch(start, end, IS_SQUARE, IS_PRIME)

# ============================================================
# MAIN
# ============================================================
def main():
    global currentN

    load_progress()

    print("=== THE GRAND EXPEDITION: 1 TRILLION ===")
    print(f"Resuming at n = {currentN + 1:,}")

    # warm up JIT
    process_batch(1, 10, IS_SQUARE, IS_PRIME)

    # use spawn context to avoid OpenMP fork crash
    ctx = get_context("spawn")
    pool = ctx.Pool(CORES)

    while currentN < TARGET:
        start = currentN + 1
        end = min(currentN + BATCH_SIZE, TARGET)

        # split batch across cores
        chunk_size = (end - start + 1) // CORES
        sub_batches = [
            (start + i*chunk_size, start + (i+1)*chunk_size - 1 if i < CORES-1 else end)
            for i in range(CORES)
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
