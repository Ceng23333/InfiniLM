#pragma once
// rank_sync.hpp -- rendezvous in front of every per-rank Python (GIL) section executed by a TP rank thread.
//
// WHY (pod tj-219, 2026-12-04; InfiniLM x DeepSeek-V4-Flash W8A8, TP8, "first request freezes the server")
// InfiniLM runs all TP ranks as threads of ONE process. Two per-layer ops enter Python per rank (the FlashMLA
// bridge and the vLLM-Mars fused-experts op), so 8 rank threads take turns on the interpreter lock while TP
// collectives sit between those points. The GIL is not fair: a rank can run several Python sections ahead of
// another rank that is still waiting for the GIL. If the leading rank then waits on GPU progress while holding
// the GIL (a stream sync, a device allocation, a full launch queue), it waits for a collective that the starved
// rank has not enqueued yet -- and that rank needs the GIL to get there. Closed cycle, permanent deadlock.
//
// RULE enforced here: no rank thread ENTERS a Python section until every rank thread has ARRIVED at it. At that
// point each rank has enqueued every collective that precedes the section, so anything the section waits for is
// bounded by GPU time and never depends on a rank that is waiting for the GIL.
//
// Enabled only when INFINILM_RANK_BARRIER=<number of rank threads> is set (= tensor-parallel size); otherwise a no-op.
// All rank threads must pass the guarded call sites in the same order (true for TP: every rank runs the same
// layers on its shard). Diagnostics: INFINILM_BRIDGE_TRACE=1 adds bridge markers.
// Fail-safe: if peers never arrive (a rank worker died, e.g. after a GPU fault) the rendezvous would wait forever and
// leave a zombie server that still answers /health. After INFINILM_RANK_BARRIER_ABORT_S seconds (default 120; 0 = off)
// the process aborts instead, with a message naming the cause.
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace infinicore {
namespace rank_sync {

inline int participants() {
    static const int n = [] {
        const char *e = std::getenv("INFINILM_RANK_BARRIER");
        return (e != nullptr && *e != '\0') ? std::atoi(e) : 1;
    }();
    return n > 0 ? n : 1;
}

inline int abort_after_seconds() {
    static const int s = [] {
        const char *e = std::getenv("INFINILM_RANK_BARRIER_ABORT_S");
        return (e != nullptr && *e != '\0') ? std::atoi(e) : 120;
    }();
    return s;
}

class Barrier {
public:
    explicit Barrier(int count) : count_(count) {}

    void arrive_and_wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        const unsigned int generation = generation_;
        if (++arrived_ >= count_) {
            arrived_ = 0;
            ++generation_;
            lock.unlock();
            cv_.notify_all();
            return;
        }
        const auto start = std::chrono::steady_clock::now();
        bool reported = false;
        while (generation_ == generation) {
            if (cv_.wait_for(lock, std::chrono::seconds(60)) == std::cv_status::timeout) {
                const long long waited =
                    std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - start).count();
                const long long limit = abort_after_seconds();
                std::fprintf(stderr,
                             "[RANK_SYNC] waiting %llds+ at a python-section barrier (arrived %d of %d)%s\n",
                             waited, arrived_, count_, (limit > 0 && waited >= limit) ? " -- peers are gone, aborting" : "");
                std::fflush(stderr);
                if (limit > 0 && waited >= limit && !reported) {
                    reported = true;
                    std::abort(); // a rank worker is gone: fail loudly instead of serving a zombie
                }
                reported = true;
            }
        }
    }

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    const int count_;
    int arrived_ = 0;
    unsigned int generation_ = 0;
};

// One process-wide barrier: the guarded sites are visited in the same order by every rank thread.
inline void before_python_section() {
    static const int n = participants();
    if (n <= 1) {
        return;
    }
    static Barrier barrier(n);
    barrier.arrive_and_wait();
}

// FIFO turn lock. With the rendezvous alone all rank threads reach the GIL at the same instant and fight for it while
// one of them is inside its Python section: CPython's eval breaker then hands the GIL between ranks mid-section and a
// dispossessed rank waits a whole switch interval (5 ms) to resume (measured on the 4-layer mini: +25 % latency).
// The ticket is taken BEFORE the GIL and released after it, so exactly one rank thread ever competes for the GIL.
class FifoTicketLock {
public:
    void lock() {
        std::unique_lock<std::mutex> lock(mutex_);
        const unsigned long long ticket = next_++;
        cv_.wait(lock, [&] { return ticket == serving_; });
    }
    void unlock() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ++serving_;
        }
        cv_.notify_all();
    }

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    unsigned long long next_ = 0;
    unsigned long long serving_ = 0;
};

inline FifoTicketLock &python_turn() {
    static FifoTicketLock turn;
    return turn;
}

// Scope guard: take the python turn (no-op with a single rank). Declare BEFORE the GIL guard so that the GIL is
// released first and the turn second:
//     before_python_section();
//     { TurnGuard turn(python_turn()); py::gil_scoped_acquire gil; ...python... }
class TurnGuard {
public:
    explicit TurnGuard(FifoTicketLock &lock) : lock_(&lock), active_(participants() > 1) {
        if (active_) {
            lock_->lock();
        }
    }
    ~TurnGuard() {
        if (active_) {
            lock_->unlock();
        }
    }
    TurnGuard(const TurnGuard &) = delete;
    TurnGuard &operator=(const TurnGuard &) = delete;

private:
    FifoTicketLock *lock_;
    bool active_;
};

} // namespace rank_sync
} // namespace infinicore
