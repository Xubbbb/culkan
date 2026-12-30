// Strict isolation: keeps graphics off the TPCs that the quota gives to CUDA.
#pragma once

#include "culkan-admin/gpu.h"
#include "culkan-admin/watch.h"

#include <iosfwd>
#include <optional>
#include <string>

namespace culkan::admin {

// Is it safe to keep graphics off these TPCs at this quota? Returns what is wrong, or nothing.
std::string problem_with(const TpcSet &tpcs, unsigned quota, const Board &board);

// Decides which TPCs graphics has to stay off.
//
// The GPU gives CUDA the same TPCs whenever it has the same quota, but which ones these are depends on the
// board. So this class has to see them first. The GPU also counts the TPCs that graphics has to stay off as
// compute TPCs. That does no harm if the quota goes up, because CUDA then gets some more. If it goes down,
// graphics first has to get all TPCs back.
class Isolation {
public:
    explicit Isolation(const Board &board) : board_(board) {}

    // Returns the TPCs that graphics should stay off from now on.
    TpcSet next(const Sample &now);

    // The context of the program with this quota, as soon as we know it. All others are ignored, until someone finds
    // out that this program has ended, and calls forget().
    std::optional<uint32_t> context() const { return context_; }
    void                    forget();

    // The GPU has only run other contexts for a while, so it is time to look whether the program has ended. As long as
    // this goes on, it is only true once in a while.
    bool is_missing() const;

    // Says what it is doing, for the user.
    std::string state() const;

private:
    void learn(const Sample &now);

    struct Finding {
        unsigned    quota = 0; // or 0 if there is none that has to be isolated
        TpcSet      tpcs;      // that graphics has to stay off
        std::string problem;   // why there are none, if that is the case
    };

    const Board             board_;
    Finding                 current_;
    std::optional<uint32_t> context_;

    TpcSet   split_;             // the last one that had the right number of TPCs
    unsigned split_samples_ = 0; // how often it was the same in a row
    unsigned lower_samples_ = 0; // how often the program had a lower quota in a row
    unsigned other_samples_ = 0; // how often another context was there in a row
};

// Follows the quota until the time is over or the user stops the tool. Prints what it is doing. Returns false if it
// could not clear the register in the end, see below.
bool isolate(const Gpu &gpu, TimeLimit limit, std::ostream &out);

// Lets graphics use all TPCs again, also after a tool that was killed. `context` is the one that keeps graphics off
// some of them, if we know it. Either its kernels have to run, or its program has to have ended. If this does not work
// for some seconds, it returns false, and kStillIsolated says why.
bool clear(const Gpu &gpu, std::optional<uint32_t> context = {});

extern const char *const kStillIsolated;

} // namespace culkan::admin
