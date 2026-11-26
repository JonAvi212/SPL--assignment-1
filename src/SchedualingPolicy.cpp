#include "SchedulingPolicy.h"
#include "Request.h"
#include "GPU.h"
#include "Model.h"
#include <algorithm>
#include <cstddef>

std::vector<int> ArrivalOrderPolicy::choose(const std::vector<const Request*>& eligible,
                                            const std::vector<GPU>& gpus) const {
    (void)gpus;
    std::vector<int> indices(eligible.size());
    for (std::size_t i = 0; i < eligible.size(); ++i) {
        indices[i] = static_cast<int>(i);
    }

    std::sort(indices.begin(), indices.end(),
              [&eligible](int a, int b) {
                  int cycleA = eligible[a]->getAdmissionCycle();
                  int cycleB = eligible[b]->getAdmissionCycle();
                  if (cycleA != cycleB) {
                      return cycleA < cycleB;
                  }
                  return eligible[a]->getId() < eligible[b]->getId();
              });

    return indices;
}

SchedulingPolicy* ArrivalOrderPolicy::clone() const {
    return new ArrivalOrderPolicy(*this);
}

std::vector<int> ShortestJobPolicy::choose(const std::vector<const Request*>& eligible,
                                           const std::vector<GPU>& gpus) const {
    std::vector<int> indices(eligible.size());
    for (std::size_t i = 0; i < eligible.size(); ++i) {
        indices[i] = static_cast<int>(i);
    }

    if (eligible.empty() || gpus.empty()) {
        return indices;
    }

    std::sort(indices.begin(), indices.end(),
              [&eligible, &gpus](int a, int b) {
                  std::size_t blocksA = gpus[0].getBlocksForMemory(eligible[a]->getMaxNeededMemory());
                  std::size_t blocksB = gpus[0].getBlocksForMemory(eligible[b]->getMaxNeededMemory());
                  if (blocksA != blocksB) {
                      return blocksA < blocksB;
                  }
                  return eligible[a]->getId() < eligible[b]->getId();
              });

    return indices;
}

SchedulingPolicy* ShortestJobPolicy::clone() const {
    return new ShortestJobPolicy(*this);
}

std::vector<int> LongestPrefixPolicy::choose(const std::vector<const Request*>& eligible,
                                             const std::vector<GPU>& gpus) const {
    std::vector<int> indices(eligible.size());
    std::vector<std::size_t> bestMatch(eligible.size(), 0);

    for (std::size_t i = 0; i < eligible.size(); ++i) {
        indices[i] = static_cast<int>(i);
        std::vector<std::string> cacheable = eligible[i]->getCacheableTokens();
        if (!cacheable.empty()) {
            const Model& model = eligible[i]->getModel();
            for (std::size_t g = 0; g < gpus.size(); ++g) {
                PrefixMatch match = gpus[g].findLongestCachedPrefix(
                    model.getId(), model.getEmbeddingSize(), cacheable);
                if (match.matchedTokens > bestMatch[i]) {
                    bestMatch[i] = match.matchedTokens;
                }
            }
        }
    }

    std::sort(indices.begin(), indices.end(),
              [&eligible, &bestMatch](int a, int b) {
                  if (bestMatch[a] != bestMatch[b]) {
                      return bestMatch[a] > bestMatch[b];
                  }
                  return eligible[a]->getId() < eligible[b]->getId();
              });

    return indices;
}

SchedulingPolicy* LongestPrefixPolicy::clone() const {
    return new LongestPrefixPolicy(*this);
}
