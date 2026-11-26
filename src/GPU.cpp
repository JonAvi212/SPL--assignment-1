#include "GPU.h"
#include "MemoryBlock.h"
#include "Request.h"
#include <algorithm>
#include <stdexcept>

GPU::GPU(std::size_t blocksNum, std::size_t blockSize)
    : blocksNum(blocksNum),
      blockSize(blockSize),
      memory(blocksNum, nullptr),
      reservedSlots(0),
      requestReservations(),
      blockMeta(blocksNum),
      cacheHits(0),
      evictions(0) {}

GPU::~GPU() {
    for (std::size_t i = 0; i < memory.size(); ++i) {
        delete memory[i];
        memory[i] = nullptr;
    }
}

GPU::GPU(const GPU& other)
    : blocksNum(other.blocksNum),
      blockSize(other.blockSize),
      memory(other.blocksNum, nullptr),
      reservedSlots(other.reservedSlots),
      requestReservations(other.requestReservations),
      blockMeta(other.blockMeta),
      cacheHits(other.cacheHits),
      evictions(other.evictions) {
    for (std::size_t i = 0; i < other.memory.size(); ++i) {
        if (other.memory[i] != nullptr) {
            memory[i] = other.memory[i]->clone();
            int refs = other.memory[i]->getRefCount();
            for (int r = 0; r < refs; ++r) {
                memory[i]->acquire();
            }
        }
    }
}

GPU& GPU::operator=(const GPU& other) {
    if (this == &other) {
        return *this;
    }
    for (std::size_t i = 0; i < memory.size(); ++i) {
        delete memory[i];
        memory[i] = nullptr;
    }
    blocksNum = other.blocksNum;
    blockSize = other.blockSize;
    reservedSlots = other.reservedSlots;
    requestReservations = other.requestReservations;
    blockMeta = other.blockMeta;
    cacheHits = other.cacheHits;
    evictions = other.evictions;
    memory.assign(blocksNum, nullptr);
    for (std::size_t i = 0; i < other.memory.size(); ++i) {
        if (other.memory[i] != nullptr) {
            memory[i] = other.memory[i]->clone();
            int refs = other.memory[i]->getRefCount();
            for (int r = 0; r < refs; ++r) {
                memory[i]->acquire();
            }
        }
    }
    return *this;
}

GPU::GPU(GPU&& other)
    : blocksNum(other.blocksNum),
      blockSize(other.blockSize),
      memory(std::move(other.memory)),
      reservedSlots(other.reservedSlots),
      requestReservations(std::move(other.requestReservations)),
      blockMeta(std::move(other.blockMeta)),
      cacheHits(other.cacheHits),
      evictions(other.evictions) {
    other.blocksNum = 0;
    other.blockSize = 0;
    other.reservedSlots = 0;
    other.cacheHits = 0;
    other.evictions = 0;
}

GPU& GPU::operator=(GPU&& other) {
    if (this == &other) {
        return *this;
    }
    for (std::size_t i = 0; i < memory.size(); ++i) {
        delete memory[i];
        memory[i] = nullptr;
    }
    blocksNum = other.blocksNum;
    blockSize = other.blockSize;
    memory = std::move(other.memory);
    reservedSlots = other.reservedSlots;
    requestReservations = std::move(other.requestReservations);
    blockMeta = std::move(other.blockMeta);
    cacheHits = other.cacheHits;
    evictions = other.evictions;
    other.blocksNum = 0;
    other.blockSize = 0;
    other.reservedSlots = 0;
    other.cacheHits = 0;
    other.evictions = 0;
    return *this;
}

bool GPU::isSlotIdle(std::size_t slot) const {
    return slot < memory.size() && memory[slot] != nullptr && memory[slot]->getRefCount() == 0;
}

bool GPU::hasPrefixKey(const std::string& modelId, const std::vector<std::string>& prefixTokens, std::size_t excludeSlot) const {
    for (std::size_t s = 0; s < memory.size(); ++s) {
        if (s != excludeSlot && memory[s] != nullptr && blockMeta[s].hasPrefix &&
            blockMeta[s].modelId == modelId && blockMeta[s].prefixTokens == prefixTokens) {
            return true;
        }
    }
    return false;
}

std::size_t GPU::availableSlots() const {
    std::size_t activeBlocks = 0;
    for (std::size_t i = 0; i < memory.size(); ++i) {
        if (memory[i] != nullptr && memory[i]->getRefCount() > 0) {
            activeBlocks++;
        }
    }
    if (activeBlocks + reservedSlots >= blocksNum) {
        return 0;
    }
    return blocksNum - activeBlocks - reservedSlots;
}

std::size_t GPU::getBlocksForMemory(std::size_t mem) const {
    if (mem == 0 || blockSize == 0) {
        return 0;
    }
    return (mem + blockSize - 1) / blockSize;
}

void GPU::reserve(std::size_t n, const Request& request) {
    requestReservations[request.getId()] += n;
    reservedSlots += n;
}

void GPU::unreserve(std::size_t n, const Request& request) {
    int reqId = request.getId();
    std::map<int, std::size_t>::iterator it = requestReservations.find(reqId);
    std::size_t actual = n;
    if (it != requestReservations.end()) {
        if (actual > it->second) {
            actual = it->second;
        }
        it->second -= actual;
        if (it->second == 0) {
            requestReservations.erase(it);
        }
    }
    if (actual >= reservedSlots) {
        reservedSlots = 0;
    } else {
        reservedSlots -= actual;
    }
}

std::size_t GPU::allocateBlock(const Request& request) {
    int reqId = request.getId();
    std::map<int, std::size_t>::iterator it = requestReservations.find(reqId);
    if (it == requestReservations.end() || it->second == 0) {
        throw std::runtime_error("Request has no reserved blocks on GPU");
    }
    it->second--;
    if (it->second == 0) {
        requestReservations.erase(it);
    }
    if (reservedSlots > 0) {
        reservedSlots--;
    }

    for (std::size_t i = 0; i < memory.size(); ++i) {
        if (memory[i] == nullptr) {
            request.allocateOneBlock(*this, i);
            blockMeta[i] = BlockMeta();
            return i;
        }
    }

    for (std::size_t i = 0; i < memory.size(); ++i) {
        if (memory[i] != nullptr && memory[i]->getRefCount() == 0) {
            delete memory[i];
            memory[i] = nullptr;
            evictions++;
            request.allocateOneBlock(*this, i);
            blockMeta[i] = BlockMeta();
            return i;
        }
    }

    throw std::runtime_error("No available memory slot on GPU");
}

void GPU::addMemoryBlock(const GenerativeRequest& request, std::size_t slot) {
    (void)request;
    memory[slot] = new KVBlock(blockSize);
    memory[slot]->acquire();
}

void GPU::addMemoryBlock(const EmbeddingRequest& request, std::size_t slot) {
    (void)request;
    memory[slot] = new EmbeddingWorkspace(blockSize);
    memory[slot]->acquire();
}

void GPU::acquire(std::size_t slot) {
    if (slot < memory.size() && memory[slot] != nullptr) {
        if (blockMeta[slot].hasPrefix) {
            cacheHits++;
        }
        memory[slot]->acquire();
    }
}

void GPU::release(std::size_t slot) {
    if (slot < memory.size() && memory[slot] != nullptr) {
        IdleAction action = memory[slot]->release();
        if (action == IdleAction::Destroy || !blockMeta[slot].hasPrefix) {
            delete memory[slot];
            memory[slot] = nullptr;
            blockMeta[slot] = BlockMeta();
        }
    }
}

void GPU::copyMemoryFromOtherGPU(const GPU& other, const std::vector<std::size_t>& blocks) {
    std::vector<bool> protectedSlots(blocksNum, false);
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        std::size_t srcSlot = blocks[i];
        if (srcSlot < other.memory.size() && other.memory[srcSlot] != nullptr && other.blockMeta[srcSlot].hasPrefix) {
            for (std::size_t s = 0; s < memory.size(); ++s) {
                if (memory[s] != nullptr && blockMeta[s].hasPrefix &&
                    blockMeta[s].modelId == other.blockMeta[srcSlot].modelId &&
                    blockMeta[s].prefixTokens == other.blockMeta[srcSlot].prefixTokens) {
                    protectedSlots[s] = true;
                }
            }
        }
    }

    for (std::size_t i = 0; i < blocks.size(); ++i) {
        std::size_t srcSlot = blocks[i];
        if (srcSlot >= other.memory.size() || other.memory[srcSlot] == nullptr) {
            continue;
        }
        const BlockMeta& srcMeta = other.blockMeta[srcSlot];
        if (!srcMeta.hasPrefix) {
            continue;
        }
        if (hasPrefixKey(srcMeta.modelId, srcMeta.prefixTokens, blocksNum)) {
            continue;
        }

        std::size_t dstSlot = blocksNum;
        for (std::size_t s = 0; s < memory.size(); ++s) {
            if (memory[s] == nullptr) {
                dstSlot = s;
                break;
            }
        }
        if (dstSlot == blocksNum) {
            for (std::size_t s = 0; s < memory.size(); ++s) {
                if (memory[s] != nullptr && memory[s]->getRefCount() == 0 && !protectedSlots[s]) {
                    delete memory[s];
                    memory[s] = nullptr;
                    evictions++;
                    dstSlot = s;
                    break;
                }
            }
        }
        if (dstSlot < blocksNum) {
            memory[dstSlot] = other.memory[srcSlot]->clone();
            blockMeta[dstSlot] = srcMeta;
            protectedSlots[dstSlot] = true;
        }
    }
}

void GPU::assignPrefixToBlock(std::size_t block, const std::vector<std::string>& prefixTokens, const std::string& modelId) {
    if (block >= blockMeta.size() || memory[block] == nullptr) {
        return;
    }
    if (hasPrefixKey(modelId, prefixTokens, block)) {
        return;
    }
    blockMeta[block].modelId = modelId;
    blockMeta[block].prefixTokens = prefixTokens;
    blockMeta[block].hasPrefix = true;
}

int GPU::readFromBlock(std::size_t blockId, std::size_t offset) const {
    return memory[blockId]->readFromBlock(offset);
}

void GPU::writeToBlock(std::size_t blockId, std::size_t offset, int value) {
    memory[blockId]->writeToBlock(offset, value);
}

PrefixMatch GPU::findLongestCachedPrefix(const std::string& modelId, std::size_t embeddingSize,
                                         const std::vector<std::string>& promptTokens) const {
    PrefixMatch best;
    best.matchedTokens = 0;
    if (embeddingSize == 0 || blockSize < embeddingSize) {
        return best;
    }
    std::size_t tokensPerBlock = blockSize / embeddingSize;
    std::size_t maxFullBlocks = promptTokens.size() / tokensPerBlock;

    std::vector<std::size_t> currentChain;
    for (std::size_t b = 1; b <= maxFullBlocks; ++b) {
        std::size_t expectedLen = b * tokensPerBlock;
        std::size_t foundSlot = blocksNum;
        for (std::size_t s = 0; s < memory.size(); ++s) {
            if (memory[s] != nullptr && blockMeta[s].hasPrefix &&
                blockMeta[s].modelId == modelId &&
                blockMeta[s].prefixTokens.size() == expectedLen) {
                bool match = true;
                for (std::size_t t = 0; t < expectedLen; ++t) {
                    if (blockMeta[s].prefixTokens[t] != promptTokens[t]) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    foundSlot = s;
                    break;
                }
            }
        }
        if (foundSlot < blocksNum) {
            currentChain.push_back(foundSlot);
            best.matchedTokens = expectedLen;
            best.blockIds = currentChain;
        } else {
            break;
        }
    }
    return best;
}
