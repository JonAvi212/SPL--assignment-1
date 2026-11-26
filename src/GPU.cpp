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
      blockMeta(blocksNum) {}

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
      blockMeta(other.blockMeta) {
    for (std::size_t i = 0; i < other.memory.size(); ++i) {
        if (other.memory[i] != nullptr) {
            memory[i] = other.memory[i]->clone();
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
    blockMeta = other.blockMeta;
    memory.assign(blocksNum, nullptr);
    for (std::size_t i = 0; i < other.memory.size(); ++i) {
        if (other.memory[i] != nullptr) {
            memory[i] = other.memory[i]->clone();
        }
    }
    return *this;
}

GPU::GPU(GPU&& other)
    : blocksNum(other.blocksNum),
      blockSize(other.blockSize),
      memory(std::move(other.memory)),
      reservedSlots(other.reservedSlots),
      blockMeta(std::move(other.blockMeta)) {
    other.blocksNum = 0;
    other.blockSize = 0;
    other.reservedSlots = 0;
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
    blockMeta = std::move(other.blockMeta);
    other.blocksNum = 0;
    other.blockSize = 0;
    other.reservedSlots = 0;
    return *this;
}

std::size_t GPU::availableSlots() const {
    std::size_t activeOrCached = 0;
    for (std::size_t i = 0; i < memory.size(); ++i) {
        if (memory[i] != nullptr) {
            activeOrCached++;
        }
    }
    if (activeOrCached + reservedSlots >= blocksNum) {
        return 0;
    }
    return blocksNum - activeOrCached - reservedSlots;
}

std::size_t GPU::getBlocksForMemory(std::size_t mem) const {
    if (mem == 0 || blockSize == 0) {
        return 0;
    }
    return (mem + blockSize - 1) / blockSize;
}

void GPU::reserve(std::size_t n, const Request& request) {
    (void)request;
    reservedSlots += n;
}

void GPU::unreserve(std::size_t n, const Request& request) {
    (void)request;
    if (n >= reservedSlots) {
        reservedSlots = 0;
    } else {
        reservedSlots -= n;
    }
}

std::size_t GPU::allocateBlock(const Request& request) {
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
        memory[slot]->acquire();
    }
}

void GPU::release(std::size_t slot) {
    if (slot < memory.size() && memory[slot] != nullptr) {
        IdleAction action = memory[slot]->release();
        if (action == IdleAction::Destroy) {
            delete memory[slot];
            memory[slot] = nullptr;
            blockMeta[slot] = BlockMeta();
        }
    }
}

void GPU::copyMemoryFromOtherGPU(const GPU& other, const std::vector<std::size_t>& blocks) {
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        std::size_t srcSlot = blocks[i];
        std::size_t dstSlot = blocksNum;
        for (std::size_t s = 0; s < memory.size(); ++s) {
            if (memory[s] == nullptr) {
                dstSlot = s;
                break;
            }
        }
        if (dstSlot == blocksNum) {
            for (std::size_t s = 0; s < memory.size(); ++s) {
                if (memory[s] != nullptr && memory[s]->getRefCount() == 0) {
                    delete memory[s];
                    memory[s] = nullptr;
                    dstSlot = s;
                    break;
                }
            }
        }
        if (dstSlot < blocksNum && other.memory[srcSlot] != nullptr) {
            memory[dstSlot] = other.memory[srcSlot]->clone();
            blockMeta[dstSlot] = other.blockMeta[srcSlot];
        }
    }
}

void GPU::assignPrefixToBlock(std::size_t block, const std::vector<std::string>& prefixTokens, const std::string& modelId) {
    if (block < blockMeta.size()) {
        blockMeta[block].modelId = modelId;
        blockMeta[block].prefixTokens = prefixTokens;
        blockMeta[block].hasPrefix = true;
    }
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
