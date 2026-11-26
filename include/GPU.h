#ifndef GPU_H_
#define GPU_H_

#include <string>
#include <cstddef>
#include <vector>
#include <map>

struct PrefixMatch {
    std::size_t matchedTokens;
    std::vector<std::size_t> blockIds;
    PrefixMatch() : matchedTokens(0), blockIds() {}
};

class MemoryBlock;
class Request;
class GenerativeRequest;
class EmbeddingRequest;

class GPU {
public:
    GPU(std::size_t blocksNum, std::size_t blockSize);
    ~GPU();
    GPU(const GPU& other);
    GPU& operator=(const GPU& other);
    GPU(GPU&& other);
    GPU& operator=(GPU&& other);

    std::size_t availableSlots() const;
    std::size_t getBlocksForMemory(std::size_t memory) const;
    void reserve(std::size_t n, const Request& request);
    void unreserve(std::size_t n, const Request& request);
    std::size_t allocateBlock(const Request& request);
    void addMemoryBlock(const GenerativeRequest& request, std::size_t slot);
    void addMemoryBlock(const EmbeddingRequest& request, std::size_t slot);
    void acquire(std::size_t slot);
    void release(std::size_t slot);
    void copyMemoryFromOtherGPU(const GPU& other, const std::vector<std::size_t>& blocks);
    void assignPrefixToBlock(std::size_t block, const std::vector<std::string>& prefixTokens, const std::string& modelId);
    int readFromBlock(std::size_t blockId, std::size_t offset) const;
    void writeToBlock(std::size_t blockId, std::size_t offset, int value);
    PrefixMatch findLongestCachedPrefix(const std::string& modelId, std::size_t embeddingSize,
                                        const std::vector<std::string>& promptTokens) const;

    std::size_t getBlockSize() const { return blockSize; }
    std::size_t getBlocksNum() const { return blocksNum; }
    std::size_t getCacheHits() const { return cacheHits; }
    std::size_t getEvictions() const { return evictions; }
    bool isSlotIdle(std::size_t slot) const;

private:
    struct BlockMeta {
        std::string modelId;
        std::vector<std::string> prefixTokens;
        bool hasPrefix;
        BlockMeta() : modelId(""), prefixTokens(), hasPrefix(false) {}
    };

    bool hasPrefixKey(const std::string& modelId, const std::vector<std::string>& prefixTokens, std::size_t excludeSlot) const;

    std::size_t blocksNum;
    std::size_t blockSize;
    std::vector<MemoryBlock*> memory;
    std::size_t reservedSlots;
    std::map<int, std::size_t> requestReservations;
    std::vector<BlockMeta> blockMeta;
    std::size_t cacheHits;
    std::size_t evictions;
};

#endif
