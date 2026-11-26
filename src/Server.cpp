#include <fstream>
#include <iostream>
#include <algorithm>
#include <stdexcept>
#include "json.hpp"

#include "Server.h"
#include "Model.h"
#include "SchedulingPolicy.h"

using namespace std;
using json = nlohmann::json;

Config Server::readConfig(string configPath) const{
    std::ifstream input(configPath);
    json config;
    input >> config;
    size_t blockSize = config["block_size"].get<size_t>();
    vector<GPUConfig> gpuConfigs;
    for(auto& gpu: config["gpus"]){
        size_t memoryBytes = gpu["memory_bytes"].get<size_t>();
        GPUConfig gpuConfig{memoryBytes};
        gpuConfigs.push_back(gpuConfig);
    }
    vector<ModelConfig> modelConfigs;
    for(auto& model: config["models"]){
        string id = model["id"].get<string>();
        size_t embeddingSize = model["embedding_size"].get<size_t>();
        ModelConfig modelConfig{id, embeddingSize};
        modelConfigs.push_back(modelConfig);
    }
    vector<RequestConfig> requestConfigs;
    for(auto& request: config["requests"]){
        size_t id = request["id"].get<size_t>();
        string typeStr = request["type"].get<string>();
        if(typeStr != "generative" && typeStr != "text_embedder"){
            throw invalid_argument("invalid request type");
        }
        RequestType type = typeStr=="generative"?RequestType::Generative:RequestType::TextEmbedder;
        string modelId = request["model"].get<string>();
        int admissionCycle = request["cycle"].get<int>();
        string prompt = request["prompt"].get<string>();
        string scriptedOutput = "";
        if (request.count("scripted_output") > 0) {
            scriptedOutput = request["scripted_output"].get<string>();
        }
        size_t maxOutputTokens = 0;
        if (request.count("max_output_tokens") > 0) {
            maxOutputTokens = request["max_output_tokens"].get<size_t>();
        }
        RequestConfig reqConfig{id, type, modelId, admissionCycle, prompt, scriptedOutput, maxOutputTokens};
        requestConfigs.push_back(reqConfig);
    }

    if (config.count("scheduling_policy") == 0) {
        throw invalid_argument("missing scheduling policy");
    }
    string policy = config["scheduling_policy"].get<string>();

    return Config{blockSize, gpuConfigs, modelConfigs, requestConfigs, policy};
}

void Server::cleanup() {
    for (std::size_t i = 0; i < activeRequests.size(); ++i) {
        delete activeRequests[i];
    }
    activeRequests.clear();

    for (std::size_t i = 0; i < waitingRequests.size(); ++i) {
        delete waitingRequests[i];
    }
    waitingRequests.clear();

    for (std::size_t i = 0; i < nonSubmittedRequests.size(); ++i) {
        delete nonSubmittedRequests[i];
    }
    nonSubmittedRequests.clear();

    for (std::size_t i = 0; i < models.size(); ++i) {
        delete models[i];
    }
    models.clear();

    delete policy;
    policy = nullptr;
}

void Server::copyFrom(const Server& other) {
    gpus = other.gpus;
    currentCycle = other.currentCycle;
    requestGpuMap = other.requestGpuMap;

    for (std::size_t i = 0; i < other.models.size(); ++i) {
        models.push_back(new Model(*other.models[i]));
    }

    auto findModel = [this](const std::string& id) -> const Model& {
        for (std::size_t i = 0; i < models.size(); ++i) {
            if (models[i]->getId() == id) {
                return *models[i];
            }
        }
        throw std::invalid_argument("Model not found during copy");
    };

    for (std::size_t i = 0; i < other.nonSubmittedRequests.size(); ++i) {
        const Model& m = findModel(other.nonSubmittedRequests[i]->getModel().getId());
        nonSubmittedRequests.push_back(other.nonSubmittedRequests[i]->clone(m));
    }
    for (std::size_t i = 0; i < other.waitingRequests.size(); ++i) {
        const Model& m = findModel(other.waitingRequests[i]->getModel().getId());
        waitingRequests.push_back(other.waitingRequests[i]->clone(m));
    }
    for (std::size_t i = 0; i < other.activeRequests.size(); ++i) {
        const Model& m = findModel(other.activeRequests[i]->getModel().getId());
        activeRequests.push_back(other.activeRequests[i]->clone(m));
    }

    policy = (other.policy != nullptr) ? other.policy->clone() : nullptr;
}

Server::Server(std::string configPath)
    : gpus(),
      models(),
      nonSubmittedRequests(),
      waitingRequests(),
      activeRequests(),
      policy(nullptr),
      currentCycle(0),
      requestGpuMap() {
    Config cfg = readConfig(configPath);

    for (std::size_t i = 0; i < cfg.gpus.size(); ++i) {
        std::size_t numBlocks = cfg.gpus[i].memoryBytes / cfg.blockSize;
        gpus.push_back(GPU(numBlocks, cfg.blockSize));
    }

    for (std::size_t i = 0; i < cfg.models.size(); ++i) {
        models.push_back(new Model(cfg.models[i].id, cfg.models[i].embeddingSize));
    }

    if (cfg.policy == "arrivalOrder") {
        policy = new ArrivalOrderPolicy();
    } else if (cfg.policy == "shortestJob") {
        policy = new ShortestJobPolicy();
    } else if (cfg.policy == "longestPrefix") {
        policy = new LongestPrefixPolicy();
    } else {
        cleanup();
        throw std::invalid_argument("invalid scheduling policy");
    }

    for (std::size_t i = 0; i < cfg.requests.size(); ++i) {
        const RequestConfig& rc = cfg.requests[i];
        Model* matchedModel = nullptr;
        for (std::size_t m = 0; m < models.size(); ++m) {
            if (models[m]->getId() == rc.modelId) {
                matchedModel = models[m];
                break;
            }
        }
        if (matchedModel == nullptr) {
            cleanup();
            throw std::invalid_argument("unknown model in request");
        }

        if (rc.type == RequestType::Generative) {
            nonSubmittedRequests.push_back(
                new GenerativeRequest(static_cast<int>(rc.id), *matchedModel, rc.admissionCycle,
                                      rc.prompt, rc.scriptedOutput, rc.maxOutputTokens));
        } else {
            nonSubmittedRequests.push_back(
                new EmbeddingRequest(static_cast<int>(rc.id), *matchedModel, rc.admissionCycle, rc.prompt));
        }
    }
}

Server::~Server() {
    cleanup();
}

Server::Server(const Server& other)
    : gpus(),
      models(),
      nonSubmittedRequests(),
      waitingRequests(),
      activeRequests(),
      policy(nullptr),
      currentCycle(0),
      requestGpuMap() {
    copyFrom(other);
}

Server& Server::operator=(const Server& other) {
    if (this == &other) {
        return *this;
    }
    cleanup();
    gpus.clear();
    requestGpuMap.clear();
    copyFrom(other);
    return *this;
}

Server::Server(Server&& other)
    : gpus(std::move(other.gpus)),
      models(std::move(other.models)),
      nonSubmittedRequests(std::move(other.nonSubmittedRequests)),
      waitingRequests(std::move(other.waitingRequests)),
      activeRequests(std::move(other.activeRequests)),
      policy(other.policy),
      currentCycle(other.currentCycle),
      requestGpuMap(std::move(other.requestGpuMap)) {
    other.policy = nullptr;
    other.currentCycle = 0;
}

Server& Server::operator=(Server&& other) {
    if (this == &other) {
        return *this;
    }
    cleanup();
    gpus = std::move(other.gpus);
    models = std::move(other.models);
    nonSubmittedRequests = std::move(other.nonSubmittedRequests);
    waitingRequests = std::move(other.waitingRequests);
    activeRequests = std::move(other.activeRequests);
    policy = other.policy;
    currentCycle = other.currentCycle;
    requestGpuMap = std::move(other.requestGpuMap);
    other.policy = nullptr;
    other.currentCycle = 0;
    return *this;
}
bool Server::step() {
    if (nonSubmittedRequests.empty() && waitingRequests.empty() && activeRequests.empty()) {
        return false;
    }

    std::vector<Request*> stillNonSubmitted;
    for (std::size_t i = 0; i < nonSubmittedRequests.size(); ++i) {
        if (nonSubmittedRequests[i]->getAdmissionCycle() == currentCycle) {
            Request* req = nonSubmittedRequests[i];
            bool canEverFit = false;
            for (std::size_t g = 0; g < gpus.size(); ++g) {
                if (gpus[g].getBlocksForMemory(req->getMaxNeededMemory()) <= gpus[g].getBlocksNum()) {
                    canEverFit = true;
                    break;
                }
            }
            if (!canEverFit) {
                std::cout << "rejected " << req->getId() << " cycle=" << currentCycle << std::endl;
                delete req;
            } else {
                waitingRequests.push_back(req);
            }
        } else {
            stillNonSubmitted.push_back(nonSubmittedRequests[i]);
        }
    }
    nonSubmittedRequests = stillNonSubmitted;

    if (!waitingRequests.empty() && !gpus.empty()) {
        std::vector<const Request*> eligible(waitingRequests.begin(), waitingRequests.end());
        std::vector<int> order = policy->choose(eligible, gpus);

        std::vector<bool> admitted(waitingRequests.size(), false);
        for (std::size_t k = 0; k < order.size(); ++k) {
            int idx = order[k];
            Request* req = waitingRequests[idx];
            std::vector<std::string> cacheable = req->getCacheableTokens();

            std::size_t bestGpu = gpus.size();
            std::size_t bestCachedBlocks = 0;
            std::size_t bestNeededBlocks = 0;

            for (std::size_t g = 0; g < gpus.size(); ++g) {
                PrefixMatch pm;
                if (!cacheable.empty()) {
                    pm = gpus[g].findLongestCachedPrefix(
                        req->getModel().getId(), req->getModel().getEmbeddingSize(), cacheable);
                }
                std::size_t idleCachedCount = 0;
                for (std::size_t b = 0; b < pm.blockIds.size(); ++b) {
                    if (gpus[g].isSlotIdle(pm.blockIds[b])) {
                        idleCachedCount++;
                    }
                }
                std::size_t newBlocks = gpus[g].getBlocksForMemory(req->getNeededMemory(gpus[g]));
                std::size_t totalNeededOnGpu = newBlocks + idleCachedCount;

                if (totalNeededOnGpu <= gpus[g].availableSlots()) {
                    std::size_t cachedBlocksCount = pm.blockIds.size();
                    if (bestGpu == gpus.size() ||
                        cachedBlocksCount > bestCachedBlocks ||
                        (cachedBlocksCount == bestCachedBlocks && totalNeededOnGpu < bestNeededBlocks)) {
                        bestGpu = g;
                        bestCachedBlocks = cachedBlocksCount;
                        bestNeededBlocks = totalNeededOnGpu;
                    }
                }
            }

            if (bestGpu < gpus.size()) {
                if (!cacheable.empty()) {
                    std::size_t donorGpu = gpus.size();
                    PrefixMatch longestDonorMatch;
                    longestDonorMatch.matchedTokens = bestCachedBlocks * (gpus[bestGpu].getBlockSize() / req->getModel().getEmbeddingSize());

                    for (std::size_t g = 0; g < gpus.size(); ++g) {
                        if (g == bestGpu) {
                            continue;
                        }
                        PrefixMatch pm = gpus[g].findLongestCachedPrefix(
                            req->getModel().getId(), req->getModel().getEmbeddingSize(), cacheable);
                        if (pm.blockIds.size() > bestCachedBlocks &&
                            pm.blockIds.size() > longestDonorMatch.blockIds.size()) {
                            donorGpu = g;
                            longestDonorMatch = pm;
                        }
                    }

                    if (donorGpu < gpus.size()) {
                        gpus[bestGpu].copyMemoryFromOtherGPU(gpus[donorGpu], longestDonorMatch.blockIds);
                    }
                }

                req->reserveMemory(gpus[bestGpu]);
                requestGpuMap[req->getId()] = bestGpu;
                activeRequests.push_back(req);
                admitted[idx] = true;
            }
        }

        std::vector<Request*> remainingWaiting;
        for (std::size_t i = 0; i < waitingRequests.size(); ++i) {
            if (!admitted[i]) {
                remainingWaiting.push_back(waitingRequests[i]);
            }
        }
        waitingRequests = remainingWaiting;
    }

    for (std::size_t i = 0; i < activeRequests.size(); ++i) {
        std::size_t gpuIdx = requestGpuMap[activeRequests[i]->getId()];
        activeRequests[i]->act(gpus[gpuIdx]);
    }

    std::vector<Request*> stillActive;
    for (std::size_t i = 0; i < activeRequests.size(); ++i) {
        if (activeRequests[i]->finished()) {
            Request* req = activeRequests[i];
            std::size_t gpuIdx = requestGpuMap[req->getId()];
            std::cout << "finished " << req->getId() << " cycle=" << currentCycle
                      << " gpu=" << gpuIdx << ": " << req->getOutput() << std::endl;
            req->deallocateMemory(gpus[gpuIdx]);
            requestGpuMap.erase(req->getId());
            delete req;
        } else {
            stillActive.push_back(activeRequests[i]);
        }
    }
    activeRequests = stillActive;

    currentCycle++;
    return !nonSubmittedRequests.empty() || !waitingRequests.empty() || !activeRequests.empty();
}

void Server::serve() {
    while (step()) {}
    std::size_t totalCacheHits = 0;
    std::size_t totalEvictions = 0;
    for (std::size_t i = 0; i < gpus.size(); ++i) {
        totalCacheHits += gpus[i].getCacheHits();
        totalEvictions += gpus[i].getEvictions();
    }
    std::cout << "summary: cycles=" << currentCycle
              << " cache_hits=" << totalCacheHits
              << " evictions=" << totalEvictions << std::endl;
}
