// Copyright (C) 2019-2023 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under the License.

#include <sys/resource.h>

#include <atomic>
#include <string>
#include <thread>

#include "../DiskANN/include/diskann/defaults.h"
#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "diskann/diskann_gpu.h"
#include "diskann/utils.h"
#include "filemanager/FileManager.h"
#include "filemanager/impl/LocalFileManager.h"
#include "index/diskann/diskann_config.h"
#include "knowhere/comp/brute_force.h"
#include "knowhere/comp/knowhere_check.h"
#include "knowhere/expected.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/utils.h"
#include "utils.h"

#if __has_include(<filesystem>)
#include <filesystem>
namespace fs = std::filesystem;
#elif __has_include(<experimental/filesystem>)
#include <experimental/filesystem>
namespace fs = std::experimental::filesystem;
#else
error "Missing the <filesystem> header."
#endif
#include <fstream>

namespace {
std::string kDir = fs::current_path().string() + "/diskann_test";
std::string kRawDataPath = kDir + "/raw_data";
std::string kL2IndexDir = kDir + "/l2_index";
std::string kIPIndexDir = kDir + "/ip_index";
std::string kCOSINEIndexDir = kDir + "/cosine_index";
std::string kL2IndexPrefix = kL2IndexDir + "/l2";
std::string kIPIndexPrefix = kIPIndexDir + "/ip";
std::string kCOSINEIndexPrefix = kCOSINEIndexDir + "/cosine";

constexpr uint32_t kNumRows = 1000;
constexpr uint32_t kNumQueries = 10;
constexpr uint32_t kDim = 128;
constexpr uint32_t kLargeDim = 256;
// 4096-dim fp32 == 16384 bytes/point, exactly MAX_VECTOR_SIZE (16 KB). Guards the
// large-dimension path enabled by raising diskann::defaults::MAX_VECTOR_SIZE.
constexpr uint32_t k4kDim = 4096;
constexpr uint32_t kK = 10;
#ifdef KNOWHERE_WITH_CUVS
// This test is expected to run on a GPU with at least 2 GB of RAM
constexpr uint32_t defaultMaxDegree = 64;
constexpr uint32_t defaultSearchListSize = 64;
#else
constexpr uint32_t defaultMaxDegree = 56;
constexpr uint32_t defaultSearchListSize = 36;
#endif
constexpr float kKnnRecall = 0.9;
constexpr float AiSAQKnnRecall = 0.01;
constexpr float kL2RangeAp = 0.9;
constexpr float kIpRangeAp = 0.9;
constexpr float kCosineRangeAp = 0.9;
}  // namespace
TEST_CASE("Valid diskann build params test", "[diskann]") {
    int rows_num = 1000000;
    auto version = GenTestVersionList();

    auto ratio = GENERATE(as<float>{}, 0.01, 0.1, 0.125);

    float pq_code_budget_gb = sizeof(float) * kDim * rows_num * 0.125 / (1024 * 1024 * 1024);
    float search_cache_budget_gb = sizeof(float) * kDim * rows_num * 0.05 / (1024 * 1024 * 1024);

    auto test_gen = [&]() {
        knowhere::Json json;
        json["dim"] = kDim;
        json["metric_type"] = "L2";
        json["k"] = 100;
        json["index_prefix"] = kL2IndexPrefix;
        json["data_path"] = kRawDataPath;
        json["max_degree"] = 24;
        json["search_list_size"] = 64;
        json["vec_field_size_gb"] = 1.0;
        json["pq_code_budget_gb_ratio"] = ratio;
        json["pq_code_budget_gb"] = pq_code_budget_gb;
        json["build_dram_budget_gb"] = 32.0;
        json["search_cache_budget_gb_ratio"] = ratio;
        json["search_cache_budget_gb"] = search_cache_budget_gb;
        json["beamwidth"] = 8;
        json["min_k"] = 10;
        json["max_k"] = 8000;
        return json;
    };

    SECTION("Dynamic param check") {
        knowhere::Json test_json = test_gen();

        auto cfg = knowhere::IndexStaticFaced<float>::CreateConfig(knowhere::IndexEnum::INDEX_DISKANN, version);
        knowhere::Json json_(test_json);
        std::string msg;
        auto res = knowhere::Config::FormatAndCheck(*cfg, json_, &msg);
        REQUIRE(res == knowhere::Status::success);
        res = knowhere::Config::Load(*cfg, json_, knowhere::PARAM_TYPE::TRAIN, &msg);
        REQUIRE(res == knowhere::Status::success);

        knowhere::DiskANNConfig diskCfg = static_cast<const knowhere::DiskANNConfig&>(*cfg);
        REQUIRE(diskCfg.pq_code_budget_gb == std::max(pq_code_budget_gb, 1.0f * ratio));
        REQUIRE(diskCfg.search_cache_budget_gb == std::max(search_cache_budget_gb, 1.0f * ratio));
    }
}

TEST_CASE("Invalid diskann params test", "[diskann]") {
    fs::remove_all(kDir);
    fs::remove(kDir);
    REQUIRE_NOTHROW(fs::create_directory(kDir));
    REQUIRE_NOTHROW(fs::create_directory(kL2IndexDir));
    REQUIRE_NOTHROW(fs::create_directory(kIPIndexDir));
    int rows_num = kNumRows;
    auto version = GenTestVersionList();
    auto test_gen = [rows_num]() {
        knowhere::Json json;
        json["dim"] = kDim;
        json["metric_type"] = "L2";
        json["k"] = 100;
        json["index_prefix"] = kL2IndexPrefix;
        json["data_path"] = kRawDataPath;
        json["max_degree"] = 32;
        json["search_list_size"] = 64;
        json["pq_code_budget_gb"] = sizeof(float) * kDim * rows_num * 0.125 / (1024 * 1024 * 1024);
        json["build_dram_budget_gb"] = 32.0;
        json["search_cache_budget_gb"] = sizeof(float) * kDim * rows_num * 0.05 / (1024 * 1024 * 1024);
        json["beamwidth"] = 8;
        json["min_k"] = 10;
        json["max_k"] = 8000;
        return json;
    };
    std::shared_ptr<milvus::FileManager> file_manager = std::make_shared<milvus::LocalFileManager>();
    auto diskann_index_pack = knowhere::Pack(file_manager);
    auto base_ds = GenDataSet(rows_num, kDim, 30);
    auto base_ptr = static_cast<const float*>(base_ds->GetTensor());
    WriteRawDataToDisk<float>(kRawDataPath, base_ptr, rows_num, kDim);
    // build process
    SECTION("Invalid build params test") {
        knowhere::DataSetPtr ds_ptr = nullptr;
        auto diskann =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>("DISKANN", version, diskann_index_pack).value();
        knowhere::Json test_json;
        knowhere::Status test_stat;
        // invalid metric type
        test_json = test_gen();
        test_json["metric_type"] = knowhere::metric::JACCARD;
        test_stat = diskann.Build(ds_ptr, test_json);
        REQUIRE(test_stat == knowhere::Status::invalid_metric_type);
        // raw data path not exist
        test_json = test_gen();
        test_json["data_path"] = kL2IndexPrefix + ".temp";
        test_stat = diskann.Build(ds_ptr, test_json);
        REQUIRE(test_stat == knowhere::Status::disk_file_error);
    }

    SECTION("Invalid search params test") {
        knowhere::DataSetPtr ds_ptr = nullptr;
        auto binarySet = knowhere::BinarySet();
        auto diskann =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>("DISKANN", version, diskann_index_pack).value();
        knowhere::Json test_json = test_gen();
        diskann.Build(ds_ptr, test_json);
        diskann.Serialize(binarySet);
        diskann.Deserialize(binarySet, test_gen());

        auto query_ds = GenDataSet(kNumQueries, kDim, 42);

#ifndef KNOWHERE_WITH_CARDINAL
        // search list size < topk
        {
            test_json = test_gen();
            test_json["search_list_size"] = 1;
            auto res = diskann.Search(query_ds, test_json, nullptr);
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error() == knowhere::Status::out_of_range_in_json);
        }
#endif
    }
    fs::remove_all(kDir);
    fs::remove(kDir);
}

// int8 data only supports L2: IP/COSINE need normalized / augmented float vectors that int8 cannot hold.
inline void
check_int8_non_l2_rejected(const std::string& index_type, const std::string& metric_str, int32_t version) {
    fs::remove_all(kDir);
    REQUIRE_NOTHROW(fs::create_directories(kL2IndexDir));
    std::shared_ptr<milvus::FileManager> file_manager = std::make_shared<milvus::LocalFileManager>();
    auto pack = knowhere::Pack(file_manager);
    auto index = knowhere::IndexFactory::Instance().Create<knowhere::int8>(index_type, version, pack).value();
    knowhere::Json json;
    json["dim"] = kDim;
    json["metric_type"] = metric_str;
    json["k"] = kK;
    json["index_prefix"] = kL2IndexPrefix;
    json["data_path"] = kRawDataPath;
    json["max_degree"] = 56;
    json["search_list_size"] = 128;
    json["pq_code_budget_gb"] = sizeof(int8_t) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
    json["search_cache_budget_gb"] = 0;
    json["build_dram_budget_gb"] = 32.0;
    knowhere::DataSetPtr ds_ptr = nullptr;
    auto status = index.Build(ds_ptr, json);
    CAPTURE(index_type, metric_str);
    REQUIRE(status == knowhere::Status::invalid_metric_type);
    fs::remove_all(kDir);
}

template <typename DataType>
inline void
base_search() {
    fs::remove_all(kDir);
    fs::remove(kDir);
    REQUIRE_NOTHROW(fs::create_directory(kDir));
    REQUIRE_NOTHROW(fs::create_directory(kL2IndexDir));
    REQUIRE_NOTHROW(fs::create_directory(kIPIndexDir));
    REQUIRE_NOTHROW(fs::create_directory(kCOSINEIndexDir));

    auto metric_str = GENERATE(as<std::string>{}, knowhere::metric::L2, knowhere::metric::IP, knowhere::metric::COSINE);
    auto version = GenTestVersionList();
    if constexpr (std::is_same_v<DataType, knowhere::int8>) {
        if (metric_str != knowhere::metric::L2) {
            check_int8_non_l2_rejected("DISKANN", metric_str, version);
            return;
        }
    }
    int max_degree = 56;
    int knn_search_list_size = 36;

#ifdef KNOWHERE_WITH_CUVS
    if (is_gpu_available()) {
        max_degree = defaultMaxDegree;
        knn_search_list_size = defaultSearchListSize;
    }
#endif

    std::unordered_map<knowhere::MetricType, std::string> metric_dir_map = {
        {knowhere::metric::L2, kL2IndexPrefix},
        {knowhere::metric::IP, kIPIndexPrefix},
        {knowhere::metric::COSINE, kCOSINEIndexPrefix},
    };
    std::unordered_map<knowhere::MetricType, float> metric_range_ap_map = {
        {knowhere::metric::L2, kL2RangeAp},
        {knowhere::metric::IP, kIpRangeAp},
        {knowhere::metric::COSINE, kCosineRangeAp},
    };

    // cuVS fp16 Vamana (GPU, L2) sums distances in half; keep them below 65504.
    const float max_val =
        std::is_same_v<DataType, knowhere::fp16> && metric_str == knowhere::metric::L2 ? 12.5f : 100.0f;

    auto base_gen = [&metric_str, max_val]() {
        knowhere::Json json;
        json["dim"] = kDim;
        json["metric_type"] = metric_str;
        json["k"] = kK;
        if (metric_str == knowhere::metric::L2) {
            json["radius"] = CFG_FLOAT::value_type(200000 * (max_val / 100) * (max_val / 100));
            json["range_filter"] = CFG_FLOAT::value_type(0);
        } else if (metric_str == knowhere::metric::IP) {
            json["radius"] = CFG_FLOAT::value_type(350000);
            json["range_filter"] = std::numeric_limits<CFG_FLOAT::value_type>::max();
        } else {
            json["radius"] = 0.75f;
            json["range_filter"] = 1.0f;
        }
        return json;
    };

    auto build_gen = [&base_gen, &metric_str, &metric_dir_map, max_degree]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["data_path"] = kRawDataPath;
        json["max_degree"] = max_degree;
        json["search_list_size"] = 128;
        json["pq_code_budget_gb"] = sizeof(float) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
        json["search_cache_budget_gb"] = sizeof(float) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
        json["build_dram_budget_gb"] = 32.0;
        return json;
    };

    auto deserialize_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["search_cache_budget_gb"] = sizeof(float) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
        return json;
    };

    auto knn_search_gen = [&base_gen, &metric_str, &metric_dir_map, knn_search_list_size]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["search_list_size"] = knn_search_list_size;
        json["beamwidth"] = 8;
        return json;
    };

    auto range_search_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["beamwidth"] = 8;
        return json;
    };

    auto fp32_query_ds = GenDataSet(kNumQueries, kDim, 42, max_val);
    knowhere::DataSetPtr knn_gt_ptr = nullptr;
    knowhere::DataSetPtr range_search_gt_ptr = nullptr;
    auto fp32_base_ds = GenDataSet(kNumRows, kDim, 30, max_val);

    auto base_ds = knowhere::ConvertToDataTypeIfNeeded<DataType>(fp32_base_ds);
    auto query_ds = knowhere::ConvertToDataTypeIfNeeded<DataType>(fp32_query_ds);

    {
        auto base_ptr = static_cast<const DataType*>(base_ds->GetTensor());
        WriteRawDataToDisk<DataType>(kRawDataPath, base_ptr, kNumRows, kDim);

        // generate the gt of knn search and range search
        auto base_json = base_gen();
        auto result_knn = knowhere::BruteForce::Search<DataType>(base_ds, query_ds, base_json, nullptr);
        knn_gt_ptr = result_knn.value();
        auto result_range = knowhere::BruteForce::RangeSearch<DataType>(base_ds, query_ds, base_json, nullptr);
        range_search_gt_ptr = result_range.value();
    }

    SECTION("Test search and range search") {
        std::shared_ptr<milvus::FileManager> file_manager = std::make_shared<milvus::LocalFileManager>();
        auto diskann_index_pack = knowhere::Pack(file_manager);
        knowhere::Json deserialize_json = knowhere::Json::parse(deserialize_gen().dump());
        knowhere::BinarySet binset;

        auto build_json = build_gen().dump();
        knowhere::Json json = knowhere::Json::parse(build_json);
        // build process
        {
            knowhere::DataSetPtr ds_ptr = nullptr;
            auto diskann =
                knowhere::IndexFactory::Instance().Create<DataType>("DISKANN", version, diskann_index_pack).value();
            diskann.Build(ds_ptr, json);
            diskann.Serialize(binset);
        }
        {
            // knn search
            auto diskann =
                knowhere::IndexFactory::Instance().Create<DataType>("DISKANN", version, diskann_index_pack).value();
            diskann.Deserialize(binset, deserialize_json);
            REQUIRE(diskann.HasRawData(metric_str) ==
                    knowhere::IndexStaticFaced<DataType>::HasRawData("DISKANN", version, json));

            auto knn_search_json = knn_search_gen().dump();
            knowhere::Json knn_json = knowhere::Json::parse(knn_search_json);
            auto res = diskann.Search(query_ds, knn_json, nullptr);
            REQUIRE(res.has_value());
            auto knn_recall = GetKNNRecall(*knn_gt_ptr, *res.value());
            CAPTURE(knn_json.dump());
            REQUIRE(knn_recall > kKnnRecall);
            // knn search without cache file
            {
                std::string cached_nodes_file_path =
                    std::string(build_gen()["index_prefix"]) + std::string("_cached_nodes.bin");
                if (fs::exists(cached_nodes_file_path)) {
                    fs::remove(cached_nodes_file_path);
                }
                auto diskann_tmp =
                    knowhere::IndexFactory::Instance().Create<DataType>("DISKANN", version, diskann_index_pack).value();
                diskann_tmp.Deserialize(binset, deserialize_json);
                auto knn_search_json = knn_search_gen().dump();
                knowhere::Json knn_json = knowhere::Json::parse(knn_search_json);
                auto res = diskann_tmp.Search(query_ds, knn_json, nullptr);
                REQUIRE(res.has_value());
                REQUIRE(GetKNNRecall(*knn_gt_ptr, *res.value()) >= kKnnRecall);
            }
            // knn search with bitset
            std::vector<std::function<std::vector<uint8_t>(size_t, size_t)>> gen_bitset_funcs = {
                GenerateBitsetWithFirstTbitsSet, GenerateBitsetWithRandomTbitsSet};
            const auto bitset_percentages = {0.4f, 0.98f};
            const auto bitset_thresholds = {-1.0f, 0.9f};
            for (const float threshold : bitset_thresholds) {
                knn_json["filter_threshold"] = threshold;
                for (const float percentage : bitset_percentages) {
                    for (const auto& gen_func : gen_bitset_funcs) {
                        auto bitset_data = gen_func(kNumRows, percentage * kNumRows);
                        knowhere::BitsetView bitset(bitset_data.data(), kNumRows);
                        auto results = diskann.Search(query_ds, knn_json, bitset);
                        auto gt = knowhere::BruteForce::Search<DataType>(base_ds, query_ds, knn_json, bitset);
                        float recall = GetKNNRecall(*gt.value(), *results.value());
                        if (percentage == 0.98f) {
                            REQUIRE(recall >= 0.9f);
                        } else {
                            REQUIRE(recall >= kKnnRecall);
                        }
                    }
                }
            }

            // A fully filtered search returns before doing any I/O. Verify that
            // the early return still restores the scratch slot to thread_data;
            // cal_size() includes the number of currently available slots.
            auto fully_filtered_query = knowhere::ConvertToDataTypeIfNeeded<DataType>(GenDataSet(1, kDim, 43));
            auto fully_filtered_data = GenerateBitsetWithFirstTbitsSet(kNumRows, kNumRows);
            knowhere::BitsetView fully_filtered_bitset(fully_filtered_data.data(), kNumRows);
            const auto size_before_fully_filtered_search = diskann.Size();
            auto fully_filtered_results = diskann.Search(fully_filtered_query, knn_json, fully_filtered_bitset);
            REQUIRE(fully_filtered_results.has_value());
            for (uint32_t i = 0; i < kK; ++i) {
                REQUIRE(fully_filtered_results.value()->GetIds()[i] == -1);
            }
            REQUIRE(diskann.Size() == size_before_fully_filtered_search);

            // range search process
            auto range_search_json = range_search_gen().dump();
            knowhere::Json range_json = knowhere::Json::parse(range_search_json);
            auto range_search_res = diskann.RangeSearch(query_ds, range_json, nullptr);
            REQUIRE(range_search_res.has_value());
            auto ap = GetRangeSearchRecall(*range_search_gt_ptr, *range_search_res.value());
            float standard_ap = metric_range_ap_map[metric_str];
            REQUIRE(ap > standard_ap);
        }
    }
    fs::remove_all(kDir);
    fs::remove(kDir);
}

TEST_CASE("Test DiskANNIndexNode.", "[diskann]") {
    base_search<knowhere::fp32>();
}

TEST_CASE("Test DiskANNIndexNode fp16.", "[diskann]") {
    base_search<knowhere::fp16>();
}

TEST_CASE("Test DiskANNIndexNode bf16.", "[diskann]") {
    base_search<knowhere::bf16>();
}

TEST_CASE("Test DiskANNIndexNode int8 (L2 only).", "[diskann]") {
    base_search<knowhere::int8>();
}

TEST_CASE("Test DiskANN CalcDistByIDs with all vectors cached", "[diskann]") {
    fs::remove_all(kDir);
    REQUIRE_NOTHROW(fs::create_directories(kCOSINEIndexDir));

#ifdef KNOWHERE_WITH_CARDINAL
    // This case verifies native DiskANN's cached-node file contract.
    // Cardinal-backed DISKANN keeps its cache inside Cardinal storage instead.
    constexpr const char* diskann_type = "DISKANN_DEPRECATED";
#else
    constexpr const char* diskann_type = "DISKANN";
#endif

    auto version = GenTestVersionList();
    auto base_ds = knowhere::ConvertToDataTypeIfNeeded<knowhere::fp16>(GenDataSet(kNumRows, kDim, 30));
    auto base_ptr = static_cast<const knowhere::fp16*>(base_ds->GetTensor());
    WriteRawDataToDisk<knowhere::fp16>(kRawDataPath, base_ptr, kNumRows, kDim);

    knowhere::Json build_json;
    build_json["dim"] = kDim;
    build_json["metric_type"] = knowhere::metric::COSINE;
    build_json["index_prefix"] = kCOSINEIndexPrefix;
    build_json["data_path"] = kRawDataPath;
    build_json["max_degree"] = 56;
    build_json["search_list_size"] = 128;
    build_json["pq_code_budget_gb"] = sizeof(knowhere::fp16) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
    build_json["search_cache_budget_gb"] = sizeof(knowhere::fp16) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
    build_json["build_dram_budget_gb"] = 32.0;

    std::shared_ptr<milvus::FileManager> file_manager = std::make_shared<milvus::LocalFileManager>();
    auto diskann_index_pack = knowhere::Pack(file_manager);
    auto diskann =
        knowhere::IndexFactory::Instance().Create<knowhere::fp16>(diskann_type, version, diskann_index_pack).value();
    REQUIRE(diskann.Build(nullptr, build_json) == knowhere::Status::success);

    knowhere::BinarySet binset;
    REQUIRE(diskann.Serialize(binset) == knowhere::Status::success);

    knowhere::Json deserialize_json;
    deserialize_json["dim"] = kDim;
    deserialize_json["metric_type"] = knowhere::metric::COSINE;
    deserialize_json["index_prefix"] = kCOSINEIndexPrefix;
    deserialize_json["search_cache_budget_gb"] = build_json["search_cache_budget_gb"];

    auto loaded_diskann =
        knowhere::IndexFactory::Instance().Create<knowhere::fp16>(diskann_type, version, diskann_index_pack).value();
    REQUIRE(loaded_diskann.Deserialize(binset, deserialize_json) == knowhere::Status::success);

    std::unique_ptr<uint32_t[]> cached_ids;
    size_t num_cached_ids = 0;
    size_t cached_id_dim = 0;
    diskann::load_bin<uint32_t>(diskann::get_cached_nodes_file(kCOSINEIndexPrefix), cached_ids, num_cached_ids,
                                cached_id_dim);
    REQUIRE(num_cached_ids > 0);
    REQUIRE(cached_id_dim == 1);

    const int64_t cached_id = cached_ids[0];
    auto query_ds = knowhere::GenDataSet(1, kDim, base_ptr + cached_id * kDim);
    auto result = loaded_diskann.CalcDistByIDs(query_ds, nullptr, &cached_id, 1, true);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDistance()[0] == Catch::Approx(1.0f).margin(0.001f));

    fs::remove_all(kDir);
}

#ifdef KNOWHERE_WITH_CUVS
TEST_CASE("Test DiskANN Build Index", "[diskann]") {
    auto version = GenTestVersionList();
    knowhere::Status test_stat;
    if (is_gpu_available()) {
        for (const uint32_t dim : {kDim}) {
            fs::remove_all(kDir);
            fs::remove(kDir);
            REQUIRE_NOTHROW(fs::create_directories(kL2IndexDir));

            auto base_gen = [=] {
                knowhere::Json json;
                json["dim"] = dim;
                json["metric_type"] = knowhere::metric::L2;
                json["k"] = kK;
                return json;
            };

            auto build_gen = [=]() {
                knowhere::Json json = base_gen();
                json["index_prefix"] = kL2IndexPrefix;
                json["data_path"] = kRawDataPath;
                json["max_degree"] = 64;
                json["search_list_size"] = 128;
                json["pq_code_budget_gb"] = sizeof(float) * dim * kNumRows * 0.03125 / (1024 * 1024 * 1024);
                json["build_dram_budget_gb"] = 0.4;
                return json;
            };

            auto base_ds = GenDataSet(kNumRows, dim, 30);
            auto base_ptr = static_cast<const float*>(base_ds->GetTensor());
            WriteRawDataToDisk<float>(kRawDataPath, base_ptr, kNumRows, dim);

            std::shared_ptr<milvus::FileManager> file_manager = std::make_shared<milvus::LocalFileManager>();
            auto diskann_index_pack = knowhere::Pack(file_manager);

            knowhere::DataSetPtr ds_ptr = nullptr;
            auto diskann = knowhere::IndexFactory::Instance()
                               .Create<knowhere::fp32>("DISKANN", version, diskann_index_pack)
                               .value();
            auto build_json = build_gen().dump();
            knowhere::Json json = knowhere::Json::parse(build_json);
            diskann.Build(ds_ptr, json);

            SECTION("Invalid build params for GPU test") {
                json["max_degree"] = 56;
                json["index_prefix"] = kL2IndexDir + "/l2a";
                test_stat = diskann.Build(ds_ptr, json);
                REQUIRE(test_stat == knowhere::Status::success);
                json["max_degree"] = 64;
                json["search_list_size"] = kK;
                json["index_prefix"] = kL2IndexDir + "/l2b";
                test_stat = diskann.Build(ds_ptr, json);
                REQUIRE(test_stat == knowhere::Status::success);
                json["max_degree"] = 64;
                json["search_list_size"] = 100;
                json["index_prefix"] = kL2IndexDir + "/l2c";
                test_stat = diskann.Build(ds_ptr, json);
                REQUIRE(test_stat == knowhere::Status::success);
            }
        }
        fs::remove_all(kDir);
        fs::remove(kDir);
    }
}
#endif

// This test case only check L2
TEST_CASE("Test DiskANN GetVectorByIds", "[diskann]") {
    auto version = GenTestVersionList();
    for (const uint32_t dim : {kDim, kLargeDim}) {
        fs::remove_all(kDir);
        fs::remove(kDir);
        REQUIRE_NOTHROW(fs::create_directories(kL2IndexDir));

        auto base_gen = [=] {
            knowhere::Json json;
            json["dim"] = dim;
            json["metric_type"] = knowhere::metric::L2;
            json["k"] = kK;
            return json;
        };

        auto build_gen = [=]() {
            knowhere::Json json = base_gen();
            json["index_prefix"] = kL2IndexPrefix;
            json["data_path"] = kRawDataPath;
            json["max_degree"] = 32;
            json["search_list_size"] = kK;
            json["pq_code_budget_gb"] = sizeof(float) * dim * kNumRows * 0.03125 / (1024 * 1024 * 1024);
            json["build_dram_budget_gb"] = 32.0;
            return json;
        };

        auto query_ds = GenDataSet(kNumQueries, dim, 42);
        auto base_ds = GenDataSet(kNumRows, dim, 30);
        auto base_ptr = static_cast<const float*>(base_ds->GetTensor());
        WriteRawDataToDisk<float>(kRawDataPath, base_ptr, kNumRows, dim);

        std::shared_ptr<milvus::FileManager> file_manager = std::make_shared<milvus::LocalFileManager>();
        auto diskann_index_pack = knowhere::Pack(file_manager);

        knowhere::DataSetPtr ds_ptr = nullptr;
        auto diskann =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>("DISKANN", version, diskann_index_pack).value();
        auto build_json = build_gen().dump();
        knowhere::Json json = knowhere::Json::parse(build_json);
        diskann.Build(ds_ptr, json);
        knowhere::BinarySet binset;
        diskann.Serialize(binset);
        {
            std::vector<double> cache_sizes = {0, 1.0f * sizeof(float) * dim * kNumRows * 0.125 / (1024 * 1024 * 1024)};
            for (const auto cache_size : cache_sizes) {
                auto deserialize_gen = [&base_gen, cache = cache_size]() {
                    knowhere::Json json = base_gen();
                    json["index_prefix"] = kL2IndexPrefix;
                    json["search_cache_budget_gb"] = cache;
                    return json;
                };
                knowhere::Json deserialize_json = knowhere::Json::parse(deserialize_gen().dump());
                auto index = knowhere::IndexFactory::Instance()
                                 .Create<knowhere::fp32>("DISKANN", version, diskann_index_pack)
                                 .value();
                auto ret = index.Deserialize(binset, deserialize_json);
                REQUIRE(ret == knowhere::Status::success);

                REQUIRE(diskann.HasRawData(knowhere::metric::L2) ==
                        knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData("DISKANN", version, json));

                if (!diskann.HasRawData(knowhere::metric::L2)) {
                    continue;
                }

                std::vector<double> ids_sizes = {1, kNumRows * 0.2, kNumRows * 0.7, kNumRows};
                for (const auto ids_size : ids_sizes) {
                    LOG_KNOWHERE_DEBUG_ << "Testing dim = " << dim << ", cache_size = " << cache_size
                                        << ", ids_size = " << ids_size;
                    auto ids_ds = GenIdsDataSet(ids_size, ids_size);
                    auto results = index.GetVectorByIds(ids_ds);
                    REQUIRE(results.has_value());
                    auto xb = (float*)base_ds->GetTensor();
                    auto data = (float*)results.value()->GetTensor();
                    for (size_t i = 0; i < ids_size; ++i) {
                        auto id = ids_ds->GetIds()[i];
                        for (size_t j = 0; j < dim; ++j) {
                            REQUIRE(data[i * dim + j] == xb[id * dim + j]);
                        }
                    }
                }
            }
        }
    }
    fs::remove_all(kDir);
    fs::remove(kDir);
}

TEST_CASE("Test_AiSAQ_dynamic_cache", "[diskann]") {
    std::string index_type = "AISAQ";
    constexpr uint32_t kNumRowsTest = 10000;
    constexpr uint32_t kNumQueriesTest = 10;
    fs::remove_all(kDir);
    fs::remove(kDir);
    REQUIRE_NOTHROW(fs::create_directory(kDir));
    REQUIRE_NOTHROW(fs::create_directory(kL2IndexDir));
    REQUIRE_NOTHROW(fs::create_directory(kIPIndexDir));
    REQUIRE_NOTHROW(fs::create_directory(kCOSINEIndexDir));
    auto metric_str = GENERATE(as<std::string>{}, knowhere::metric::COSINE, knowhere::metric::IP, knowhere::metric::L2);
    auto version = GenTestVersionList();

    std::unordered_map<knowhere::MetricType, std::string> metric_dir_map = {
        {knowhere::metric::L2, kL2IndexPrefix},
        {knowhere::metric::IP, kIPIndexPrefix},
        {knowhere::metric::COSINE, kCOSINEIndexPrefix},
    };
    std::unordered_map<knowhere::MetricType, float> metric_range_ap_map = {
        {knowhere::metric::L2, kL2RangeAp},
        {knowhere::metric::IP, kIpRangeAp},
        {knowhere::metric::COSINE, kCosineRangeAp},
    };

    auto base_gen = [&metric_str]() {
        knowhere::Json json;
        json["dim"] = kDim;
        json["metric_type"] = metric_str;
        json["k"] = kK;
        if (metric_str == knowhere::metric::L2) {
            json["radius"] = CFG_FLOAT::value_type(200000);
            json["range_filter"] = CFG_FLOAT::value_type(0);
        } else if (metric_str == knowhere::metric::IP) {
            json["radius"] = CFG_FLOAT::value_type(350000);
            json["range_filter"] = std::numeric_limits<CFG_FLOAT::value_type>::max();
        } else {
            json["radius"] = 0.75f;
            json["range_filter"] = 1.0f;
        }
        return json;
    };

    auto build_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["data_path"] = kRawDataPath;
        json["max_degree"] = 64;
        json["search_list_size"] = 128;
        json["pq_code_budget_gb"] = sizeof(float) * kDim * kNumRowsTest * 0.125 * 0.5 / (1024 * 1024 * 1024);
        json["search_cache_budget_gb"] = 0;
        json["build_dram_budget_gb"] = 16.0;
        json["rearrange"] = true;
        json["inline_pq"] = 0;
        json["pq_cache_size"] = 0;
        return json;
    };

    auto deserialize_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["search_cache_budget_gb"] = 0;
        json["pq_cache_size"] = 0;
        return json;
    };

    auto knn_search_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["search_list_size"] = defaultSearchListSize;
        json["beamwidth"] = 4;
        json["vectors_beamwidth"] = 4;
        return json;
    };

    std::shared_ptr<milvus::FileManager> file_manager = std::make_shared<milvus::LocalFileManager>();
    auto diskann_index_pack = knowhere::Pack(file_manager);
    auto fp32_base_ds = GenDataSet(kNumRowsTest, kLargeDim, 30);
    auto fp32_query_ds = GenDataSet(kNumQueriesTest, kLargeDim, 42);

    knowhere::BinarySet binset;
    auto build_json = build_gen().dump();
    knowhere::Json json = knowhere::Json::parse(build_json);
    knowhere::Json deserialize_json = knowhere::Json::parse(deserialize_gen().dump());
    auto base_ds = knowhere::ConvertToDataTypeIfNeeded<knowhere::fp32>(fp32_base_ds);
    auto query_ds = knowhere::ConvertToDataTypeIfNeeded<knowhere::fp32>(fp32_query_ds);
    knowhere::DataSetPtr knn_gt_ptr = nullptr;
    knowhere::DataSetPtr range_search_gt_ptr = nullptr;

    {
        auto base_ptr = static_cast<const knowhere::fp32*>(base_ds->GetTensor());
        WriteRawDataToDisk<knowhere::fp32>(kRawDataPath, base_ptr, kNumRowsTest, kDim);

        // generate the gt of knn search and range search
        auto base_json = base_gen();

        auto result_knn = knowhere::BruteForce::Search<knowhere::fp32>(base_ds, query_ds, base_json, nullptr);
        knn_gt_ptr = result_knn.value();
        auto result_range = knowhere::BruteForce::RangeSearch<knowhere::fp32>(base_ds, query_ds, base_json, nullptr);
        range_search_gt_ptr = result_range.value();
    }
    // build process
    {
        knowhere::DataSetPtr ds_ptr = nullptr;
        auto diskann =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version, diskann_index_pack).value();

        diskann.Build(ds_ptr, json);
        diskann.Serialize(binset);
    }
    {
        auto knn_search_json = knn_search_gen().dump();
        knowhere::Json knn_json = knowhere::Json::parse(knn_search_json);
        auto diskann =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version, diskann_index_pack).value();
        diskann.Deserialize(binset, deserialize_json);

        knn_json["pq_read_page_cache_size"] = 0;
        auto start = std::chrono::high_resolution_clock::now();
        auto results = diskann.Search(query_ds, knn_json, nullptr);
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        std::cout << "*********************** First Run time: " << duration.count() << " ms"
                  << " read_page_cache_size: 0 KiB" << std::endl;
        uint32_t read_page_cache_size_limit = /*diskann::defaults::MAX_PQ_READ_PAGE_CACHE_SIZE*/ 204800;
        for (uint32_t read_page_cache_size = 0; read_page_cache_size < read_page_cache_size_limit;
             read_page_cache_size += 4096) {
            knn_json["pq_read_page_cache_size"] = read_page_cache_size;
            auto start = std::chrono::high_resolution_clock::now();
            auto loop_results = diskann.Search(query_ds, knn_json, nullptr);
            REQUIRE(loop_results.has_value());
            auto end = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
            std::cout << "*********************** Run time: " << duration.count() << " ms"
                      << " read_page_cache_size: " << read_page_cache_size / 1024 << " KiB" << std::endl;
        }
    }
    fs::remove_all(kDir);
    fs::remove(kDir);
}
// This test case only check L2
TEST_CASE("Test_AiSAQ_GetVectorByIds", "[diskann]") {
    auto version = GenTestVersionList();
    for (const uint32_t dim : {kDim, kLargeDim}) {
        fs::remove_all(kDir);
        fs::remove(kDir);
        REQUIRE_NOTHROW(fs::create_directories(kL2IndexDir));

        auto base_gen = [&] {
            knowhere::Json json;
            json[knowhere::meta::RETRIEVE_FRIENDLY] = true;
            json["dim"] = dim;
            json["metric_type"] = knowhere::metric::L2;
            json["k"] = kK;
            return json;
        };

        auto build_gen = [&]() {
            knowhere::Json json = base_gen();
            json["index_prefix"] = kL2IndexPrefix;
            json["data_path"] = kRawDataPath;
            json["max_degree"] = 32;
            json["search_list_size"] = kK;
            json["pq_code_budget_gb"] = sizeof(float) * dim * kNumRows * 0.03125 / (1024 * 1024 * 1024);
            json["build_dram_budget_gb"] = 32.0;
            json["rearrange"] = false;
            return json;
        };

        auto query_ds = GenDataSet(kNumQueries, dim, 42);
        auto base_ds = GenDataSet(kNumRows, dim, 30);
        auto base_ptr = static_cast<const float*>(base_ds->GetTensor());
        WriteRawDataToDisk<float>(kRawDataPath, base_ptr, kNumRows, dim);

        std::shared_ptr<milvus::FileManager> file_manager = std::make_shared<milvus::LocalFileManager>();
        auto diskann_index_pack = knowhere::Pack(file_manager);

        knowhere::DataSetPtr ds_ptr = nullptr;
        auto diskann =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>("AISAQ", version, diskann_index_pack).value();
        auto build_json = build_gen().dump();
        knowhere::Json json = knowhere::Json::parse(build_json);
        diskann.Build(ds_ptr, json);
        knowhere::BinarySet binset;
        diskann.Serialize(binset);
        {
            std::vector<double> cache_sizes = {0};
            for (const auto cache_size : cache_sizes) {
                auto deserialize_gen = [&base_gen, cache = cache_size]() {
                    knowhere::Json json = base_gen();
                    json["index_prefix"] = kL2IndexPrefix;
                    json["search_cache_budget_gb"] = cache;
                    json["pq_cache_size"] = 1024;
                    json["pq_read_page_cache_size"] = 0;
                    return json;
                };
                knowhere::Json deserialize_json = knowhere::Json::parse(deserialize_gen().dump());
                auto index = knowhere::IndexFactory::Instance()
                                 .Create<knowhere::fp32>("AISAQ", version, diskann_index_pack)
                                 .value();
                auto ret = index.Deserialize(binset, deserialize_json);
                REQUIRE(ret == knowhere::Status::success);

                REQUIRE(diskann.HasRawData(knowhere::metric::L2) ==
                        knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData("AISAQ", version, json));

                std::vector<double> ids_sizes = {1, kNumRows * 0.2, kNumRows * 0.7, kNumRows};
                for (const auto ids_size : ids_sizes) {
                    LOG_KNOWHERE_DEBUG_ << "Testing dim = " << dim << ", cache_size = " << cache_size
                                        << ", ids_size = " << ids_size;
                    auto ids_ds = GenIdsDataSet(ids_size, ids_size);
                    auto results = index.GetVectorByIds(ids_ds);
                    REQUIRE(results.has_value());
                    auto xb = (float*)base_ds->GetTensor();
                    auto data = (float*)results.value()->GetTensor();
                    for (size_t i = 0; i < ids_size; ++i) {
                        auto id = ids_ds->GetIds()[i];
                        for (size_t j = 0; j < dim; ++j) {
                            REQUIRE(data[i * dim + j] == xb[id * dim + j]);
                        }
                    }
                }
            }
        }
    }
    fs::remove_all(kDir);
    fs::remove(kDir);
}

template <typename DataType>
inline void
base_AiSAQ_param_test() {
    std::string index_type = "AISAQ";
    fs::remove_all(kDir);
    fs::remove(kDir);
    REQUIRE_NOTHROW(fs::create_directory(kDir));
    REQUIRE_NOTHROW(fs::create_directory(kL2IndexDir));
    REQUIRE_NOTHROW(fs::create_directory(kIPIndexDir));
    REQUIRE_NOTHROW(fs::create_directory(kCOSINEIndexDir));

    auto metric_str = knowhere::metric::L2;
    auto version = GenTestVersionList();

    std::unordered_map<knowhere::MetricType, std::string> metric_dir_map = {
        {knowhere::metric::L2, kL2IndexPrefix},
        {knowhere::metric::IP, kIPIndexPrefix},
        {knowhere::metric::COSINE, kCOSINEIndexPrefix},
    };
    std::unordered_map<knowhere::MetricType, float> metric_range_ap_map = {
        {knowhere::metric::L2, kL2RangeAp},
        {knowhere::metric::IP, kIpRangeAp},
        {knowhere::metric::COSINE, kCosineRangeAp},
    };

    auto base_gen = [&metric_str]() {
        knowhere::Json json;
        json["dim"] = kDim;
        json["metric_type"] = metric_str;
        json["k"] = kK;
        if (metric_str == knowhere::metric::L2) {
            json["radius"] = CFG_FLOAT::value_type(200000);
            json["range_filter"] = CFG_FLOAT::value_type(0);
        } else if (metric_str == knowhere::metric::IP) {
            json["radius"] = CFG_FLOAT::value_type(350000);
            json["range_filter"] = std::numeric_limits<CFG_FLOAT::value_type>::max();
        } else {
            json["radius"] = 0.75f;
            json["range_filter"] = 1.0f;
        }
        return json;
    };

    auto build_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["data_path"] = kRawDataPath;
        json["max_degree"] = 64;
        json["search_list_size"] = 128;
        json["pq_code_budget_gb"] = sizeof(float) * kDim * kNumRows * 0.125 * 0.5 / (1024 * 1024 * 1024);
        json["search_cache_budget_gb"] = sizeof(float) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
        json["build_dram_budget_gb"] = 16.0;
        json["disk_pq_dims"] = 0;
        json["accelerate_build"] = false;
        return json;
    };

    auto deserialize_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["search_cache_budget_gb"] = sizeof(float) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
        json["warm_up"] = true;
        return json;
    };

    auto knn_search_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["search_list_size"] = defaultSearchListSize;
        json["beamwidth"] = 4;
        json["vectors_beamwidth"] = 4;
        return json;
    };

    auto knn_search_without_beamwidth_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["search_list_size"] = 36;
        json["vectors_beamwidth"] = 4;
        return json;
    };

    auto fp32_query_ds = GenDataSet(kNumQueries, kDim, 42);
    knowhere::DataSetPtr knn_gt_ptr = nullptr;
    knowhere::DataSetPtr range_search_gt_ptr = nullptr;
    auto fp32_base_ds = GenDataSet(kNumRows, kDim, 30);

    auto base_ds = knowhere::ConvertToDataTypeIfNeeded<DataType>(fp32_base_ds);
    auto query_ds = knowhere::ConvertToDataTypeIfNeeded<DataType>(fp32_query_ds);

    {
        auto base_ptr = static_cast<const DataType*>(base_ds->GetTensor());
        WriteRawDataToDisk<DataType>(kRawDataPath, base_ptr, kNumRows, kDim);

        // generate the gt of knn search and range search
        auto base_json = base_gen();

        auto result_knn = knowhere::BruteForce::Search<DataType>(base_ds, query_ds, base_json, nullptr);
        knn_gt_ptr = result_knn.value();
        auto result_range = knowhere::BruteForce::RangeSearch<DataType>(base_ds, query_ds, base_json, nullptr);
        range_search_gt_ptr = result_range.value();
    }

    SECTION("Test search and range search") {
        std::shared_ptr<milvus::FileManager> file_manager = std::make_shared<milvus::LocalFileManager>();
        auto diskann_index_pack = knowhere::Pack(file_manager);
        knowhere::Json deserialize_json = knowhere::Json::parse(deserialize_gen().dump());
        knowhere::BinarySet binset;
        auto build_json = build_gen().dump();
        knowhere::Json json = knowhere::Json::parse(build_json);
        LOG_KNOWHERE_DEBUG_ << "========== build_json =================";
        LOG_KNOWHERE_DEBUG_ << json.dump();
        LOG_KNOWHERE_DEBUG_ << "===========================";
        LOG_KNOWHERE_DEBUG_ << "========== deserialize_json =================";
        LOG_KNOWHERE_DEBUG_ << deserialize_json.dump();
        LOG_KNOWHERE_DEBUG_ << "===========================";
        knowhere::Status test_stat;
        knowhere::Json test_json;
        // build process
        {
            knowhere::DataSetPtr ds_ptr = GenDataSet(kNumRows, kDim, 30);
            auto diskann =
                knowhere::IndexFactory::Instance().Create<DataType>(index_type, version, diskann_index_pack).value();
            LOG_KNOWHERE_INFO_ << "Test invalid metric_type parameter";
            diskann.Dim();
            diskann.Size();
            diskann.Count();
            test_json = build_gen();
            test_json["metric_type"] = knowhere::metric::JACCARD;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::invalid_metric_type);
            // raw data path not exist
            LOG_KNOWHERE_INFO_ << "Test data path not exist";
            test_json = build_gen();
            test_json.erase("data_path");
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::invalid_param_in_json);
            test_json = build_gen();
            test_json["data_path"] = kL2IndexPrefix + ".temp";
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::disk_file_error);
            LOG_KNOWHERE_INFO_ << "Test pq_cache_size parameter value more than maximum";
            test_json = build_gen();
            test_json["pq_cache_size"] = diskann::defaults::MAX_PQ_CACHE_SIZE + 1;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test pq_cache_size parameter value less than minimum";
            test_json = build_gen();
            test_json["pq_cache_size"] = -1;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test num_entry_points parameter value more than maximum";
            test_json = build_gen();
            test_json["num_entry_points"] = diskann::defaults::MAX_NUM_ENTRY_POINTS + 1;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test num_entry_points parameter value less than minimum";
            test_json = build_gen();
            test_json["num_entry_points"] = -1;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test inline_pq parameter value less than minimum";
            test_json = build_gen();
            test_json["inline_pq"] = -2;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test disk_pq_dims parameter value less than minimum";
            test_json = build_gen();
            test_json["disk_pq_dims"] = -2;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::aisaq_error);
            LOG_KNOWHERE_INFO_ << "Test disk_pq_dims parameter value more than maximum";
            test_json = build_gen();
            test_json["disk_pq_dims"] = kDim + 2;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::aisaq_error);
            LOG_KNOWHERE_INFO_ << "Test inline_pq parameter value more than max_degree";
            test_json = build_gen();
            test_json["inline_pq"] = 68;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::aisaq_error);
            LOG_KNOWHERE_INFO_ << "Test max_degree parameter value more than maximum";
            test_json = build_gen();
            test_json["max_degree"] = diskann::defaults::MAX_GRAPH_DEGREE + 1;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::aisaq_error);
            test_json = build_gen();
            test_json["search_list_size"] = diskann::defaults::MAX_AISAQ_SEARCH_LIST_SIZE + 1;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::aisaq_error);
            test_json = build_gen();
            test_json["search_list_size"] = diskann::defaults::MAX_AISAQ_SEARCH_LIST_SIZE + 1;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::aisaq_error);

            test_stat = diskann.Train(ds_ptr, json);
            REQUIRE(test_stat == knowhere::Status::not_implemented);
            test_stat = diskann.Add(ds_ptr, json);
            REQUIRE(test_stat == knowhere::Status::not_implemented);
            test_stat = diskann.DeserializeFromFile("DeserializeFile", json);
            REQUIRE(test_stat == knowhere::Status::not_implemented);
            diskann.Build(ds_ptr, json);
            diskann.Serialize(binset);
            diskann.Dim();
            diskann.Size();
            diskann.Count();
            diskann.Type();
        }
        {
            // knn search
            auto diskann =
                knowhere::IndexFactory::Instance().Create<DataType>(index_type, version, diskann_index_pack).value();
            deserialize_json.erase("index_prefix");
            test_stat = diskann.Deserialize(binset, deserialize_json);
            REQUIRE(test_stat == knowhere::Status::invalid_param_in_json);
            test_json = knn_search_gen();
            auto search_stat = diskann.Search(query_ds, test_json, nullptr);
            REQUIRE(search_stat.error() == knowhere::Status::empty_index);
            deserialize_json["index_prefix"] = metric_dir_map[metric_str];
            deserialize_json["metric_type"] = knowhere::metric::JACCARD;
            test_stat = diskann.Deserialize(binset, deserialize_json);
            REQUIRE(test_stat == knowhere::Status::invalid_metric_type);
            deserialize_json["metric_type"] = knowhere::metric::L2;
            diskann.Deserialize(binset, deserialize_json);
            diskann.Deserialize(binset, deserialize_json);
            REQUIRE(diskann.HasRawData(metric_str) ==
                    knowhere::IndexStaticFaced<DataType>::HasRawData(index_type, version, json));

            LOG_KNOWHERE_INFO_ << "Test default beamwidth";
            test_json = knn_search_without_beamwidth_gen();
            test_json["vectors_beamwidth"] = 4;
            search_stat = diskann.Search(query_ds, test_json, nullptr);
            REQUIRE(search_stat.error() == knowhere::Status::aisaq_error);
            LOG_KNOWHERE_INFO_ << "Test vectors_beamwidth parameter value less than minimum";
            test_json = knn_search_gen();
            test_json["vectors_beamwidth"] = 0;
            search_stat = diskann.Search(query_ds, test_json, nullptr);
            REQUIRE(search_stat.error() == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test pq_read_page_cache_size parameter value less than minimum";
            test_json = knn_search_gen();
            test_json["pq_read_page_cache_size"] = -1;
            search_stat = diskann.Search(query_ds, test_json, nullptr);
            REQUIRE(search_stat.error() == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test pq_read_page_cache_size parameter value more than maximum";
            test_json = knn_search_gen();
            test_json["pq_read_page_cache_size"] = diskann::defaults::MAX_PQ_READ_PAGE_CACHE_SIZE + 1024;
            search_stat = diskann.Search(query_ds, test_json, nullptr);
            REQUIRE(search_stat.error() == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test beamwidth parameter value less than minimum";
            test_json = knn_search_gen();
            test_json["beamwidth"] = 0;
            search_stat = diskann.Search(query_ds, test_json, nullptr);
            REQUIRE(search_stat.error() == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test beamwidth parameter value more than maximum";
            test_json = knn_search_gen();
            test_json["beamwidth"] = diskann::defaults::MAX_AISAQ_BEAMWIDTH + 1;
            search_stat = diskann.Search(query_ds, test_json, nullptr);
            REQUIRE(search_stat.error() == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test beamwidth parameter value more than maximum "
                               << diskann::defaults::MAX_AISAQ_BEAMWIDTH;
            test_json = knn_search_gen();
            test_json["beamwidth"] = diskann::defaults::MAX_AISAQ_BEAMWIDTH + 1;
            search_stat = diskann.Search(query_ds, test_json, nullptr);
            REQUIRE(search_stat.error() == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test vectors_beamwidth parameter value more than maximum "
                               << diskann::defaults::MAX_AISAQ_VECTORS_BEAMWIDTH;
            test_json = knn_search_gen();
            test_json["vectors_beamwidth"] = diskann::defaults::MAX_AISAQ_VECTORS_BEAMWIDTH + 1;
            search_stat = diskann.Search(query_ds, test_json, nullptr);
            REQUIRE(search_stat.error() == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test feder parameter";
            test_json = knn_search_gen();
            test_json["trace_visit"] = true;
            search_stat = diskann.Search(query_ds, test_json, nullptr);
            auto one_query_ds = GenDataSet(1, kLargeDim, 42);
            auto test_query_ds = knowhere::ConvertToDataTypeIfNeeded<DataType>(one_query_ds);
            test_json = knn_search_gen();
            test_json["trace_visit"] = true;
            search_stat = diskann.Search(test_query_ds, test_json, nullptr);
            LOG_KNOWHERE_INFO_ << "Test invalid metric parameter for search operation";
            test_json = knn_search_gen();
            test_json["metric_type"] = knowhere::metric::JACCARD;
            search_stat = diskann.Search(query_ds, test_json, nullptr);
            REQUIRE(search_stat.error() == knowhere::Status::invalid_metric_type);
        }
    }
    fs::remove_all(kDir);
    fs::remove(kDir);
}

TEST_CASE("Test_AiSAQ_Params", "[diskann]") {
    base_AiSAQ_param_test<knowhere::fp32>();
}

int64_t
check_node_size(std::string metric_type, int64_t dim, int64_t pq_bytes, int64_t pq_cache_size,
                int64_t num_entry_points) {
    int64_t size = 0;
    if (metric_type == "COSINE")
        size += dim * 4;
    if (num_entry_points > 0)
        size += num_entry_points * pq_bytes;
    if (pq_cache_size > 0)
        size += pq_cache_size;
    return size;
}

template <typename DataType>
inline void
base_AiSAQ_search() {
    std::string index_type = "AISAQ";
    fs::remove_all(kDir);
    fs::remove(kDir);
    REQUIRE_NOTHROW(fs::create_directory(kDir));
    REQUIRE_NOTHROW(fs::create_directory(kL2IndexDir));
    REQUIRE_NOTHROW(fs::create_directory(kIPIndexDir));
    REQUIRE_NOTHROW(fs::create_directory(kCOSINEIndexDir));

    auto metric_str = GENERATE(as<std::string>{}, knowhere::metric::COSINE, knowhere::metric::IP, knowhere::metric::L2);
    auto version = GenTestVersionList();
    if constexpr (std::is_same_v<DataType, knowhere::int8>) {
        if (metric_str != knowhere::metric::L2) {
            check_int8_non_l2_rejected("AISAQ", metric_str, version);
            return;
        }
    }

    std::unordered_map<knowhere::MetricType, std::string> metric_dir_map = {
        {knowhere::metric::L2, kL2IndexPrefix},
        {knowhere::metric::IP, kIPIndexPrefix},
        {knowhere::metric::COSINE, kCOSINEIndexPrefix},
    };
    std::unordered_map<knowhere::MetricType, float> metric_range_ap_map = {
        {knowhere::metric::L2, kL2RangeAp},
        {knowhere::metric::IP, kIpRangeAp},
        {knowhere::metric::COSINE, kCosineRangeAp},
    };

    auto base_gen = [&metric_str]() {
        knowhere::Json json;
        json["dim"] = kLargeDim;
        json["metric_type"] = metric_str;
        json["k"] = kK;
        if (metric_str == knowhere::metric::L2) {
            json["radius"] = CFG_FLOAT::value_type(200000);
            json["range_filter"] = CFG_FLOAT::value_type(0);
        } else if (metric_str == knowhere::metric::IP) {
            json["radius"] = CFG_FLOAT::value_type(350000);
            json["range_filter"] = std::numeric_limits<CFG_FLOAT::value_type>::max();
        } else {
            json["radius"] = 0.75f;
            json["range_filter"] = 1.0f;
        }
        return json;
    };

    auto build_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["data_path"] = kRawDataPath;
        json["max_degree"] = 64;
        json["search_list_size"] = 128;
        json["pq_code_budget_gb"] = sizeof(float) * kLargeDim * kNumRows * 0.5 / (1024 * 1024 * 1024);
        json["search_cache_budget_gb"] = 0;
        json["disk_pq_dims"] = kLargeDim;
        json["build_dram_budget_gb"] = 16.0;
        return json;
    };

    auto deserialize_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["search_cache_budget_gb"] = 0;
        return json;
    };

    auto knn_search_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["beamwidth"] = 4;
        json["vectors_beamwidth"] = 1;
        return json;
    };

    auto fp32_query_ds = GenDataSet(kNumQueries, kLargeDim, 42);
    knowhere::DataSetPtr knn_gt_ptr = nullptr;
    knowhere::DataSetPtr range_search_gt_ptr = nullptr;
    auto fp32_base_ds = GenDataSet(kNumRows, kLargeDim, 30);

    auto base_ds = knowhere::ConvertToDataTypeIfNeeded<DataType>(fp32_base_ds);
    auto query_ds = knowhere::ConvertToDataTypeIfNeeded<DataType>(fp32_query_ds);

    {
        auto base_ptr = static_cast<const DataType*>(base_ds->GetTensor());
        WriteRawDataToDisk<DataType>(kRawDataPath, base_ptr, kNumRows, kLargeDim);

        // generate the gt of knn search and range search
        auto base_json = base_gen();

        auto result_knn = knowhere::BruteForce::Search<DataType>(base_ds, query_ds, base_json, nullptr);
        knn_gt_ptr = result_knn.value();
        auto result_range = knowhere::BruteForce::RangeSearch<DataType>(base_ds, query_ds, base_json, nullptr);
        range_search_gt_ptr = result_range.value();
    }
    const auto rearrange_list = {true, false};
    const auto inline_pq_list = {64, -1, 0};
    const auto pq_cache_size_list = {0, 4096};
    const auto num_entry_points_list = {0, 100};
    const auto bitset_percentages = {0.05f, 0.20f, 0.40f, 0.60f, 0.80f, 0.9f};
    const auto bitset_thresholds = {0.9f};
    const auto l_search_dict = {128};
    const auto pq_read_page_cache_size_list = {0, 1048576};
    SECTION("Test search and range search") {
        for (const bool rearrange : rearrange_list) {
            for (const int inline_pq : inline_pq_list) {
                for (const int pq_cache_size : pq_cache_size_list) {
                    for (const int num_entry_points : num_entry_points_list) {
                        std::shared_ptr<milvus::FileManager> file_manager =
                            std::make_shared<milvus::LocalFileManager>();
                        auto diskann_index_pack = knowhere::Pack(file_manager);
                        knowhere::Json deserialize_json = knowhere::Json::parse(deserialize_gen().dump());
                        knowhere::BinarySet binset;
                        auto build_json = build_gen().dump();
                        knowhere::Json json = knowhere::Json::parse(build_json);
                        json["rearrange"] = rearrange;
                        json["inline_pq"] = inline_pq;
                        json["pq_cache_size"] = pq_cache_size;
                        json["num_entry_points"] = num_entry_points;
                        deserialize_json["rearrange"] = rearrange;
                        deserialize_json["pq_cache_size"] = pq_cache_size;
                        deserialize_json["num_entry_points"] = num_entry_points;
                        LOG_KNOWHERE_DEBUG_ << "========== build_json =================";
                        LOG_KNOWHERE_DEBUG_ << json.dump();
                        LOG_KNOWHERE_DEBUG_ << "===========================";
                        LOG_KNOWHERE_DEBUG_ << "========== deserialize_json =================";
                        LOG_KNOWHERE_DEBUG_ << deserialize_json.dump();
                        LOG_KNOWHERE_DEBUG_ << "===========================";

                        // build process
                        knowhere::DataSetPtr ds_ptr = nullptr;
                        auto diskann = knowhere::IndexFactory::Instance()
                                           .Create<DataType>(index_type, version, diskann_index_pack)
                                           .value();

                        diskann.Build(ds_ptr, json);
                        diskann.Serialize(binset);
                        // knn search;
                        diskann.Deserialize(binset, deserialize_json);

                        REQUIRE(diskann.HasRawData(metric_str) ==
                                knowhere::IndexStaticFaced<DataType>::HasRawData(index_type, version, json));

                        auto knn_search_json = knn_search_gen().dump();
                        knowhere::Json knn_json = knowhere::Json::parse(knn_search_json);

                        // knn search with bitset
                        std::vector<std::function<std::vector<uint8_t>(size_t, size_t)>> gen_bitset_funcs = {
                            GenerateBitsetWithRandomTbitsSet};
                        for (const int pq_read_page_cache_size : pq_read_page_cache_size_list) {
                            for (const int l_search : l_search_dict) {
                                knn_json["search_list_size"] = l_search;
                                knn_json["pq_read_page_cache_size"] = pq_read_page_cache_size;
                                std::cout << " Test parameters: "
                                          << "metric type: " << metric_str << " rearrange: " << rearrange
                                          << " node cache size: " << deserialize_json["search_cache_budget_gb"] << " Gb"
                                          << " inline_pq: " << inline_pq << " pq_cache_size: " << pq_cache_size
                                          << " pq_read_page_cache_size: " << pq_read_page_cache_size
                                          << " num_entry_points: " << num_entry_points << " vectors_beamwidth: 4"
                                          << " search_list_size: " << l_search << std::endl;
                                for (const float threshold : bitset_thresholds) {
                                    knn_json["filter_threshold"] = threshold;
                                    for (const float percentage : bitset_percentages) {
                                        for (const auto& gen_func : gen_bitset_funcs) {
                                            auto bitset_data = gen_func(kNumRows, percentage * kNumRows);
                                            knowhere::BitsetView bitset(bitset_data.data(), kNumRows);
                                            auto results = diskann.Search(query_ds, knn_json, bitset);
                                            auto gt = knowhere::BruteForce::Search<DataType>(base_ds, query_ds,
                                                                                             knn_json, bitset);
                                            float recall = GetKNNRecall(*gt.value(), *results.value());
                                            std::cout << " Test the map is " << percentage * 100
                                                      << "% full -  Recall :" << recall * 100
                                                      << "%; threshold: " << threshold << " l_search: " << l_search
                                                      << std::endl;
                                            if (percentage == 0.98f) {
                                                REQUIRE(recall >= 0.9f);
                                            } else {
                                                REQUIRE(recall >= AiSAQKnnRecall);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        LOG_KNOWHERE_DEBUG_ << "========== Index clean =================";
                        fs::remove_all(kL2IndexDir);
                        REQUIRE_NOTHROW(fs::create_directory(kL2IndexDir));
                        fs::remove_all(kIPIndexDir);
                        REQUIRE_NOTHROW(fs::create_directory(kIPIndexDir));
                        fs::remove_all(kCOSINEIndexDir);
                        REQUIRE_NOTHROW(fs::create_directory(kCOSINEIndexDir));
                    }
                }
            }
        }
    }
    fs::remove_all(kDir);
    fs::remove(kDir);
}

TEST_CASE("Test_AiSAQ_IndexNode", "[diskann]") {
    base_AiSAQ_search<knowhere::fp32>();
}

TEST_CASE("Test_AiSAQ_IndexNode int8 (L2 only)", "[diskann]") {
    base_AiSAQ_search<knowhere::int8>();
}

template <typename DataType>
inline void
cached_node_AiSAQ_search() {
    std::string index_type = "AISAQ";
    fs::remove_all(kDir);
    fs::remove(kDir);
    REQUIRE_NOTHROW(fs::create_directory(kDir));
    REQUIRE_NOTHROW(fs::create_directory(kL2IndexDir));
    REQUIRE_NOTHROW(fs::create_directory(kIPIndexDir));
    REQUIRE_NOTHROW(fs::create_directory(kCOSINEIndexDir));

    auto metric_str = knowhere::metric::L2;
    auto version = GenTestVersionList();

    std::unordered_map<knowhere::MetricType, std::string> metric_dir_map = {
        {knowhere::metric::L2, kL2IndexPrefix},
        {knowhere::metric::IP, kIPIndexPrefix},
        {knowhere::metric::COSINE, kCOSINEIndexPrefix},
    };
    std::unordered_map<knowhere::MetricType, float> metric_range_ap_map = {
        {knowhere::metric::L2, kL2RangeAp},
        {knowhere::metric::IP, kIpRangeAp},
        {knowhere::metric::COSINE, kCosineRangeAp},
    };

    auto base_gen = [&metric_str]() {
        knowhere::Json json;
        json["dim"] = kLargeDim;
        json["metric_type"] = metric_str;
        json["k"] = kK;
        if (metric_str == knowhere::metric::L2) {
            json["radius"] = CFG_FLOAT::value_type(200000);
            json["range_filter"] = CFG_FLOAT::value_type(0);
        } else if (metric_str == knowhere::metric::IP) {
            json["radius"] = CFG_FLOAT::value_type(350000);
            json["range_filter"] = std::numeric_limits<CFG_FLOAT::value_type>::max();
        } else {
            json["radius"] = 0.75f;
            json["range_filter"] = 1.0f;
        }
        return json;
    };

    auto build_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["data_path"] = kRawDataPath;
        json["max_degree"] = 64;
        json["search_list_size"] = 128;
        json["pq_code_budget_gb"] = sizeof(float) * kLargeDim * kNumRows * 0.5 / (1024 * 1024 * 1024);
        json["search_cache_budget_gb"] = sizeof(float) * kLargeDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
        json["disk_pq_dims"] = kLargeDim;
        json["build_dram_budget_gb"] = 16.0;
        return json;
    };

    auto deserialize_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["use_bfs_cache"] = true;
        json["search_cache_budget_gb"] = sizeof(float) * kLargeDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
        return json;
    };

    auto knn_search_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["beamwidth"] = 8;
        json["vectors_beamwidth"] = 1;
        return json;
    };

    auto fp32_query_ds = GenDataSet(kNumQueries, kLargeDim, 42);
    knowhere::DataSetPtr knn_gt_ptr = nullptr;
    knowhere::DataSetPtr range_search_gt_ptr = nullptr;
    auto fp32_base_ds = GenDataSet(kNumRows, kLargeDim, 30);

    auto base_ds = knowhere::ConvertToDataTypeIfNeeded<DataType>(fp32_base_ds);
    auto query_ds = knowhere::ConvertToDataTypeIfNeeded<DataType>(fp32_query_ds);

    {
        auto base_ptr = static_cast<const DataType*>(base_ds->GetTensor());
        WriteRawDataToDisk<DataType>(kRawDataPath, base_ptr, kNumRows, kLargeDim);

        // generate the gt of knn search and range search
        auto base_json = base_gen();

        auto result_knn = knowhere::BruteForce::Search<DataType>(base_ds, query_ds, base_json, nullptr);
        knn_gt_ptr = result_knn.value();
        auto result_range = knowhere::BruteForce::RangeSearch<DataType>(base_ds, query_ds, base_json, nullptr);
        range_search_gt_ptr = result_range.value();
    }
    const auto rearrange_list = {false, true};
    const auto inline_pq_list = {64, 10, 0};
    const auto pq_cache_size_list = {0};
    const auto num_entry_points_list = {0};
    const auto bitset_percentages = {0.80f};
    const auto bitset_thresholds = {0.9f};
    const auto l_search_dict = {128};
    const auto pq_read_page_cache_size_list = {0};
    SECTION("Test search and range search") {
        for (const bool rearrange : rearrange_list) {
            for (const int inline_pq : inline_pq_list) {
                for (const int pq_cache_size : pq_cache_size_list) {
                    for (const int num_entry_points : num_entry_points_list) {
                        std::shared_ptr<milvus::FileManager> file_manager =
                            std::make_shared<milvus::LocalFileManager>();
                        auto diskann_index_pack = knowhere::Pack(file_manager);
                        knowhere::Json deserialize_json = knowhere::Json::parse(deserialize_gen().dump());
                        knowhere::BinarySet binset;
                        auto build_json = build_gen().dump();
                        knowhere::Json json = knowhere::Json::parse(build_json);
                        json["rearrange"] = rearrange;
                        json["inline_pq"] = inline_pq;
                        json["pq_cache_size"] = pq_cache_size;
                        json["num_entry_points"] = num_entry_points;
                        LOG_KNOWHERE_DEBUG_ << "========== build_json =================";
                        LOG_KNOWHERE_DEBUG_ << json.dump();
                        LOG_KNOWHERE_DEBUG_ << "===========================";
                        LOG_KNOWHERE_DEBUG_ << "========== deserialize_json =================";
                        LOG_KNOWHERE_DEBUG_ << deserialize_json.dump();
                        LOG_KNOWHERE_DEBUG_ << "===========================";

                        // build process
                        knowhere::DataSetPtr ds_ptr = nullptr;
                        auto diskann = knowhere::IndexFactory::Instance()
                                           .Create<DataType>(index_type, version, diskann_index_pack)
                                           .value();

                        diskann.Build(ds_ptr, json);
                        diskann.Serialize(binset);
                        // knn search;
                        if (rearrange)
                            deserialize_json["use_bfs_cache"] = true;
                        else
                            deserialize_json["use_bfs_cache"] = false;
                        diskann.Deserialize(binset, deserialize_json);
                        diskann.Size();
                        REQUIRE(diskann.HasRawData(metric_str) ==
                                knowhere::IndexStaticFaced<DataType>::HasRawData(index_type, version, json));

                        auto knn_search_json = knn_search_gen().dump();
                        knowhere::Json knn_json = knowhere::Json::parse(knn_search_json);

                        // knn search with bitset
                        std::vector<std::function<std::vector<uint8_t>(size_t, size_t)>> gen_bitset_funcs = {
                            GenerateBitsetWithRandomTbitsSet};
                        for (const int pq_read_page_cache_size : pq_read_page_cache_size_list) {
                            for (const int l_search : l_search_dict) {
                                knn_json["search_list_size"] = l_search;
                                knn_json["pq_read_page_cache_size"] = pq_read_page_cache_size;
                                std::cout << " Test parameters: "
                                          << "metric type: " << metric_str << " rearrange: " << rearrange
                                          << " node cache size: " << deserialize_json["search_cache_budget_gb"] << " Gb"
                                          << " inline_pq: " << inline_pq << " pq_cache_size: " << pq_cache_size
                                          << " pq_read_page_cache_size: " << pq_read_page_cache_size
                                          << " num_entry_points: " << num_entry_points << " vectors_beamwidth: 4"
                                          << " search_list_size: " << l_search << std::endl;
                                for (const float threshold : bitset_thresholds) {
                                    knn_json["filter_threshold"] = threshold;
                                    for (const float percentage : bitset_percentages) {
                                        for (const auto& gen_func : gen_bitset_funcs) {
                                            auto bitset_data = gen_func(kNumRows, percentage * kNumRows);
                                            knowhere::BitsetView bitset(bitset_data.data(), kNumRows);
                                            auto results = diskann.Search(query_ds, knn_json, bitset);
                                            auto gt = knowhere::BruteForce::Search<DataType>(base_ds, query_ds,
                                                                                             knn_json, bitset);
                                            float recall = GetKNNRecall(*gt.value(), *results.value());
                                            std::cout << " Test the map is " << percentage * 100
                                                      << "% full -  Recall :" << recall * 100
                                                      << "%; threshold: " << threshold << " l_search: " << l_search
                                                      << std::endl;
                                            if (percentage == 0.98f) {
                                                REQUIRE(recall >= 0.9f);
                                            } else {
                                                REQUIRE(recall >= AiSAQKnnRecall);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    LOG_KNOWHERE_DEBUG_ << "========== Index clean =================";
                    fs::remove_all(kL2IndexDir);
                    REQUIRE_NOTHROW(fs::create_directory(kL2IndexDir));
                    fs::remove_all(kIPIndexDir);
                    REQUIRE_NOTHROW(fs::create_directory(kIPIndexDir));
                    fs::remove_all(kCOSINEIndexDir);
                    REQUIRE_NOTHROW(fs::create_directory(kCOSINEIndexDir));
                }
            }
        }
    }
    fs::remove_all(kDir);
    fs::remove(kDir);
}

TEST_CASE("Test_AiSAQ_CachedNode", "[diskann]") {
    cached_node_AiSAQ_search<knowhere::fp32>();
}

TEST_CASE("Test DiskANN Search Cancellation", "[diskann][cancellation]") {
    fs::remove_all(kDir);
    fs::remove(kDir);
    REQUIRE_NOTHROW(fs::create_directory(kDir));
    REQUIRE_NOTHROW(fs::create_directory(kL2IndexDir));

    auto version = GenTestVersionList();
    auto index_type = GENERATE(as<std::string>{}, "DISKANN", "AISAQ");

    auto build_gen = [&index_type]() {
        knowhere::Json json;
        json["dim"] = kDim;
        json["metric_type"] = knowhere::metric::L2;
        json["k"] = kK;
        json["index_prefix"] = kL2IndexPrefix;
        json["data_path"] = kRawDataPath;
        json["max_degree"] = 32;
        json["search_list_size"] = 128;
        json["pq_code_budget_gb"] = sizeof(float) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
        json["search_cache_budget_gb"] = sizeof(float) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
        json["build_dram_budget_gb"] = 32.0;
        if (index_type == "AISAQ") {
            json["rearrange"] = true;
            json["inline_pq"] = 0;
            json["pq_cache_size"] = 0;
            json["num_entry_points"] = 100;
        }
        return json;
    };

    auto deserialize_gen = [&index_type]() {
        knowhere::Json json;
        json["dim"] = kDim;
        json["metric_type"] = knowhere::metric::L2;
        json["k"] = kK;
        json["index_prefix"] = kL2IndexPrefix;
        json["search_cache_budget_gb"] = sizeof(float) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
        if (index_type == "AISAQ") {
            json["pq_cache_size"] = 0;
        }
        return json;
    };

    auto search_gen = [&index_type]() {
        knowhere::Json json;
        json["dim"] = kDim;
        json["metric_type"] = knowhere::metric::L2;
        json["k"] = kK;
        json["index_prefix"] = kL2IndexPrefix;
        json["search_list_size"] = defaultSearchListSize;
        json["beamwidth"] = 8;
        if (index_type == "AISAQ") {
            json["vectors_beamwidth"] = 4;
        }
        return json;
    };

    // Prepare data and build index
    auto base_ds = GenDataSet(kNumRows, kDim, 30);
    auto query_ds = GenDataSet(kNumQueries, kDim, 42);
    auto base_ptr = static_cast<const float*>(base_ds->GetTensor());
    WriteRawDataToDisk<float>(kRawDataPath, base_ptr, kNumRows, kDim);

    std::shared_ptr<milvus::FileManager> file_manager = std::make_shared<milvus::LocalFileManager>();
    auto diskann_index_pack = knowhere::Pack(file_manager);
    knowhere::BinarySet binset;

    // Build index
    {
        knowhere::DataSetPtr ds_ptr = nullptr;
        auto diskann =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version, diskann_index_pack).value();
        diskann.Build(ds_ptr, build_gen());
        diskann.Serialize(binset);
    }

    SECTION("Test Search with cancellation from another thread") {
        auto diskann =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version, diskann_index_pack).value();
        diskann.Deserialize(binset, deserialize_gen());

        folly::CancellationSource cs;
        milvus::OpContext op_context(cs.getToken());

        std::atomic<bool> search_started{false};
        std::atomic<bool> search_finished{false};

        std::thread search_thread([&]() {
            search_started = true;
            auto results = diskann.Search(query_ds, search_gen(), nullptr, &op_context);
            search_finished = true;
            (void)results;
        });

        while (!search_started) {
            std::this_thread::yield();
        }

        cs.requestCancellation();
        search_thread.join();

        REQUIRE(search_finished);
    }

    SECTION("Test Search with pre-cancelled context should return error") {
        auto diskann =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version, diskann_index_pack).value();
        diskann.Deserialize(binset, deserialize_gen());

        folly::CancellationSource cs;
        milvus::OpContext op_context(cs.getToken());

        cs.requestCancellation();
        bool is_cancelled = op_context.cancellation_token.isCancellationRequested();
        REQUIRE(is_cancelled);

        auto results = diskann.Search(query_ds, search_gen(), nullptr, &op_context);
        REQUIRE(!results.has_value());
        // A cancellation the caller asked for is reported as such, not as a
        // DiskANN or AiSAQ engine failure. Cardinal still reports its own
        // inner error until the matching change lands there.
        REQUIRE((results.error() == knowhere::Status::cancelled ||
                 results.error() == knowhere::Status::cardinal_inner_error));
    }

    SECTION("Test Search without cancellation should succeed") {
        auto diskann =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version, diskann_index_pack).value();
        diskann.Deserialize(binset, deserialize_gen());

        // Search without OpContext should succeed
        auto results = diskann.Search(query_ds, search_gen(), nullptr);
        REQUIRE(results.has_value());

        // Search with non-cancelled OpContext should also succeed∏
        folly::CancellationSource cs;
        milvus::OpContext op_context(cs.getToken());
        auto results2 = diskann.Search(query_ds, search_gen(), nullptr, &op_context);
        REQUIRE(results2.has_value());
    }

    fs::remove_all(kDir);
    fs::remove(kDir);
}

template <typename DataType>
inline void
base_AiSAQ_big_maxdegree() {
    std::string index_type = "AISAQ";
    fs::remove_all(kDir);
    fs::remove(kDir);
    REQUIRE_NOTHROW(fs::create_directory(kDir));
    REQUIRE_NOTHROW(fs::create_directory(kL2IndexDir));
    REQUIRE_NOTHROW(fs::create_directory(kIPIndexDir));
    REQUIRE_NOTHROW(fs::create_directory(kCOSINEIndexDir));

    auto metric_str = knowhere::metric::L2;
    auto version = GenTestVersionList();

    std::unordered_map<knowhere::MetricType, std::string> metric_dir_map = {
        {knowhere::metric::L2, kL2IndexPrefix},
        {knowhere::metric::IP, kIPIndexPrefix},
        {knowhere::metric::COSINE, kCOSINEIndexPrefix},
    };
    std::unordered_map<knowhere::MetricType, float> metric_range_ap_map = {
        {knowhere::metric::L2, kL2RangeAp},
        {knowhere::metric::IP, kIpRangeAp},
        {knowhere::metric::COSINE, kCosineRangeAp},
    };
    auto base_gen = [&metric_str]() {
        knowhere::Json json;
        json["dim"] = kDim;
        json["metric_type"] = metric_str;
        json["k"] = kK;
        if (metric_str == knowhere::metric::L2) {
            json["radius"] = CFG_FLOAT::value_type(200000);
            json["range_filter"] = CFG_FLOAT::value_type(0);
        } else if (metric_str == knowhere::metric::IP) {
            json["radius"] = CFG_FLOAT::value_type(350000);
            json["range_filter"] = std::numeric_limits<CFG_FLOAT::value_type>::max();
        } else {
            json["radius"] = 0.75f;
            json["range_filter"] = 1.0f;
        }
        return json;
    };
    auto build_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["data_path"] = kRawDataPath;
        json["max_degree"] = kDim;
        json["search_list_size"] = 128;
        json["pq_code_budget_gb"] = sizeof(float) * kDim * kNumRows * 0.125 * 0.5 / (1024 * 1024 * 1024);
        json["search_cache_budget_gb"] = sizeof(float) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
        json["build_dram_budget_gb"] = 16.0;
        return json;
    };

    auto deserialize_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["search_cache_budget_gb"] = sizeof(float) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
        return json;
    };

    auto knn_search_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["search_list_size"] = 36;
        json["beamwidth"] = diskann::defaults::MAX_AISAQ_BEAMWIDTH;
        json["vectors_beamwidth"] = diskann::defaults::MAX_AISAQ_VECTORS_BEAMWIDTH;
        return json;
    };

    auto fp32_query_ds = GenDataSet(kNumQueries, kDim, 42);
    knowhere::DataSetPtr knn_gt_ptr = nullptr;
    knowhere::DataSetPtr range_search_gt_ptr = nullptr;
    auto fp32_base_ds = GenDataSet(kNumRows, kDim, 30);

    auto base_ds = knowhere::ConvertToDataTypeIfNeeded<DataType>(fp32_base_ds);
    auto query_ds = knowhere::ConvertToDataTypeIfNeeded<DataType>(fp32_query_ds);

    {
        auto base_ptr = static_cast<const DataType*>(base_ds->GetTensor());
        WriteRawDataToDisk<DataType>(kRawDataPath, base_ptr, kNumRows, kDim);

        // generate the gt of knn search and range search
        auto base_json = base_gen();

        auto result_knn = knowhere::BruteForce::Search<DataType>(base_ds, query_ds, base_json, nullptr);
        knn_gt_ptr = result_knn.value();
        auto result_range = knowhere::BruteForce::RangeSearch<DataType>(base_ds, query_ds, base_json, nullptr);
        range_search_gt_ptr = result_range.value();
    }

    SECTION("Test search and range search") {
        std::shared_ptr<milvus::FileManager> file_manager = std::make_shared<milvus::LocalFileManager>();
        auto diskann_index_pack = knowhere::Pack(file_manager);
        knowhere::Json deserialize_json = knowhere::Json::parse(deserialize_gen().dump());
        knowhere::BinarySet binset;
        auto build_json = build_gen().dump();
        knowhere::Json json = knowhere::Json::parse(build_json);
        LOG_KNOWHERE_DEBUG_ << "========== build_json =================";
        LOG_KNOWHERE_DEBUG_ << json.dump();
        LOG_KNOWHERE_DEBUG_ << "===========================";
        LOG_KNOWHERE_DEBUG_ << "========== deserialize_json =================";
        LOG_KNOWHERE_DEBUG_ << deserialize_json.dump();
        LOG_KNOWHERE_DEBUG_ << "===========================";
        knowhere::Status test_stat;
        knowhere::Json test_json;
        // build process
        {
            knowhere::DataSetPtr ds_ptr = nullptr;
            auto diskann =
                knowhere::IndexFactory::Instance().Create<DataType>(index_type, version, diskann_index_pack).value();
            LOG_KNOWHERE_INFO_ << "Test invalid metric_type parameter";
            test_json = build_gen();
            test_json["metric_type"] = knowhere::metric::JACCARD;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::invalid_metric_type);
            // raw data path not exist
            LOG_KNOWHERE_INFO_ << "Test data path not exist";
            test_json = build_gen();
            test_json["data_path"] = kL2IndexPrefix + ".temp";
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::disk_file_error);
            LOG_KNOWHERE_INFO_ << "Test pq_cache_size parameter value more than maximum";
            test_json = build_gen();
            test_json["pq_cache_size"] = diskann::defaults::MAX_PQ_CACHE_SIZE + 1;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test pq_cache_size parameter value less than minimum";
            test_json = build_gen();
            test_json["pq_cache_size"] = -1;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test num_entry_points parameter value more than maximum";
            test_json = build_gen();
            test_json["num_entry_points"] = diskann::defaults::MAX_NUM_ENTRY_POINTS + 1;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test num_entry_points parameter value less than minimum";
            test_json = build_gen();
            test_json["num_entry_points"] = -1;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test inline_pq parameter value less than minimum";
            test_json = build_gen();
            test_json["inline_pq"] = -2;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test disk_pq_dims parameter value less than minimum";
            test_json = build_gen();
            test_json["disk_pq_dims"] = -2;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::aisaq_error);
            LOG_KNOWHERE_INFO_ << "Test disk_pq_dims parameter value more than maximum";
            test_json = build_gen();
            test_json["disk_pq_dims"] = kDim + 2;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::aisaq_error);
            LOG_KNOWHERE_INFO_ << "Test inline_pq parameter value more than max_degree";
            test_json = build_gen();
            test_json["inline_pq"] = kDim + 1;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::aisaq_error);
            LOG_KNOWHERE_INFO_ << "Test max_degree parameter value more than maximum";
            test_json = build_gen();
            test_json["max_degree"] = diskann::defaults::MAX_GRAPH_DEGREE + 1;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::aisaq_error);

            diskann.Build(ds_ptr, json);
            diskann.Serialize(binset);
        }
        {
            // knn search
            auto diskann =
                knowhere::IndexFactory::Instance().Create<DataType>(index_type, version, diskann_index_pack).value();
            diskann.Deserialize(binset, deserialize_json);

            REQUIRE(diskann.HasRawData(metric_str) ==
                    knowhere::IndexStaticFaced<DataType>::HasRawData(index_type, version, json));

            LOG_KNOWHERE_INFO_ << "Test vectors_beamwidth parameter value less than minimum";
            test_json = knn_search_gen();
            test_json["vectors_beamwidth"] = 0;
            auto search_stat = diskann.Search(query_ds, test_json, nullptr);
            REQUIRE(search_stat.error() == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test pq_read_page_cache_size parameter value less than minimum";
            test_json = knn_search_gen();
            test_json["pq_read_page_cache_size"] = -1;
            search_stat = diskann.Search(query_ds, test_json, nullptr);
            REQUIRE(search_stat.error() == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test pq_read_page_cache_size parameter value more than maximum";
            test_json = knn_search_gen();
            test_json["pq_read_page_cache_size"] = diskann::defaults::MAX_PQ_READ_PAGE_CACHE_SIZE + 1024;
            search_stat = diskann.Search(query_ds, test_json, nullptr);
            REQUIRE(search_stat.error() == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test beamwidth parameter value less than minimum";
            test_json = knn_search_gen();
            test_json["beamwidth"] = 0;
            search_stat = diskann.Search(query_ds, test_json, nullptr);
            REQUIRE(search_stat.error() == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test beamwidth parameter value more than maximum";
            test_json = knn_search_gen();
            test_json["beamwidth"] = diskann::defaults::MAX_AISAQ_BEAMWIDTH + 1;
            search_stat = diskann.Search(query_ds, test_json, nullptr);
            REQUIRE(search_stat.error() == knowhere::Status::out_of_range_in_json);
            for (uint32_t beamwidth = diskann::defaults::MAX_AISAQ_BEAMWIDTH;
                 beamwidth >= diskann::defaults::MAX_AISAQ_VECTORS_BEAMWIDTH; beamwidth /= 2) {
                for (uint32_t vectors_beamwidth = diskann::defaults::MAX_AISAQ_VECTORS_BEAMWIDTH; vectors_beamwidth > 0;
                     vectors_beamwidth /= 2) {
                    test_json = knn_search_gen();
                    test_json["beamwidth"] = beamwidth;
                    test_json["vectors_beamwidth"] = vectors_beamwidth;
                    search_stat = diskann.Search(query_ds, test_json, nullptr);
                    REQUIRE(search_stat.error() == knowhere::Status::success);
                }
            }
        }
    }
    fs::remove_all(kDir);
    fs::remove(kDir);
}

TEST_CASE("Test_AiSAQ_Big_Maxdegree", "[diskann]") {
    base_AiSAQ_big_maxdegree<knowhere::fp32>();
}

// Verifies that a 4096-dim fp32 vector (16384 bytes == MAX_VECTOR_SIZE) can be
// built and searched end-to-end for both DISKANN and AISAQ. Before raising
// MAX_VECTOR_SIZE to 16 KB this was rejected at load with
// "exceeds max supported vector length".
TEST_CASE("Test DiskANN/AiSAQ 4K-dim fp32", "[diskann]") {
    // Static guard: the test only makes sense while 4K fp32 fits the budget.
    static_assert(k4kDim * sizeof(knowhere::fp32) == diskann::defaults::MAX_VECTOR_SIZE,
                  "k4kDim fp32 must exactly match MAX_VECTOR_SIZE");

    auto index_type = GENERATE(as<std::string>{}, "DISKANN", "AISAQ");

    fs::remove_all(kDir);
    fs::remove(kDir);
    REQUIRE_NOTHROW(fs::create_directory(kDir));
    REQUIRE_NOTHROW(fs::create_directory(kL2IndexDir));

    constexpr uint32_t kRowsTest = 2000;
    auto version = GenTestVersionList();

    auto base_gen = [&]() {
        knowhere::Json json;
        json["dim"] = k4kDim;
        json["metric_type"] = knowhere::metric::L2;
        json["k"] = kK;
        return json;
    };

    auto build_gen = [&]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = kL2IndexPrefix;
        json["data_path"] = kRawDataPath;
        json["max_degree"] = 32;
        json["search_list_size"] = 128;
        json["pq_code_budget_gb"] = sizeof(float) * k4kDim * kRowsTest * 0.125 / (1024 * 1024 * 1024);
        json["search_cache_budget_gb"] = 0;
        json["build_dram_budget_gb"] = 32.0;
        if (index_type == "AISAQ") {
            json["rearrange"] = true;
            json["inline_pq"] = 0;
            json["pq_cache_size"] = 0;
        }
        return json;
    };

    auto deserialize_gen = [&]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = kL2IndexPrefix;
        json["search_cache_budget_gb"] = 0;
        if (index_type == "AISAQ") {
            json["pq_cache_size"] = 0;
        }
        return json;
    };

    auto knn_search_gen = [&]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = kL2IndexPrefix;
        json["search_list_size"] = 128;
        json["beamwidth"] = 8;
        if (index_type == "AISAQ") {
            json["vectors_beamwidth"] = 4;
        }
        return json;
    };

    auto base_ds = GenDataSet(kRowsTest, k4kDim, 30);
    auto query_ds = GenDataSet(kNumQueries, k4kDim, 42);
    auto base_ptr = static_cast<const float*>(base_ds->GetTensor());
    WriteRawDataToDisk<float>(kRawDataPath, base_ptr, kRowsTest, k4kDim);

    auto base_json = base_gen();
    auto knn_gt_ptr = knowhere::BruteForce::Search<knowhere::fp32>(base_ds, query_ds, base_json, nullptr).value();

    std::shared_ptr<milvus::FileManager> file_manager = std::make_shared<milvus::LocalFileManager>();
    auto diskann_index_pack = knowhere::Pack(file_manager);
    knowhere::BinarySet binset;

    // build
    {
        knowhere::DataSetPtr ds_ptr = nullptr;
        auto diskann =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version, diskann_index_pack).value();
        auto build_json = knowhere::Json::parse(build_gen().dump());
        REQUIRE(diskann.Build(ds_ptr, build_json) == knowhere::Status::success);
        REQUIRE(diskann.Serialize(binset) == knowhere::Status::success);
    }

    // knn search
    {
        auto diskann =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version, diskann_index_pack).value();
        auto deser_json = knowhere::Json::parse(deserialize_gen().dump());
        REQUIRE(diskann.Deserialize(binset, deser_json) == knowhere::Status::success);
        REQUIRE(diskann.Dim() == static_cast<int64_t>(k4kDim));

        auto knn_json = knowhere::Json::parse(knn_search_gen().dump());
        auto res = diskann.Search(query_ds, knn_json, nullptr);
        REQUIRE(res.has_value());
        auto knn_recall = GetKNNRecall(*knn_gt_ptr, *res.value());
        CAPTURE(index_type, knn_recall);
        // DISKANN keeps full-precision vectors on disk and is expected to reach
        // high recall. AISAQ searches purely on PQ-compressed vectors, so its
        // recall is lower by design; use a correspondingly relaxed bound. The
        // point of this case is to prove the 4K-dim path works end-to-end, not
        // to benchmark PQ quality. DISKANN uses 0.8 rather than kKnnRecall: PQ is capped at
        // MAX_PQ_CHUNKS (512) at 4K dims, and measured recall varies between 0.85 and 0.96 across runs.
        const float recall_floor = (index_type == "AISAQ") ? 0.7f : 0.8f;
        REQUIRE(knn_recall > recall_floor);
    }

    fs::remove_all(kDir);
    fs::remove(kDir);
}

// Data type x metric recall matrix for DISKANN and AISAQ.
// Unlike the AiSAQ search tests above (which only require recall >= 0.01), this uses a real recall floor so that
// rerank bugs are caught. In particular, AISAQ + FLOAT16/BFLOAT16 + IP used to read the neighbour ids that follow
// the coordinates on disk as extra coordinates (data_dim = dim + 1 != aligned_dim), which dropped recall to ~0.1.
// Builds index_type over kRowsTest x kDimTest random vectors and returns knn recall@kK.
template <typename DataType>
inline float
build_and_get_recall(const std::string& index_type, const std::string& metric_str, int32_t version,
                     const uint32_t kRowsTest, const uint32_t kDimTest) {
    fs::remove_all(kDir);
    REQUIRE_NOTHROW(fs::create_directories(kL2IndexDir));
    REQUIRE_NOTHROW(fs::create_directories(kIPIndexDir));
    REQUIRE_NOTHROW(fs::create_directories(kCOSINEIndexDir));
    const std::string prefix = metric_str == knowhere::metric::L2   ? kL2IndexPrefix
                               : metric_str == knowhere::metric::IP ? kIPIndexPrefix
                                                                    : kCOSINEIndexPrefix;

    auto base_gen = [&]() {
        knowhere::Json json;
        json["dim"] = kDimTest;
        json["metric_type"] = metric_str;
        json["k"] = kK;
        return json;
    };
    auto build_gen = [&]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = prefix;
        json["data_path"] = kRawDataPath;
        json["max_degree"] = 64;
        json["search_list_size"] = 128;
        json["pq_code_budget_gb"] = sizeof(float) * kDimTest * kRowsTest * 0.5 / (1024 * 1024 * 1024);
        json["search_cache_budget_gb"] = 0;
        json["build_dram_budget_gb"] = 16.0;
        if (index_type == "AISAQ") {
            // disk_pq_dims = 0 (default): keep full-precision vectors on disk so the search reranks with
            // dist_cmp over T, which is the path affected by milvus#55279.
            json["disk_pq_dims"] = 0;
            json["rearrange"] = false;
            json["inline_pq"] = 0;
            json["pq_cache_size"] = 0;
        }
        return json;
    };
    auto deserialize_gen = [&]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = prefix;
        json["search_cache_budget_gb"] = 0;
        if (index_type == "AISAQ") {
            json["pq_cache_size"] = 0;
        }
        return json;
    };
    auto search_gen = [&]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = prefix;
        json["search_list_size"] = 128;
        json["beamwidth"] = 4;
        if (index_type == "AISAQ") {
            json["vectors_beamwidth"] = 1;
        }
        return json;
    };

    // cuVS fp16 Vamana (GPU, L2) sums distances in half; keep them below 65504.
    const float max_val =
        std::is_same_v<DataType, knowhere::fp16> && metric_str == knowhere::metric::L2 ? 12.5f : 100.0f;
    auto base_ds = knowhere::ConvertToDataTypeIfNeeded<DataType>(GenDataSet(kRowsTest, kDimTest, 30, max_val));
    auto query_ds = knowhere::ConvertToDataTypeIfNeeded<DataType>(GenDataSet(kNumQueries, kDimTest, 42, max_val));
    WriteRawDataToDisk<DataType>(kRawDataPath, static_cast<const DataType*>(base_ds->GetTensor()), kRowsTest, kDimTest);
    auto gt_json = base_gen();
    auto knn_gt = knowhere::BruteForce::Search<DataType>(base_ds, query_ds, gt_json, nullptr).value();

    std::shared_ptr<milvus::FileManager> file_manager = std::make_shared<milvus::LocalFileManager>();
    auto pack = knowhere::Pack(file_manager);
    knowhere::BinarySet binset;
    float recall = 0.0f;
    {
        knowhere::DataSetPtr ds_ptr = nullptr;
        auto index = knowhere::IndexFactory::Instance().Create<DataType>(index_type, version, pack).value();
        auto build_json = knowhere::Json::parse(build_gen().dump());
        REQUIRE(index.Build(ds_ptr, build_json) == knowhere::Status::success);
        REQUIRE(index.Serialize(binset) == knowhere::Status::success);
    }
    {
        auto index = knowhere::IndexFactory::Instance().Create<DataType>(index_type, version, pack).value();
        auto deser_json = knowhere::Json::parse(deserialize_gen().dump());
        REQUIRE(index.Deserialize(binset, deser_json) == knowhere::Status::success);
        auto search_json = knowhere::Json::parse(search_gen().dump());
        auto res = index.Search(query_ds, search_json, nullptr);
        REQUIRE(res.has_value());
        recall = GetKNNRecall(*knn_gt, *res.value());
    }
    fs::remove_all(kDir);
    return recall;
}

template <typename DataType>
inline void
type_metric_recall_matrix() {
    auto index_type = GENERATE(as<std::string>{}, "DISKANN", "AISAQ");
    auto metric_str = GENERATE(as<std::string>{}, knowhere::metric::L2, knowhere::metric::IP, knowhere::metric::COSINE);
    auto version = GenTestVersionList();
    CAPTURE(index_type, metric_str);

    if constexpr (std::is_same_v<DataType, knowhere::int8>) {
        if (metric_str != knowhere::metric::L2) {
            check_int8_non_l2_rejected(index_type, metric_str, version);
            return;
        }
    }
    const float recall = build_and_get_recall<DataType>(index_type, metric_str, version, 2000, kLargeDim);
    CAPTURE(recall);
    REQUIRE(recall >= 0.8f);
}

TEST_CASE("Test DiskANN/AiSAQ recall matrix fp32", "[diskann][type_matrix]") {
    type_metric_recall_matrix<knowhere::fp32>();
}

TEST_CASE("Test DiskANN/AiSAQ recall matrix fp16", "[diskann][type_matrix]") {
    type_metric_recall_matrix<knowhere::fp16>();
}

TEST_CASE("Test DiskANN/AiSAQ recall matrix bf16", "[diskann][type_matrix]") {
    type_metric_recall_matrix<knowhere::bf16>();
}

TEST_CASE("Test DiskANN/AiSAQ recall matrix int8 (L2 only)", "[diskann][type_matrix]") {
    type_metric_recall_matrix<knowhere::int8>();
}

// Regression test for milvus-io/milvus#55279. AISAQ + FLOAT16/BFLOAT16 + IP used to rerank over aligned_dim values
// read straight from the sector buffer. With IP, data_dim = dim + 1 != aligned_dim, so the tail of every rerank
// distance read the neighbour count and ids as T. Neighbour ids only decode to non-negligible fp16/bf16 values
// once they are large (>= ~0x3000), hence the row count.
TEST_CASE("Test AiSAQ fp16/bf16 IP rerank does not read neighbour ids (milvus#55279)", "[diskann][type_matrix]") {
    constexpr uint32_t kRows = 20000;
    constexpr uint32_t kDimReg = 128;  // IP: data_dim = 129, aligned_dim = 136
    auto version = GenTestVersionList();
    auto dtype = GENERATE(as<std::string>{}, "fp16", "bf16");
    CAPTURE(dtype);
    const float recall =
        dtype == "fp16" ? build_and_get_recall<knowhere::fp16>("AISAQ", knowhere::metric::IP, version, kRows, kDimReg)
                        : build_and_get_recall<knowhere::bf16>("AISAQ", knowhere::metric::IP, version, kRows, kDimReg);
    CAPTURE(recall);
    // Measured on this seeded data: 1.0 with the fix, 0.88 without it (both fp16 and bf16).
    REQUIRE(recall >= 0.95f);
}
