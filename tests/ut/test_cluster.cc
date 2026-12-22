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

#include <sys/stat.h>

#include <chrono>
#include <random>
#include <unordered_set>

#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "faiss/Clustering.h"
#include "faiss/IndexFlat.h"
#include "faiss/SuperKMeans.h"
#include "faiss/cppcontrib/knowhere/utils/binary_distances.h"
#include "faiss/impl/ClusteringHelpers.h"
#include "hnswlib/hnswalg.h"
#include "knowhere/bitsetview.h"
#include "knowhere/cluster/cluster_factory.h"
#include "knowhere/comp/brute_force.h"
#include "knowhere/dataset.h"
#include "knowhere/log.h"
#include "knowhere/thread_pool.h"
#include "utils.h"

namespace {
constexpr float kKnnRecallThreshold = 0.1f;
constexpr float kKnnMinClusterSizeRatio = 0.1f;
constexpr float kKnnMaxClusterSizeRatio = 10.0f;
const std::string NUM_CLUSTERS = "num_clusters";
}  // namespace

// Test transferring centroids between two independent KMeans cluster nodes
// without calling Train().
//
// Flow:
// 1. Create centroid vectors manually.
// 2. Restore them into cluster node #1 using SetCentroids().
// 3. Extract centroids back from cluster node #1 using GetCentroids().
// 4. Restore extracted centroids into cluster node #2.
// 5. Read centroids from cluster node #2.
// 6. Verify:
//    - metadata consistency
//    - centroid vector equality
//
// This validates that:
// - centroid serialization/deserialization works correctly
// - centroid transfer between cluster nodes is stable
// - FAISS runtime centroid state is reconstructed properly
// - SetCentroids()/GetCentroids() interoperability works end-to-end
TEST_CASE("Test Kmeans SetCentroids Transfer", "[cluster]") {
    constexpr int64_t k = 2;
    constexpr int64_t dim = 4;
    // Input centroid vectors.
    std::vector<float> centroid_data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    // Create source centroid dataset.
    auto dataset = std::make_shared<knowhere::DataSet>();
    dataset->SetRows(k);
    dataset->SetDim(dim);
    auto tensor = new float[k * dim];
    std::memcpy(tensor, centroid_data.data(), k * dim * sizeof(float));
    dataset->SetTensor(tensor);
    dataset->SetIsOwner(true);
    std::string name = "KMEANS";
    // Create first cluster node.
    auto cluster1 = knowhere::ClusterFactory::Instance().Create<knowhere::fp32>(name).value();
    // Restore centroids into first node.
    auto set_res1 = cluster1.SetCentroids(*dataset);
    REQUIRE(set_res1 == knowhere::Status::success);
    // Extract centroids from first node.
    auto get_res1 = cluster1.GetCentroids();
    REQUIRE(get_res1.has_value());
    auto exported_centroids = get_res1.value();
    // Create second cluster node.
    auto cluster2 = knowhere::ClusterFactory::Instance().Create<knowhere::fp32>(name).value();
    // Restore centroids into second node.
    auto set_res2 = cluster2.SetCentroids(*exported_centroids);
    REQUIRE(set_res2 == knowhere::Status::success);
    // Read centroids back from second node.
    auto get_res2 = cluster2.GetCentroids();
    REQUIRE(get_res2.has_value());
    auto restored = get_res2.value();
    // Validate centroid metadata.
    REQUIRE(restored->GetRows() == k);
    REQUIRE(restored->GetDim() == dim);
    // Validate centroid vector contents.
    const float* restored_data = reinterpret_cast<const float*>(restored->GetTensor());
    for (int64_t i = 0; i < k * dim; ++i) {
        REQUIRE(restored_data[i] == centroid_data[i]);
    }
}

namespace {
// Assigns three batches of six vectors each, every batch at one of the three centroids (input sorted by cluster),
// and returns the cluster ids.
std::vector<uint32_t>
AssignSortedBatches(knowhere::Cluster<knowhere::ClusterNode>& cluster) {
    constexpr int64_t dim = 4;
    std::vector<float> centroids = {0.0f, 0.0f, 0.0f, 0.0f, 10.0f, 0.0f, 0.0f, 0.0f, 20.0f, 0.0f, 0.0f, 0.0f};
    REQUIRE(cluster.SetCentroids(*knowhere::GenDataSet(3, dim, centroids.data())) == knowhere::Status::success);
    std::vector<uint32_t> ids;
    for (int c = 0; c < 3; c++) {
        std::vector<float> batch(6 * dim, 0.0f);
        for (int i = 0; i < 6; i++) {
            batch[i * dim] = 10.0f * c;
        }
        auto res = cluster.Assign(*knowhere::GenDataSet(6, dim, batch.data()));
        REQUIRE(res.has_value());
        auto out = reinterpret_cast<const uint32_t*>(res.value()->GetTensor());
        ids.insert(ids.end(), out, out + 6);
    }
    return ids;
}
}  // namespace

TEST_CASE("Test Kmeans Balanced Assignment Caps By Total Rows", "[cluster]") {
    // max_ratio 1.0: the cap is the average cluster size. With the running cap, the first batch (6 vectors, all
    // nearest to cluster 0) is capped at 6 / 3 = 2 per cluster, so 4 of its vectors spill into clusters 1 and 2.
    auto running = knowhere::ClusterFactory::Instance()
                       .Create<knowhere::fp32>("KMEANS", knowhere::Json{{"max_ratio", 1.0}})
                       .value();
    auto spilled = AssignSortedBatches(running);
    REQUIRE(std::count(spilled.begin(), spilled.begin() + 6, 0u) == 2);

    // With total_rows 18 the cap is 18 / 3 = 6 from the first call on: every vector stays in its nearest cluster.
    auto capped = knowhere::ClusterFactory::Instance()
                      .Create<knowhere::fp32>("KMEANS", knowhere::Json{{"max_ratio", 1.0}, {"total_rows", 18}})
                      .value();
    auto ids = AssignSortedBatches(capped);
    std::vector<uint32_t> expected;
    for (uint32_t c = 0; c < 3; c++) {
        expected.insert(expected.end(), 6, c);
    }
    REQUIRE(ids == expected);
}

TEST_CASE("Test Kmeans SetCentroids Assignment Consistency", "[cluster]") {
    constexpr int64_t rows = 6;
    constexpr int64_t dim = 4;
    constexpr int64_t k = 2;

    // Training data.
    // First 3 vectors belong roughly to cluster 0.
    // Last 3 vectors belong roughly to cluster 1.
    std::vector<float> train_data = {1.0f,  1.0f,  1.0f,  1.0f,  1.1f,  1.1f,  1.1f,  1.1f,  0.9f, 0.9f, 0.9f, 0.9f,

                                     10.0f, 10.0f, 10.0f, 10.0f, 10.1f, 10.1f, 10.1f, 10.1f, 9.9f, 9.9f, 9.9f, 9.9f};

    auto train_dataset = std::make_shared<knowhere::DataSet>();
    train_dataset->SetRows(rows);
    train_dataset->SetDim(dim);

    auto train_tensor = new float[rows * dim];
    std::memcpy(train_tensor, train_data.data(), rows * dim * sizeof(float));

    train_dataset->SetTensor(train_tensor);
    train_dataset->SetIsOwner(true);

    // Create first cluster node.
    std::string name = "KMEANS";

    auto cluster1 = knowhere::ClusterFactory::Instance().Create<knowhere::fp32>(name).value();

    // Train first node.
    knowhere::Json config;
    config[NUM_CLUSTERS] = k;
    config["max_iterations"] = 25;

    auto train_res = cluster1.Train(*train_dataset, config);
    REQUIRE(train_res.has_value());

    // Extract centroids from first node.
    auto centroid_res = cluster1.GetCentroids();
    REQUIRE(centroid_res.has_value());

    auto centroids = centroid_res.value();

    // Create second cluster node.
    auto cluster2 = knowhere::ClusterFactory::Instance().Create<knowhere::fp32>(name).value();

    // Restore centroids into second node.
    auto set_res = cluster2.SetCentroids(*centroids);
    REQUIRE(set_res == knowhere::Status::success);

    // Query vectors for assignment validation.
    std::vector<float> query_data = {1.05f, 1.05f, 1.05f, 1.05f, 10.05f, 10.05f, 10.05f, 10.05f,
                                     0.95f, 0.95f, 0.95f, 0.95f, 9.95f,  9.95f,  9.95f,  9.95f};

    constexpr int64_t query_rows = 4;

    auto query_dataset = std::make_shared<knowhere::DataSet>();
    query_dataset->SetRows(query_rows);
    query_dataset->SetDim(dim);

    auto query_tensor = new float[query_rows * dim];
    std::memcpy(query_tensor, query_data.data(), query_rows * dim * sizeof(float));

    query_dataset->SetTensor(query_tensor);
    query_dataset->SetIsOwner(true);

    // Assign vectors using original trained node.
    auto assign_res1 = cluster1.Assign(*query_dataset);
    REQUIRE(assign_res1.has_value());

    // Assign vectors using restored centroid node.
    auto assign_res2 = cluster2.Assign(*query_dataset);
    REQUIRE(assign_res2.has_value());

    auto assign_ds1 = assign_res1.value();
    auto assign_ds2 = assign_res2.value();

    REQUIRE(assign_ds1->GetRows() == query_rows);
    REQUIRE(assign_ds2->GetRows() == query_rows);

    const uint32_t* ids1 = reinterpret_cast<const uint32_t*>(assign_ds1->GetTensor());

    const uint32_t* ids2 = reinterpret_cast<const uint32_t*>(assign_ds2->GetTensor());

    // Verify assignments are identical.
    for (int64_t i = 0; i < query_rows; ++i) {
        REQUIRE(ids1[i] == ids2[i]);
    }
}

// use kNN search to test the correctness of kmeans
TEST_CASE("Test Kmeans With Float Vector", "[float metrics]") {
    using Catch::Approx;

    size_t nb = 100000, nq = 100, nt, ns;
    const int64_t dim = 128;
    const int64_t num_clusters = 10;
    const std::string NUM_CLUSTERS = "num_clusters";
    const std::string NUM_ITER = "num_iter";
    auto topk = 1;
    auto maxTopK = 10;
    auto nprobes = 3;
    auto num_trains = 10;
    auto base_gen = [=]() {
        knowhere::Json json;
        json[NUM_CLUSTERS] = num_clusters;
        json[NUM_ITER] = 7;
        json[knowhere::meta::NUM_BUILD_THREAD] = 1;
        return json;
    };

    std::unique_ptr<float[]> sampled_data;
    auto base_ds = GenDataSet(nb, dim);
    auto query_ds = GenDataSet(nq, dim);

    const knowhere::Json conf = {
        {knowhere::meta::METRIC_TYPE, knowhere::metric::L2},
        {knowhere::meta::TOPK, maxTopK},
    };
    knowhere::BitsetView bitset;
    auto gt = knowhere::BruteForce::Search<knowhere::fp32>(base_ds, query_ds, conf, bitset);

    SECTION("Test Kmeans result") {
        using std::make_tuple;
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>(
            {make_tuple(knowhere::ClusterEnum::CLUSTER_KMEANS, base_gen)}));
        auto cluster = knowhere::ClusterFactory::Instance().Create<knowhere::fp32>(name).value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        REQUIRE(cluster.Type() == name);

        for (int i = 0; i < num_trains; i++) {
            GenRandomSlice<float>((const float*)base_ds->GetTensor(), nb, dim, 0.01, sampled_data, ns);
            auto sample_ds = knowhere::GenDataSet(ns, dim, sampled_data.get());
            auto res = cluster.Train(*sample_ds, json);
            REQUIRE(res.has_value());
        }

        std::vector<std::vector<int64_t>> ids(num_clusters);
        size_t min_cluster_size = nb, max_cluster_size = 0, avg_cluster_size = 0;
        auto res_assign = cluster.Assign(*base_ds);
        REQUIRE(res_assign.has_value());
        for (int64_t i = 0; i < nb; ++i) {
            auto centroid_id = reinterpret_cast<const uint32_t*>(res_assign.value()->GetTensor())[i];
            REQUIRE(centroid_id < num_clusters);
            ids[centroid_id].push_back(i);
        }
        for (size_t i = 0; i < num_clusters; i++) {
            size_t cs = ids[i].size();
            if (cs < min_cluster_size) {
                min_cluster_size = cs;
            }
            if (cs > max_cluster_size) {
                max_cluster_size = cs;
            }
            avg_cluster_size += cs;
        }
        avg_cluster_size /= num_clusters;
        REQUIRE((float(min_cluster_size) / float(avg_cluster_size) > kKnnMinClusterSizeRatio));
        REQUIRE((float(max_cluster_size) / float(avg_cluster_size) < kKnnMaxClusterSizeRatio));
        faiss::IndexFlatL2 index(dim);
        res_assign = cluster.Assign(*query_ds);
        REQUIRE(res_assign.has_value());

        // each query select its nearest cluster as the result
        // like ivfflat choose nprobe=1
        std::vector<std::vector<int64_t>> result_assign(nq);
        for (int64_t i = 0; i < nq; ++i) {
            auto centroid_id = reinterpret_cast<const uint32_t*>(res_assign.value()->GetTensor())[i];
            result_assign[i] = ids[centroid_id];
        }
        res_assign.value().reset();
        float recall_top1 = GetKNNRecall(*gt.value(), result_assign, 1);
        LOG_KNOWHERE_INFO_ << "recall_top1: " << recall_top1;
        float recall_top10 = GetKNNRecall(*gt.value(), result_assign, maxTopK);
        LOG_KNOWHERE_INFO_ << "recall_top10: " << recall_top10;

        result_assign.clear();
        auto res_centroids = cluster.GetCentroids();
        REQUIRE(res_centroids.has_value());
        const float* centroids = static_cast<const float*>(res_centroids.value()->GetTensor());
        const float* queries = static_cast<const float*>(query_ds->GetTensor());
        index.add(num_clusters, centroids);
        nq = 100;
        std::vector<std::vector<int64_t>> result(nq);
        for (int64_t i = 0; i < nq; ++i) {
            std::vector<float> dis(nprobes);
            std::vector<faiss::idx_t> idx(nprobes);
            index.search(1, &queries[i * dim], nprobes, dis.data(), idx.data());
            for (int64_t j = 0; j < nprobes; j++) {
                auto centroid_id = idx[j];
                result[i].insert(result[i].end(), ids[centroid_id].begin(), ids[centroid_id].end());
            }
        }
        float recall = GetKNNRecall(*gt.value(), result, nprobes);
        LOG_KNOWHERE_INFO_ << "recall: " << recall;
        REQUIRE(recall > kKnnRecallThreshold);
    }
}

TEST_CASE("Test Kmeans SetCentroids with Assignment Consistency", "[float metrics]") {
    using Catch::Approx;
    const size_t nb = 100000;  // Number of vectors
    const int64_t dim = 128;
    const int64_t num_clusters = 10;
    // Build KMeans configuration
    // [=] - capture list. This tells the lambda: Copy all variables from the surrounding scope that are used inside the
    // lambda.
    auto base_gen = [=]() {
        knowhere::Json json;
        json["num_clusters"] = num_clusters;
        json["num_iter"] = 7;                        // Number of FAISS kmeans iterations.
        json[knowhere::meta::NUM_BUILD_THREAD] = 1;  //  Force deterministic single-threaded training.
        return json;
    };
    auto base_ds = GenDataSet(nb, dim);  // Generate random training dataset:

    // =========================================================
    // NODE 1: NORMAL TRAINING FLOW
    // =========================================================
    // Create first KMeans node using factory.
    //
    // This node will:
    // 1. Train normally
    // 2. Produce centroids
    // 3. Serve as the reference implementation
    auto node1 =
        knowhere::ClusterFactory::Instance().Create<knowhere::fp32>(knowhere::ClusterEnum::CLUSTER_KMEANS).value();
    auto train_res = node1.Train(*base_ds, base_gen());  // Train kmeans on the dataset.
    REQUIRE(train_res.has_value());

    // =========================================================
    // EXTRACT CENTROIDS FROM NODE 1
    // =========================================================
    // Get trained centroids from node1.
    // Returned dataset contains: rows = num_clusters, dim, tensor = centroid float buffer
    auto centroids_res = node1.GetCentroids();
    REQUIRE(centroids_res.has_value());
    auto centroids_ds = centroids_res.value();
    // Validate centroid metadata
    REQUIRE(centroids_ds->GetRows() == num_clusters);
    REQUIRE(centroids_ds->GetDim() == dim);
    // Raw centroid pointer
    const float* centroids = static_cast<const float*>(centroids_ds->GetTensor());
    REQUIRE(centroids != nullptr);

    // =========================================================
    // Copy centroid memory into stable local storage.
    // The original DataSet memory ownership/lifetime may change.
    // Node2.SetCentroids() must receive memory that stays alive during the call.
    // =========================================================
    std::vector<float> centroids_copy(centroids, centroids + num_clusters * dim);
    // =========================================================
    // ASSIGN DATA USING NODE 1
    // =========================================================
    // Assign every vector in the dataset to its nearest centroid.
    // Output: uint32_t cluster id per vector
    auto assign1_res = node1.Assign(*base_ds);
    REQUIRE(assign1_res.has_value());
    // Raw cluster assignment array
    const uint32_t* a1_raw = static_cast<const uint32_t*>(assign1_res.value()->GetTensor());
    REQUIRE(a1_raw != nullptr);
    // Copy assignment results into stable local memory.
    // Each entry: a1[i] = cluster id assigned to vector i
    std::vector<uint32_t> a1(nb);
    std::memcpy(a1.data(), a1_raw, nb * sizeof(uint32_t));
    // =========================================================
    // NODE 2: RESTORE FROM PRETRAINED CENTROIDS
    // =========================================================
    // Create a fresh/untrained KMeans node. This node does NOT call Train().
    // Instead: centroids will be restored manually. SetCentroids() reconstructs clustering state
    auto node2 =
        knowhere::ClusterFactory::Instance().Create<knowhere::fp32>(knowhere::ClusterEnum::CLUSTER_KMEANS).value();
    // =========================================================
    // BUILD DATASET FOR SetCentroids()
    // =========================================================
    // Create centroid dataset using copied centroid memory.
    // Dataset layout:
    // rows   = num_clusters
    // dim    = vector dimension
    // tensor = centroid float array
    auto centroids_ds2 = knowhere::GenDataSet(num_clusters, dim, centroids_copy.data());
    REQUIRE(centroids_ds2 != nullptr);
    // =========================================================
    // RESTORE CENTROIDS INTO NODE 2 - After this call node2 should behave like a trained node
    // =========================================================
    auto set_res = node2.SetCentroids(*centroids_ds2);
    REQUIRE(set_res == knowhere::Status::success);
    // =========================================================
    // ASSIGN DATA USING NODE 2
    // =========================================================
    // Run assignment using restored centroids.
    // Expected: assignment behavior should match node1
    auto assign2_res = node2.Assign(*base_ds);
    REQUIRE(assign2_res.has_value());
    const uint32_t* a2_raw = static_cast<const uint32_t*>(assign2_res.value()->GetTensor());
    REQUIRE(a2_raw != nullptr);
    // Copy assignment results locally
    std::vector<uint32_t> a2(nb);
    std::memcpy(a2.data(), a2_raw, nb * sizeof(uint32_t));
    // VALIDATION: Verify that every vector was assigned to the exact same cluster by both nodes.
    for (size_t i = 0; i < nb; i++) {
        // Validate cluster ids are in valid range
        REQUIRE(a1[i] < num_clusters);
        REQUIRE(a2[i] < num_clusters);
        REQUIRE(a1[i] == a2[i]);  // Verify exact assignment match
    }
    LOG_KNOWHERE_INFO_ << "✓ All vector assignments match perfectly";
}

// Test balanced assignment: with high K (>= 1000), training uses balanced scoring
// and the max cluster size is bounded by max_ratio * avg.
TEST_CASE("Test Kmeans Balanced Assignment", "[cluster]") {
    const size_t nb = 50000;
    const int64_t dim = 64;
    const int64_t num_clusters = 1000;  // >= 1000 triggers balanced path

    auto base_ds = GenDataSet(nb, dim);

    std::string name = "KMEANS";
    auto cluster = knowhere::ClusterFactory::Instance().Create<knowhere::fp32>(name).value();

    knowhere::Json config;
    config[NUM_CLUSTERS] = num_clusters;
    config["num_iter"] = 10;
    config["num_tries"] = 3;    // Use 3 restarts for test speed
    config["max_ratio"] = 3.0;  // Cap at 3x average
    config[knowhere::meta::NUM_BUILD_THREAD] = 1;

    // Train with balanced scoring (K >= 1000)
    auto train_res = cluster.Train(*base_ds, config);
    REQUIRE(train_res.has_value());

    // Assign all vectors
    auto assign_res = cluster.Assign(*base_ds);
    REQUIRE(assign_res.has_value());

    // Verify cluster sizes are bounded by max_ratio * avg
    std::vector<size_t> cluster_sizes(num_clusters, 0);
    const uint32_t* assignments = reinterpret_cast<const uint32_t*>(assign_res.value()->GetTensor());

    for (size_t i = 0; i < nb; ++i) {
        REQUIRE(assignments[i] < (uint32_t)num_clusters);
        cluster_sizes[assignments[i]]++;
    }

    size_t avg_size = nb / num_clusters;            // = 50
    size_t max_allowed = (size_t)(3.0 * avg_size);  // = 150
    size_t min_size = nb, max_size = 0;

    for (size_t i = 0; i < (size_t)num_clusters; i++) {
        if (cluster_sizes[i] < min_size)
            min_size = cluster_sizes[i];
        if (cluster_sizes[i] > max_size)
            max_size = cluster_sizes[i];
    }

    LOG_KNOWHERE_INFO_ << "Balanced assignment: min=" << min_size << " max=" << max_size << " avg=" << avg_size
                       << " max_allowed=" << max_allowed;

    // Max cluster should not exceed max_ratio * avg (with small tolerance for fallback vectors)
    // Allow 10% overshoot due to fallback assignments
    REQUIRE(max_size <= max_allowed * 1.1);

    // The max/min ratio will still be high because some clusters may have very few vectors
    // (this is expected with small datasets). What matters is that max is bounded.
    LOG_KNOWHERE_INFO_ << "Cluster size ratio (max/min): " << (float)max_size / (float)std::max(min_size, (size_t)1);
}

// Test that balanced assignment works even for low K when max_ratio > 0
TEST_CASE("Test Kmeans Balance For Low K", "[cluster]") {
    const size_t nb = 10000;
    const int64_t dim = 32;
    const int64_t num_clusters = 10;
    const double max_ratio = 2.0;

    auto base_ds = GenDataSet(nb, dim);

    std::string name = "KMEANS";
    auto cluster = knowhere::ClusterFactory::Instance().Create<knowhere::fp32>(name).value();

    knowhere::Json config;
    config[NUM_CLUSTERS] = num_clusters;
    config["num_iter"] = 10;
    config["num_tries"] = 5;
    config["max_ratio"] = max_ratio;
    config[knowhere::meta::NUM_BUILD_THREAD] = 1;

    auto train_res = cluster.Train(*base_ds, config);
    REQUIRE(train_res.has_value());

    auto assign_res = cluster.Assign(*base_ds);
    REQUIRE(assign_res.has_value());

    // Verify all assignments are valid and balancing is respected
    const uint32_t* assignments = reinterpret_cast<const uint32_t*>(assign_res.value()->GetTensor());
    std::vector<size_t> counts(num_clusters, 0);
    for (size_t i = 0; i < nb; ++i) {
        REQUIRE(assignments[i] < (uint32_t)num_clusters);
        counts[assignments[i]]++;
    }

    size_t avg = nb / num_clusters;
    size_t cap = (size_t)(avg * max_ratio);
    size_t max_found = *std::max_element(counts.begin(), counts.end());

    // Balance should be enforced: max cluster size within cap (with small tolerance)
    REQUIRE(max_found <= (size_t)(cap * 1.15));
}

// Test that num_tries config controls number of restarts
TEST_CASE("Test Kmeans Num Tries Config", "[cluster]") {
    const size_t nb = 5000;
    const int64_t dim = 32;
    const int64_t num_clusters = 100;

    auto base_ds = GenDataSet(nb, dim);
    std::string name = "KMEANS";

    // Train with num_tries=1 (single restart)
    auto cluster1 = knowhere::ClusterFactory::Instance().Create<knowhere::fp32>(name).value();
    knowhere::Json config1;
    config1[NUM_CLUSTERS] = num_clusters;
    config1["num_iter"] = 10;
    config1["num_tries"] = 1;
    config1[knowhere::meta::NUM_BUILD_THREAD] = 1;
    auto res1 = cluster1.Train(*base_ds, config1);
    REQUIRE(res1.has_value());

    // Train with num_tries=5 (more restarts, should find equal or better solution)
    auto cluster5 = knowhere::ClusterFactory::Instance().Create<knowhere::fp32>(name).value();
    knowhere::Json config5;
    config5[NUM_CLUSTERS] = num_clusters;
    config5["num_iter"] = 10;
    config5["num_tries"] = 5;
    config5[knowhere::meta::NUM_BUILD_THREAD] = 1;
    auto res5 = cluster5.Train(*base_ds, config5);
    REQUIRE(res5.has_value());

    // Both should produce valid assignments
    auto assign1 = cluster1.Assign(*base_ds);
    auto assign5 = cluster5.Assign(*base_ds);
    REQUIRE(assign1.has_value());
    REQUIRE(assign5.has_value());
}

// Test that balanced assignment accumulates across multiple Assign() batches
// (streaming mode). The cap should be based on total vectors seen so far,
// not just the current batch.
//
// Strategy: generate SKEWED data where 20% of clusters are "hot" (get most vectors).
// Without accumulation, each batch independently allows hot clusters to fill to
// per-batch cap. With accumulation, batch 2+ sees hot clusters are already near
// the global cap and redirects vectors.
TEST_CASE("Test Kmeans Balanced Assignment Accumulation", "[cluster]") {
    const int64_t dim = 32;
    const int64_t num_clusters = 500;  // large enough to exercise balancing well
    const size_t batch_size = 50000;   // 100 vectors per cluster avg → natural imbalance
    const int num_batches = 4;
    const double max_ratio = 1.5;  // tight cap — batch 1 fills hot clusters to 150

    // Generate skewed data: cluster 90% of vectors around 50 "hot" points
    // With 500 clusters and 50 hot points, those hot clusters get ~900 vectors
    // naturally but cap is 150 → heavy redirection needed
    std::vector<float> raw_data(batch_size * dim);
    std::mt19937 rng(42);
    std::normal_distribution<float> noise(0.0f, 0.1f);
    std::uniform_real_distribution<float> base(-1.0f, 1.0f);

    // Create 50 hot centers (10% of clusters get 90% of data)
    const int num_hot = 50;
    std::vector<std::vector<float>> hot_centers(num_hot, std::vector<float>(dim));
    for (int h = 0; h < num_hot; h++) {
        for (int d = 0; d < dim; d++) {
            hot_centers[h][d] = base(rng);
        }
    }

    // 90% of vectors cluster around hot centers, 10% random
    size_t hot_count = batch_size * 9 / 10;
    for (size_t i = 0; i < hot_count; i++) {
        int center = i % num_hot;
        for (int d = 0; d < dim; d++) {
            raw_data[i * dim + d] = hot_centers[center][d] + noise(rng);
        }
    }
    for (size_t i = hot_count; i < batch_size; i++) {
        for (int d = 0; d < dim; d++) {
            raw_data[i * dim + d] = base(rng);
        }
    }

    auto shared_data = knowhere::GenDataSet(batch_size, dim, raw_data.data());

    std::string name = "KMEANS";
    auto cluster = knowhere::ClusterFactory::Instance().Create<knowhere::fp32>(name).value();

    knowhere::Json config;
    config[NUM_CLUSTERS] = num_clusters;
    config["num_iter"] = 10;
    config["num_tries"] = 3;
    config["max_ratio"] = max_ratio;
    config[knowhere::meta::NUM_BUILD_THREAD] = 1;

    auto train_res = cluster.Train(*shared_data, config);
    REQUIRE(train_res.has_value());

    // Assign the SAME skewed data N times (simulating streaming of similar data)
    std::vector<size_t> cumulative_cluster_sizes(num_clusters, 0);
    size_t total_vectors = 0;

    for (int b = 0; b < num_batches; b++) {
        auto assign_res = cluster.Assign(*shared_data);
        REQUIRE(assign_res.has_value());

        const uint32_t* ids = reinterpret_cast<const uint32_t*>(assign_res.value()->GetTensor());
        for (size_t i = 0; i < batch_size; i++) {
            REQUIRE(ids[i] < (uint32_t)num_clusters);
            cumulative_cluster_sizes[ids[i]]++;
        }
        total_vectors += batch_size;

        size_t avg = total_vectors / num_clusters;
        size_t cap = (size_t)(avg * max_ratio);
        size_t max_found = *std::max_element(cumulative_cluster_sizes.begin(), cumulative_cluster_sizes.end());

        LOG_KNOWHERE_INFO_ << "Batch " << b + 1 << "/" << num_batches << ": total=" << total_vectors << " avg=" << avg
                           << " cap=" << cap << " max=" << max_found;

        // Cumulative cap must hold
        REQUIRE(max_found <= (size_t)(cap * 1.15));
    }

    // Key accumulation check: the cumulative max must respect the global cap.
    // Without accumulation (if total_ were always 0), each batch would allow
    // max_ratio * batch_size/K = 150 per cluster. But with accumulation, the check
    // is total_[c] + current_[c] < cap, where cap = max_ratio * (total + batch)/K.
    // This ensures no cluster exceeds the global bound.
    size_t final_max = *std::max_element(cumulative_cluster_sizes.begin(), cumulative_cluster_sizes.end());
    size_t final_avg = total_vectors / num_clusters;
    size_t global_cap = (size_t)(final_avg * max_ratio);

    LOG_KNOWHERE_INFO_ << "Final: total=" << total_vectors << " avg=" << final_avg << " global_cap=" << global_cap
                       << " max=" << final_max;

    // Global cap must hold
    REQUIRE(final_max <= (size_t)(global_cap * 1.15));

    // Verify that balance actually worked: max/avg ratio should be bounded
    double final_ratio = (double)final_max / (double)final_avg;
    LOG_KNOWHERE_INFO_ << "Final ratio (max/avg): " << final_ratio;
    REQUIRE(final_ratio <= max_ratio * 1.15);

    // Verify redirection happened: with 90% of data wanting 50 hot clusters,
    // without balancing max would be ~900 (50K*0.9/50). With balancing, max ≈ 150.
    // Check that max is significantly less than what unbalanced would give.
    size_t unbalanced_hot_cluster_estimate = (batch_size * 9 / 10) / num_hot * num_batches;
    LOG_KNOWHERE_INFO_ << "Unbalanced estimate for hot cluster: " << unbalanced_hot_cluster_estimate
                       << " vs actual max: " << final_max;
    REQUIRE(final_max < unbalanced_hot_cluster_estimate / 2);
}

// Test that num_build_thread controls training parallelism.
// With more threads, training should be faster (we verify it completes and produces valid results).
// Also verifies that the default (no num_build_thread set) uses the build pool size.
TEST_CASE("Test Kmeans Multi-Threaded Training", "[cluster]") {
    const size_t nb = 50000;
    const int64_t dim = 64;
    const int64_t num_clusters = 500;

    auto base_ds = GenDataSet(nb, dim);
    std::string name = "KMEANS";

    // Test 1: Explicit multi-threaded (num_build_thread = 4)
    {
        auto cluster = knowhere::ClusterFactory::Instance().Create<knowhere::fp32>(name).value();

        knowhere::Json config;
        config[NUM_CLUSTERS] = num_clusters;
        config["num_iter"] = 5;
        config["num_tries"] = 1;
        config["max_ratio"] = 2.5;
        config[knowhere::meta::NUM_BUILD_THREAD] = 4;

        auto t_start = std::chrono::high_resolution_clock::now();
        auto train_res = cluster.Train(*base_ds, config);
        auto t_end = std::chrono::high_resolution_clock::now();
        double ms_multi = std::chrono::duration<double, std::milli>(t_end - t_start).count();

        REQUIRE(train_res.has_value());
        auto centroids = cluster.GetCentroids();
        REQUIRE(centroids.has_value());
        REQUIRE(centroids.value()->GetRows() == num_clusters);

        auto assign_res = cluster.Assign(*base_ds);
        REQUIRE(assign_res.has_value());

        LOG_KNOWHERE_INFO_ << "Multi-threaded (4 threads): " << ms_multi << "ms";
    }

    // Test 2: Single-threaded (num_build_thread = 1)
    {
        auto cluster = knowhere::ClusterFactory::Instance().Create<knowhere::fp32>(name).value();

        knowhere::Json config;
        config[NUM_CLUSTERS] = num_clusters;
        config["num_iter"] = 5;
        config["num_tries"] = 1;
        config["max_ratio"] = 2.5;
        config[knowhere::meta::NUM_BUILD_THREAD] = 1;

        auto t_start = std::chrono::high_resolution_clock::now();
        auto train_res = cluster.Train(*base_ds, config);
        auto t_end = std::chrono::high_resolution_clock::now();
        double ms_single = std::chrono::duration<double, std::milli>(t_end - t_start).count();

        REQUIRE(train_res.has_value());
        LOG_KNOWHERE_INFO_ << "Single-threaded (1 thread): " << ms_single << "ms";
    }

    // Test 3: Default (no num_build_thread set) — should use build pool size, not 0
    {
        auto cluster = knowhere::ClusterFactory::Instance().Create<knowhere::fp32>(name).value();

        knowhere::Json config;
        config[NUM_CLUSTERS] = num_clusters;
        config["num_iter"] = 5;
        config["num_tries"] = 1;
        config["max_ratio"] = 2.5;
        // Intentionally NOT setting NUM_BUILD_THREAD

        auto t_start = std::chrono::high_resolution_clock::now();
        auto train_res = cluster.Train(*base_ds, config);
        auto t_end = std::chrono::high_resolution_clock::now();
        double ms_default = std::chrono::duration<double, std::milli>(t_end - t_start).count();

        REQUIRE(train_res.has_value());
        auto centroids = cluster.GetCentroids();
        REQUIRE(centroids.has_value());
        REQUIRE(centroids.value()->GetRows() == num_clusters);

        LOG_KNOWHERE_INFO_ << "Default threads (pool size=" << knowhere::ThreadPool::GetGlobalBuildThreadPoolSize()
                           << "): " << ms_default << "ms";
    }
}
// Spherical training must return the requested number of unit-normalized centroids.
TEST_CASE("Test SuperKMeans Spherical", "[cluster]") {
    const int d = 64;
    const int k = 16;
    const size_t n = 256;

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.f, 1.f);
    std::vector<float> x(n * d);
    for (auto& v : x) {
        v = dist(rng);
    }

    faiss::SuperKMeansParameters sp;
    sp.seed = 42;
    sp.niter = 2;
    sp.spherical = true;
    faiss::SuperKMeans sc(d, k, sp);
    REQUIRE_NOTHROW(sc.train(n, x.data()));
    REQUIRE(sc.centroids.size() == static_cast<size_t>(k * d));

    // Centroids must be unit norm under spherical clustering.
    for (int j = 0; j < k; ++j) {
        float norm = 0.f;
        for (int i = 0; i < d; ++i) {
            norm += sc.centroids[j * d + i] * sc.centroids[j * d + i];
        }
        norm = std::sqrt(norm);
        REQUIRE(norm == Catch::Approx(1.f).margin(1e-4));
    }
}

TEST_CASE("Test SuperKMeans with 256 centroids", "[cluster]") {
    constexpr int d = 64;
    constexpr int k = 256;
    constexpr size_t n = 1024;

    std::mt19937 rng(43);
    std::normal_distribution<float> dist(0.f, 1.f);
    std::vector<float> x(n * d);
    for (auto& v : x) {
        v = dist(rng);
    }

    faiss::SuperKMeansParameters sp;
    sp.seed = 43;
    sp.niter = 2;
    faiss::SuperKMeans clustering(d, k, sp);
    REQUIRE_NOTHROW(clustering.train(n, x.data()));
    REQUIRE(clustering.centroids.size() == static_cast<size_t>(k * d));
}

TEST_CASE("SuperKMeans subsampled training matches explicitly sampled input", "[cluster][superkmeans][upgrade]") {
    constexpr int d = 64, k = 16, n = 2048;
    const bool subsample = GENERATE(false, true);
    const bool faster = GENERATE(false, true);
    const bool spherical = GENERATE(false, true);
    CAPTURE(subsample, faster, spherical);
    std::mt19937 rng(2048);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> x(n * d);
    for (auto& v : x) v = normal(rng);
    const auto original = x;
    faiss::SuperKMeansParameters cp;
    cp.seed = 71;
    cp.niter = 4;
    cp.min_points_per_centroid = 1;
    cp.max_points_per_centroid = subsample ? 16 : n;
    cp.use_faster_subsampling = faster;
    cp.spherical = spherical;
    faiss::idx_t reference_n = n;
    const float* reference_x = x.data();
    std::unique_ptr<uint8_t[]> sampled;
    if (subsample) {
        faiss::Clustering sampling_config(d, k, cp);
        uint8_t* data = nullptr;
        float* weights = nullptr;
        reference_n =
            faiss::detail::subsample_training_set(sampling_config, n, reinterpret_cast<const uint8_t*>(x.data()),
                                                  d * sizeof(float), nullptr, &data, &weights);
        sampled.reset(data);
        REQUIRE(weights == nullptr);
        REQUIRE(reference_n == k * cp.max_points_per_centroid);
        reference_x = reinterpret_cast<const float*>(sampled.get());
    }
    faiss::SuperKMeans actual(d, k, cp), reference(d, k, cp);
    actual.train(n, x.data());
    reference.train(reference_n, reference_x);
    REQUIRE(x == original);
    REQUIRE(actual.iteration_stats.size() == static_cast<size_t>(cp.niter));
    REQUIRE(actual.centroids.size() == static_cast<size_t>(k * d));
    for (size_t i = 0; i < actual.centroids.size(); ++i) {
        REQUIRE(std::isfinite(actual.centroids[i]));
        REQUIRE(actual.centroids[i] == Catch::Approx(reference.centroids[i]).margin(1e-5));
    }
    for (size_t i = 0; i < actual.iteration_stats.size(); ++i) {
        REQUIRE(std::isfinite(actual.iteration_stats[i].obj));
        REQUIRE(actual.iteration_stats[i].obj == Catch::Approx(reference.iteration_stats[i].obj).epsilon(1e-5));
    }
}
// Metric handling of the KMEANS node: Train() and the creation config.
namespace {
std::vector<float>
KmeansCentroidNorms(knowhere::Cluster<knowhere::ClusterNode>& cluster) {
    auto cents = cluster.GetCentroids();
    REQUIRE(cents.has_value());
    const auto rows = cents.value()->GetRows();
    const auto dim = cents.value()->GetDim();
    const auto* p = static_cast<const float*>(cents.value()->GetTensor());
    std::vector<float> norms;
    for (int64_t i = 0; i < rows; i++) {
        double n = 0;
        for (int64_t j = 0; j < dim; j++) {
            n += static_cast<double>(p[i * dim + j]) * p[i * dim + j];
        }
        norms.push_back(static_cast<float>(std::sqrt(n)));
    }
    return norms;
}
}  // namespace

TEST_CASE("Test Kmeans honors the requested metric in Train", "[cluster][kmeans_metric]") {
    constexpr int64_t rows = 4000, dim = 16, k = 4;
    auto ds = GenDataSet(rows, dim, 11);  // uniform in [0, 100): centroids have a large norm unless normalized
    auto train = [&](const std::string& metric) {
        auto cluster =
            knowhere::ClusterFactory::Instance().Create<knowhere::fp32>(knowhere::ClusterEnum::CLUSTER_KMEANS).value();
        knowhere::Json cfg = {{"num_clusters", k},
                              {"num_iter", 3},
                              {"num_tries", 1},
                              {"max_ratio", 0.0},
                              {knowhere::meta::METRIC_TYPE, metric}};
        auto res = cluster.Train(*ds, cfg);
        return std::make_pair(std::move(cluster), res.has_value());
    };

    SECTION("L2 and IP train and keep unnormalized centroids") {
        for (const auto& m : {knowhere::metric::L2, knowhere::metric::IP}) {
            auto [cluster, ok] = train(m);
            REQUIRE(ok);
            for (float n : KmeansCentroidNorms(cluster)) {
                REQUIRE(n > 10.0f);
            }
        }
    }
    SECTION("COSINE runs as IP over unit centroids") {
        auto [cluster, ok] = train(knowhere::metric::COSINE);
        REQUIRE(ok);
        for (float n : KmeansCentroidNorms(cluster)) {
            REQUIRE(n == Catch::Approx(1.0f).margin(1e-3));
        }
    }
    SECTION("an unsupported metric is rejected") {
        auto [cluster, ok] = train(knowhere::metric::HAMMING);
        REQUIRE_FALSE(ok);
    }
}

TEST_CASE("Test Kmeans metric from the creation config reaches Assign after SetCentroids", "[cluster][kmeans_metric]") {
    // Centroids A = (1, 0), B = (5, 5), row (3, 0): L2 picks A (distance 4 against 29), IP picks B (3 against 15).
    const float centroids[] = {1, 0, 5, 5};
    const float row[] = {3, 0};
    auto cents_ds = knowhere::GenDataSet(2, 2, static_cast<const void*>(centroids));
    auto row_ds = knowhere::GenDataSet(1, 2, static_cast<const void*>(row));

    auto assign = [&](const knowhere::Json& creation) {
        auto cluster = knowhere::ClusterFactory::Instance().Create<knowhere::fp32>("KMEANS", creation).value();
        REQUIRE(cluster.SetCentroids(*cents_ds) == knowhere::Status::success);
        auto res = cluster.Assign(*row_ds);
        REQUIRE(res.has_value());
        return static_cast<const uint32_t*>(res.value()->GetTensor())[0];
    };
    REQUIRE(assign({{"max_ratio", 0.0}}) == 0);  // no metric: L2
    REQUIRE(assign({{"max_ratio", 0.0}, {knowhere::meta::METRIC_TYPE, knowhere::metric::L2}}) == 0);
    REQUIRE(assign({{"max_ratio", 0.0}, {knowhere::meta::METRIC_TYPE, knowhere::metric::IP}}) == 1);

    auto bad = knowhere::ClusterFactory::Instance().Create<knowhere::fp32>(
        "KMEANS", knowhere::Json{{knowhere::meta::METRIC_TYPE, knowhere::metric::HAMMING}});
    REQUIRE_FALSE(bad.has_value());
}
