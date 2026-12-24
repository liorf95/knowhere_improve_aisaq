// Copyright (c) KIOXIA Corporation. All rights reserved.
// Licensed under the MIT license.

#include <faiss/IndexFlat.h>

#include <cmath>
#include <limits>
#include <utility>

#include "cluster/kmeans/kmeans_config.h"
#include "common/metric.h"
#include "faiss/Clustering.h"
#include "knowhere/cluster/cluster_factory.h"
#include "knowhere/cluster/cluster_node.h"
#include "knowhere/comp/task.h"
#include "knowhere/thread_pool.h"

#ifdef KNOWHERE_WITH_CUVS
#include <faiss/gpu/GpuIndexFlat.h>
#include <faiss/gpu/StandardGpuResources.h>
#include <faiss/gpu/utils/DeviceUtils.h>
#endif

namespace knowhere {

struct VariantProgressiveDimIndexFactory : public faiss::ProgressiveDimIndexFactory {
    VariantProgressiveDimIndexFactory(const std::string& metric) {
        this->metric = metric;
#ifdef KNOWHERE_WITH_CUVS
        try {
            int num_devices = faiss::gpu::getNumDevices();
            if (num_devices > 0) {
                gpu_res_ = std::make_shared<faiss::gpu::StandardGpuResources>();
                use_gpu_ = true;
                LOG_KNOWHERE_INFO_ << "GPU available for k-means quantizer (devices=" << num_devices << ")";
            } else {
                LOG_KNOWHERE_INFO_ << "No GPU devices found, using CPU for k-means";
                use_gpu_ = false;
            }
        } catch (const std::exception& e) {
            LOG_KNOWHERE_INFO_ << "GPU not available for k-means, using CPU: " << e.what();
            use_gpu_ = false;
        }
#endif
    }
    /// ownership transferred to caller
    faiss::Index*
    operator()(int dim) override {
#ifdef KNOWHERE_WITH_CUVS
        if (use_gpu_) {
            if (metric == metric::L2) {
                return new faiss::gpu::GpuIndexFlatL2(gpu_res_.get(), dim);
            } else {
                return new faiss::gpu::GpuIndexFlatIP(gpu_res_.get(), dim);
            }
        }
#endif
        if (metric == metric::L2) {
            return new faiss::IndexFlatL2(dim);
        } else {
            return new faiss::IndexFlatIP(dim);
        }
    }

    ~VariantProgressiveDimIndexFactory() override {
    }

    [[nodiscard]] bool
    IsGpu() const {
#ifdef KNOWHERE_WITH_CUVS
        return use_gpu_;
#else
        return false;
#endif
    }

 private:
    std::string metric;
#ifdef KNOWHERE_WITH_CUVS
    std::shared_ptr<faiss::gpu::StandardGpuResources> gpu_res_;
    bool use_gpu_ = false;
#endif
};

template <typename DataType>
class FaissKmeansClusterNode : public ClusterNode {
 public:
    FaissKmeansClusterNode(const Object& object) {
        search_pool_ = ThreadPool::GetGlobalSearchThreadPool();
        build_pool_ = ThreadPool::GetGlobalBuildThreadPool();
    }

    // Parameters from creation (ClusterFactory::Create with a config): max_ratio and total_rows, used by every
    // later assignment, also after SetCentroids(). A max_ratio in a Train() config overrides max_ratio.
    Status
    Configure(const Config& cfg) override {
        auto kmeans_conf = static_cast<const KmeansConfig&>(cfg);
        if (kmeans_conf.metric_type.has_value()) {
            if (!CheckMetric(kmeans_conf.metric_type.value())) {
                return Status::invalid_metric_type;
            }
            metric_ = kmeans_conf.metric_type.value();
        }
        if (kmeans_conf.max_ratio.has_value()) {
            max_ratio_ = kmeans_conf.max_ratio.value();
        }
        if (kmeans_conf.total_rows.has_value()) {
            total_rows_ = static_cast<size_t>(kmeans_conf.total_rows.value());
        }
        return Status::success;
    }

    // kmeans train, return id_mapping
    // (rows, uint32_t* id_mapping)
    expected<DataSetPtr>
    Train(const DataSet& dataset, const Config& cfg) override;

    // cluster assign, return id_mapping
    // (rows, uint32_t* id_mapping)
    expected<DataSetPtr>
    Assign(const DataSet& dataset) override {
        size_t score;
        bool balance = (max_ratio_ > 0.0 && clustering_);
        if (!assign_started_) {
            // First Assign() call after training — clear cumulative counts
            assign_started_ = true;
            points_per_cluster_total_.assign(clustering_->k, 0);
        }
        auto result = AssignInternal(dataset, balance, score, total_rows_);
        if (result.has_value()) {
            // Merge current batch into cumulative total
            for (size_t i = 0; i < static_cast<size_t>(clustering_->k); i++) {
                points_per_cluster_total_[i] += points_per_cluster_[i];
            }
        }
        return result;
    }

    // return centroids, must be called after trained
    // (rows, dim, centroid_vector_list)
    expected<DataSetPtr>
    GetCentroids() const override;

    Status
    SetCentroids(const DataSet& dataset) override;

    std::unique_ptr<Config>
    CreateConfig() const override;

    std::string
    Type() const override;

    ~FaissKmeansClusterNode() override {
    }

    // L2 and IP, and COSINE as IP over unit-norm centroids.
    static bool
    CheckMetric(const std::string& metric) {
        if (metric != metric::L2 && metric != metric::IP && metric != metric::COSINE) {
            LOG_KNOWHERE_ERROR_ << "FaissKmeans only supports L2, IP and COSINE metric types, got: " << metric;
            return false;
        }
        return true;
    }

 private:
    expected<DataSetPtr>
    // total_rows: vectors the whole assignment covers (0 if unknown, and for scoring a training run), so the cap is
    // max_ratio times the final average cluster size whatever the batch order.
    AssignInternal(const DataSet& dataset, bool balance, size_t& score, size_t total_rows = 0);
    std::shared_ptr<faiss::Clustering> clustering_;
    std::unique_ptr<faiss::ProgressiveDimIndexFactory> index_factory_;
    std::shared_ptr<ThreadPool> search_pool_;
    std::shared_ptr<ThreadPool> build_pool_;
    std::vector<size_t> points_per_cluster_;        // current batch counts (reset each call)
    std::vector<size_t> points_per_cluster_total_;  // cumulative counts from prior batches
    double max_ratio_ = 2.0;
    std::string metric_ = metric::L2;
    // From the creation config: vectors the whole assignment covers. 0 caps by the vectors assigned so far, which is
    // far too low for the first calls when the input is sorted by cluster (the segments of an earlier clustering).
    size_t total_rows_ = 0;
    bool assign_started_ = false;  // true after first Assign() call (post-training)
};

template <typename DataType>
expected<DataSetPtr>
FaissKmeansClusterNode<DataType>::Train(const DataSet& dataset, const Config& cfg) {
    auto kmeans_conf = static_cast<const KmeansConfig&>(cfg);
    const auto dim = dataset.GetDim();
    const auto num_rows = dataset.GetRows();
    // The metric of this call, else the one of the creation config, else L2.
    if (kmeans_conf.metric_type.has_value()) {
        if (!CheckMetric(kmeans_conf.metric_type.value())) {
            return expected<DataSetPtr>::Err(Status::invalid_metric_type, "Invalid metric type");
        }
        metric_ = kmeans_conf.metric_type.value();
    }
    if (!kmeans_conf.num_clusters.has_value()) {
        LOG_KNOWHERE_ERROR_ << "kmeans num_clusters is empty." << std::endl;
        return expected<DataSetPtr>::Err(Status::invalid_param_in_json, "kmeans num_clusters is empty");
    }
    index_factory_ = std::make_unique<VariantProgressiveDimIndexFactory>(metric_);
    const auto num_clusters = kmeans_conf.num_clusters.value();
    std::shared_ptr<faiss::Clustering> previous_clustering = clustering_;
    if (previous_clustering &&
        (std::cmp_not_equal(previous_clustering->k, num_clusters) || std::cmp_not_equal(previous_clustering->d, dim))) {
        LOG_KNOWHERE_ERROR_ << "train called again with different params: " << num_clusters << " , " << dim
                            << std::endl;
        return expected<DataSetPtr>::Err(Status::invalid_param_in_json, "rain called again with different params");
    }
    std::vector<size_t> total_points_per_cluster = points_per_cluster_;
    size_t best_score = std::numeric_limits<size_t>::max(), current_score = 0;
    std::vector<size_t> best_point_per_cluster;
    expected<DataSetPtr> best_res;
    std::shared_ptr<faiss::Clustering> best_clustering;
    // Read max_ratio from config
    max_ratio_ = kmeans_conf.max_ratio.has_value() ? kmeans_conf.max_ratio.value() : max_ratio_;
    // For first train batch, use num_tries restarts; subsequent batches use 1
    int num_restarts =
        previous_clustering ? 1 : (kmeans_conf.num_tries.has_value() ? kmeans_conf.num_tries.value() : 20);
    // Only use balanced scoring when balance is configured
    bool use_balance_scoring = max_ratio_ > 0.0;
    for (int i = 0; i < num_restarts; i++) {
        points_per_cluster_.resize(num_clusters);
        clustering_ = std::make_shared<faiss::Clustering>(dim, num_clusters);
        clustering_->spherical = metric_ == metric::COSINE;
        if (previous_clustering) {
            clustering_->centroids = previous_clustering->centroids;
        }
        // clustering->progressive_dim_steps = kmeans_conf.dim_steps.value();
        clustering_->seed = -1;
        // clustering->apply_pca = kmeans_conf.with_pca.value();
        clustering_->max_points_per_centroid = (num_rows / num_clusters) * 11 / 10;
        clustering_->verbose = true;
        clustering_->niter = kmeans_conf.num_iter.value();

        LOG_KNOWHERE_INFO_ << "start cluster training with " << num_rows << " vectors, num clusters: " << num_clusters
                           << " metric type: " << metric_;
        auto train_data = static_cast<const DataType*>(dataset.GetTensor());
        {
            {
                int num_threads = kmeans_conf.num_build_thread.has_value() ? kmeans_conf.num_build_thread.value()
                                                                           : ThreadPool::GetGlobalBuildThreadPoolSize();
                ThreadPool::ScopedBuildOmpSetter setter(num_threads);
#ifdef OPENBLAS_OS_LINUX
                // ScopedBuildOmpSetter forces OpenBLAS to 1 thread (for IVF_PQ).
                // K-means relies on BLAS for distance computation, so we need multi-threaded BLAS here.
                // NOTE: OpenBLAS creates a thread pool per calling OS thread. Milvus pins all
                // analysis calls to the same thread to avoid leaking BLAS thread pools.
                openblas_set_num_threads(num_threads);
#endif
                faiss::Index* index = (*index_factory_)(dataset.GetDim());
                clustering_->train(num_rows, train_data, *index);
                delete index;
            }
            auto res = AssignInternal(dataset, use_balance_scoring, current_score);
            if (!res.has_value()) {
                return res;
            }
            if (current_score < best_score) {
                best_score = current_score;
                best_clustering = clustering_;
                best_point_per_cluster = points_per_cluster_;
                best_res = res;
            }
        }
    }
    clustering_ = best_clustering;
    points_per_cluster_ = best_point_per_cluster;
    points_per_cluster_total_ = best_point_per_cluster;
    LOG_KNOWHERE_INFO_ << "training done. best_score: " << best_score;
    float a = 1.0;
    if (previous_clustering) {
        // update streaming training
        // c_t+1 = [(c_t * n_t * a) + (x_t * m_t)] / [n_t + m_t]
        // n_t+t = n_t * a + m_t
        for (size_t i = 0; i < clustering_->k; i++) {
            if (best_point_per_cluster[i]) {
                for (size_t j = 0; std::cmp_less(j, static_cast<size_t>(dim)); j++) {
                    size_t index = i * dim + j;
                    previous_clustering->centroids[index] =
                        (previous_clustering->centroids[index] * total_points_per_cluster[i] * a +
                         clustering_->centroids[index] * best_point_per_cluster[i]) /
                        (best_point_per_cluster[i] + total_points_per_cluster[i]);
                }
                total_points_per_cluster[i] += best_point_per_cluster[i];
            }
        }
        clustering_ = previous_clustering;
        points_per_cluster_ = total_points_per_cluster;
        points_per_cluster_total_ = total_points_per_cluster;
    }
    return best_res;
}

template <typename DataType>
expected<DataSetPtr>
FaissKmeansClusterNode<DataType>::AssignInternal(const DataSet& dataset, bool balance, size_t& score,
                                                 size_t total_rows) {
    if (!clustering_) {
        LOG_KNOWHERE_ERROR_ << "Kmeans not prepared";
        return expected<DataSetPtr>::Err(Status::empty_index, "kmeans not loaded");
    }
    const auto num_rows = dataset.GetRows();
    const float* queries = static_cast<const float*>(dataset.GetTensor());
    // Dynamic balance_probes: sqrt(K) * 0.5, capped at 2048
    size_t probes = balance ? std::min(static_cast<size_t>(std::sqrt(static_cast<double>(clustering_->k)) * 0.5),
                                       static_cast<size_t>(2048))
                            : 1;
    if (balance && probes < 10) {
        probes = 10;  // minimum 10 probes for balance
    }
    std::vector<DataType> dis(num_rows * probes);
    std::vector<faiss::idx_t> idx(num_rows * probes);

    // Ensure histograms are properly sized
    if (points_per_cluster_.size() != static_cast<size_t>(clustering_->k)) {
        points_per_cluster_.resize(clustering_->k, 0);
    }
    if (points_per_cluster_total_.size() != static_cast<size_t>(clustering_->k)) {
        points_per_cluster_total_.resize(clustering_->k, 0);
    }

    // Always reset current batch counts
    std::fill(points_per_cluster_.begin(), points_per_cluster_.end(), 0);

    // Cap based on the whole assignment's size when known, else on the total so far (prior batches) + this batch
    size_t already_assigned = 0;
    for (size_t c = 0; c < static_cast<size_t>(clustering_->k); c++) {
        already_assigned += points_per_cluster_total_[c];
    }
    size_t expected_total = std::max(already_assigned + static_cast<size_t>(num_rows), total_rows);
    size_t avg_points_per_cluster = std::max(static_cast<size_t>(1), expected_total / clustering_->k);
    size_t max_points_per_cluster = static_cast<size_t>(avg_points_per_cluster * max_ratio_);
    if (max_points_per_cluster == 0) {
        max_points_per_cluster = 1;
    }

    size_t num_points_assigned_not_optimally = 0;
    std::vector<size_t> location_diff(num_rows, 0);
    auto p_id = std::make_unique<uint32_t[]>(num_rows);
    std::fill_n(p_id.get(), num_rows, UINT32_MAX);
    std::unique_ptr<faiss::Index> index((*index_factory_)(dataset.GetDim()));
    if (!index->is_trained) {
        index->train(clustering_->k, clustering_->centroids.data());
    }

    index->add(clustering_->k, clustering_->centroids.data());

    try {
        if (static_cast<VariantProgressiveDimIndexFactory*>(index_factory_.get())->IsGpu()) {
            // GPU handles parallelism internally — single batch call
            index->search(num_rows, queries, probes, dis.data(), idx.data());
        } else {
            try {
                std::vector<folly::Future<folly::Unit>> futs;
                futs.reserve(num_rows);
                // 1 thread per element
                ThreadPool::ScopedSearchOmpSetter setter(1);
                for (int64_t i = 0; i < num_rows; ++i) {
                    futs.emplace_back(search_pool_->push([&, current = i] {
                        index->search(1, &queries[current * dataset.GetDim()], probes, dis.data() + current * probes,
                                      idx.data() + current * probes);
                    }));
                }
                WaitAllSuccess(futs);
            } catch (const std::exception& e) {
                LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
                return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
            }
        }
    } catch (const std::exception& e) {
        LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
        return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
    }

    size_t num_fallback = 0;
    if (balance) {
        // Phase 1: Capacity-limited greedy assignment
        // Cap checks cumulative (total_ + current batch) against max
        for (int i = 0; i < num_rows; i++) {
            for (size_t j = 0; j < probes; j++) {
                faiss::idx_t next_best = idx[i * probes + j];
                if (next_best < 0) {
                    continue;
                }
                if (points_per_cluster_total_[next_best] + points_per_cluster_[next_best] < max_points_per_cluster) {
                    p_id.get()[i] = next_best;
                    points_per_cluster_[next_best]++;
                    if (j > 0) {
                        location_diff[i] = j;
                        num_points_assigned_not_optimally++;
                    }
                    break;
                }
            }
        }
        // Fallback: assign any unassigned vectors to their nearest centroid
        for (int i = 0; i < num_rows; i++) {
            if (p_id.get()[i] == UINT32_MAX) {
                faiss::idx_t nearest = idx[i * probes];
                p_id.get()[i] = nearest;
                points_per_cluster_[nearest]++;
                num_points_assigned_not_optimally++;
                num_fallback++;
            }
        }
    } else {
        for (int i = 0; i < num_rows; i++) {
            p_id.get()[i] = idx[i];
            points_per_cluster_[idx[i]]++;
        }
    }

    size_t min_points = num_rows;
    size_t max_points = 0;
    for (size_t i = 0; i < clustering_->k; i++) {
        size_t total_in_cluster = points_per_cluster_total_[i] + points_per_cluster_[i];
        if (total_in_cluster < min_points) {
            min_points = total_in_cluster;
        }
        if (total_in_cluster > max_points) {
            max_points = total_in_cluster;
        }
    }

    // Score = max cluster size (used to pick best restart during training)
    size_t total_shift = 0;
    for (size_t i = 0; std::cmp_less(i, num_rows); i++) {
        total_shift += location_diff[i];
    }

    LOG_KNOWHERE_INFO_ << "End assign: min points: " << min_points << " max points: " << max_points
                       << " avg: " << avg_points_per_cluster << " ratio(max/avg): "
                       << static_cast<double>(max_points) / std::max(static_cast<double>(avg_points_per_cluster), 1.0)
                       << " num reassigned: " << num_points_assigned_not_optimally << " num fallback: " << num_fallback
                       << " total_shift: " << total_shift << " balance_probes: " << probes;
    score = balance ? total_shift : max_points;

    auto ret_ds = std::make_shared<DataSet>();
    ret_ds->SetRows(num_rows);
    ret_ds->SetTensor(std::move(p_id));
    ret_ds->SetIsOwner(true);
    return ret_ds;
}

// return centroids, must be called after trained
// (rows, dim, centroid_vector_list)
template <typename DataType>
expected<DataSetPtr>
FaissKmeansClusterNode<DataType>::GetCentroids() const {
    if (!clustering_) {
        LOG_KNOWHERE_ERROR_ << "Kmeans not prepared";
        return expected<DataSetPtr>::Err(Status::empty_index, "kmeans not loaded");
    }
    auto ret_ds = std::make_shared<DataSet>();
    auto centroids = std::make_unique<DataType[]>(clustering_->k * clustering_->d);
    memcpy(centroids.get(), clustering_->centroids.data(), sizeof(DataType) * clustering_->k * clustering_->d);
    ret_ds->SetRows(clustering_->k);
    ret_ds->SetDim(clustering_->d);
    ret_ds->SetTensor(std::move(centroids));
    ret_ds->SetIsOwner(true);
    return ret_ds;
}

// Restore pre-trained centroids into the FAISS KMeans runtime state.
// Input: dataset: Knowhere DataSet containing centroid vectors in contiguous memory.
// - rows  = number of centroids (K)
// - dim   = vector dimension
// - tensor = pointer to raw centroid float buffer
// 1. Reads centroid metadata and raw float data from the DataSet.
// 2. Initializes FAISS clustering parameters (k and dimension).
// 3. Copies centroid vectors into FAISS internal centroid storage.
// Output:
// - On success, FAISS clustering state contains active centroids
//   ready for Assign() operations without running Train().
// - Returns expected<bool> success state.
template <typename DataType>
Status
FaissKmeansClusterNode<DataType>::SetCentroids(const DataSet& dataset) {
    auto rows = dataset.GetRows();
    auto dim = dataset.GetDim();

    if (rows <= 0 || dim <= 0) {
        return Status::invalid_args;
    }

    const void* tensor = dataset.GetTensor();
    if (!tensor) {
        return Status::invalid_args;
    }

    const DataType* data = reinterpret_cast<const DataType*>(tensor);

    try {
        // -----------------------------
        // 1. Create clustering object (same as Train path)
        // -----------------------------
        clustering_ = std::make_shared<faiss::Clustering>(dim, rows);

        clustering_->k = rows;
        clustering_->d = dim;

        clustering_->centroids.resize(rows * dim);

        std::memcpy(clustering_->centroids.data(), data, rows * dim * sizeof(DataType));

        // -----------------------------
        // 2. CRITICAL: initialize factory (required by AssignInternal)
        // -----------------------------
        index_factory_ = std::make_unique<VariantProgressiveDimIndexFactory>(metric_);

        // -----------------------------
        // 3. reset per-cluster stats
        // -----------------------------
        points_per_cluster_.assign(rows, 0);
        points_per_cluster_total_.assign(rows, 0);

        LOG_KNOWHERE_INFO_ << "SetCentroids OK: rows=" << rows << " dim=" << dim;

        return Status::success;

    } catch (const std::exception& e) {
        LOG_KNOWHERE_ERROR_ << "SetCentroids failed: " << e.what();

        clustering_.reset();
        index_factory_.reset();
        return Status::invalid_args;
    }
}

template <typename DataType>
std::unique_ptr<Config>
FaissKmeansClusterNode<DataType>::CreateConfig() const {
    return std::make_unique<KmeansConfig>();
}

template <typename DataType>
std::string
FaissKmeansClusterNode<DataType>::Type() const {
    return knowhere::ClusterEnum::CLUSTER_KMEANS;
}

KNOWHERE_CLUSTER_SIMPLE_REGISTER_GLOBAL(KMEANS, FaissKmeansClusterNode, fp32);

}  // namespace knowhere
