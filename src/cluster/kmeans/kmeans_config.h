// Copyright (c) KIOXIA Corporation. All rights reserved.
// Licensed under the MIT license.

#ifndef SRC_CLUSTER_KMEANS_KMEANS_CONFIG_H_
#define SRC_CLUSTER_KMEANS_KMEANS_CONFIG_H_

#include <cstdint>
#include <limits>

#include "knowhere/config.h"

namespace knowhere {

class KmeansConfig : public BaseConfig {
 public:
    CFG_INT num_clusters;
    CFG_INT num_iter;
    CFG_INT num_tries;
    CFG_FLOAT max_ratio;
    CFG_INT64 total_rows;
    KNOWHERE_DECLARE_CONFIG(KmeansConfig) {
        // No default: an absent value keeps the metric set at creation (L2 if none).
        KNOWHERE_CONFIG_DECLARE_FIELD(metric_type)
            .description("metric type: L2, IP, or COSINE (IP over unit-norm centroids)")
            .allow_empty_without_default()
            .for_cluster();
        KNOWHERE_CONFIG_DECLARE_FIELD(num_clusters)
            .description("the number of clusters")
            .set_default(48)
            .set_range(1, 1024 * 1024)
            .for_cluster();
        KNOWHERE_CONFIG_DECLARE_FIELD(num_iter)
            .description("The number training iterations")
            .set_default(12)
            .set_range(1, 50)
            .for_cluster();
        KNOWHERE_CONFIG_DECLARE_FIELD(num_tries)
            .description("Number of k-means restarts for first batch")
            .set_default(20)
            .set_range(1, 100)
            .for_cluster();
        KNOWHERE_CONFIG_DECLARE_FIELD(max_ratio)
            .description("Max cluster size as ratio of average for balanced assignment (0 to disable)")
            .set_default(3.0)
            .set_range(0.0, 10.0)
            .for_cluster();
        KNOWHERE_CONFIG_DECLARE_FIELD(total_rows)
            .description(
                "Vectors the whole assignment covers (all Assign calls; 0 if unknown), so balanced "
                "assignment caps clusters by their final average size from the first call on")
            .set_default(0)
            .set_range(0, std::numeric_limits<int64_t>::max())
            .for_cluster();
    }
};

}  // namespace knowhere

#endif /* SRC_CLUSTER_KMEANS_KMEANS_CONFIG_H_ */
