#ifndef DECISION_TREE_COMMON_H
#define DECISION_TREE_COMMON_H

#include <Eigen/Dense>

namespace models {

struct CostComplexityPruningPath {
    Eigen::VectorXd ccp_alphas;
    Eigen::VectorXd impurities;
};

}  // namespace models

#endif
