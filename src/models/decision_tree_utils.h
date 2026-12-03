#ifndef DECISION_TREE_UTILS_H
#define DECISION_TREE_UTILS_H

#include "models/decision_tree_common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace models {
namespace detail {

inline double split_midpoint(double lower, double upper) {
    double midpoint;
    if (std::signbit(lower) != std::signbit(upper)) {
        midpoint = lower / 2.0 + upper / 2.0;
    } else {
        midpoint = lower + (upper - lower) / 2.0;
    }
    if (!std::isfinite(midpoint) || midpoint < lower || midpoint >= upper) {
        return lower;
    }
    return midpoint;
}

inline long double effective_alpha(long double node_cost, long double subtree_cost,
                                   long double total_weight, std::size_t leaves) {
    return std::max(0.0L, (node_cost - subtree_cost) /
                              (total_weight * (leaves - 1)));
}

template <typename Node, typename LeftChild, typename RightChild>
CostComplexityPruningPath pruning_path(std::vector<Node>& nodes, LeftChild left_child,
                                        RightChild right_child) {
    const long double total_weight = nodes.front().weight;
    constexpr std::uint64_t no_child = UINT64_MAX;
    std::vector<double> alphas{0.0};
    std::vector<double> impurities;
    std::vector<long double> subtree_cost(nodes.size());
    std::vector<std::size_t> subtree_leaves(nodes.size());
    while (true) {
        std::vector<std::uint64_t> order;
        std::vector<std::uint64_t> pending{0};
        while (!pending.empty()) {
            const auto index = pending.back();
            pending.pop_back();
            order.push_back(index);
            const Node& node = nodes[static_cast<std::size_t>(index)];
            if (!node.is_leaf) {
                pending.push_back(left_child(node));
                pending.push_back(right_child(node));
            }
        }
        long double weakest_alpha = std::numeric_limits<long double>::infinity();
        std::uint64_t weakest_node = no_child;
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            const auto index = static_cast<std::size_t>(*it);
            const Node& node = nodes[index];
            if (node.is_leaf) {
                subtree_cost[index] = node.cost;
                subtree_leaves[index] = 1;
                continue;
            }
            const auto left = static_cast<std::size_t>(left_child(node));
            const auto right = static_cast<std::size_t>(right_child(node));
            subtree_cost[index] = subtree_cost[left] + subtree_cost[right];
            subtree_leaves[index] = subtree_leaves[left] + subtree_leaves[right];
            const long double alpha = effective_alpha(node.cost, subtree_cost[index],
                                                       total_weight, subtree_leaves[index]);
            if (alpha < weakest_alpha ||
                (alpha == weakest_alpha && *it < weakest_node)) {
                weakest_alpha = alpha;
                weakest_node = *it;
            }
        }
        impurities.push_back(static_cast<double>(subtree_cost[0] / total_weight));
        if (weakest_node == no_child) break;
        alphas.push_back(static_cast<double>(weakest_alpha));
        nodes[static_cast<std::size_t>(weakest_node)].is_leaf = true;
    }
    return {
        Eigen::Map<const Eigen::VectorXd>(alphas.data(),
                                         static_cast<Eigen::Index>(alphas.size())),
        Eigen::Map<const Eigen::VectorXd>(impurities.data(),
                                         static_cast<Eigen::Index>(impurities.size()))
    };
}

}  // namespace detail
}  // namespace models

#endif
