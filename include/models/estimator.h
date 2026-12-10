#ifndef ESTIMATOR_H
#define ESTIMATOR_H

#include <Eigen/Dense>
#include <string>
#include "components/optimizers/optimizer.h"
#include "components/optimizers/sgd_optimizer.h"
#include "components/optimizers/adam_optimizer.h"
#include "components/regularizers/regularizer.h"
#include "utils/serializable.h"

namespace models {

    
    class Estimator : public utils::SerializableModel {
    public:
        virtual ~Estimator() = default;

        // Metodi virtuali puri che ogni modello deve implementare
        virtual void fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y) = 0;
        virtual Eigen::VectorXd predict(const Eigen::MatrixXd& X) const = 0;
        virtual double score(const Eigen::MatrixXd& X, const Eigen::VectorXd& y) const = 0;

                // Metodi ereditati da SerializableModel
        std::string to_string() const override = 0;
        void serialize_binary(std::ostream& out) const override = 0;
        void deserialize_binary(std::istream& in) override = 0;
        std::string get_model_type() const override = 0;
        
        // Manteniamo save/load per compatibilità (già implementati in SerializableModel)
        using utils::SerializableModel::save;
        using utils::SerializableModel::load;

        // Metodi comuni per optimizer
        virtual void set_learning_rate(double lr);
        virtual double get_learning_rate() const;
        virtual void set_optimizer(OptimizerType type, double learning_rate);
        

    protected:
        std::unique_ptr<Optimizer> optimizer_;
        std::unique_ptr<Regularizer> regularizer_;
    };

} // namespace regression

#endif