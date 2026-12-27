#pragma once

#include "types/common_types.h"
#include "types/graph_types.h"
#include "network/humidity_network.h"

#include <cmath>
#include <memory>
#include <string>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Eigen/Sparse>
#include <Eigen/SparseLU>

namespace core::humidity {

// Storage rows are scaled by dt/C. Massless mixing rows retain kg/s.
inline double waterRowScale(double capacity, double dt) {
    return capacity > 0. ? dt / capacity : 1.;
}

inline double linearTolerance(double requested) {
    return requested > 0. ? requested : 1e-9;
}

// With a zero RHS the solver uses the absolute norm. Keep the division
// for reported residuals and the product for sensitivity checks.
inline double relativeResidual(double error, double rhsNorm) {
    return rhsNorm > 0. ? error / rhsNorm : error;
}

inline bool residualWithin(double error, double rhsNorm, double tol) {
    return std::isfinite(error) && error <= (rhsNorm > 0. ? tol * rhsNorm : tol);
}

inline bool useDryRecoveryRows(const SimulationConstants& c) {
    return c.moistureCouplingEnabled && !c.moistEnthalpyEnabled &&
           !c.ventilationMoistDensity && c.humidityRelaxation == 1.;
}

// 湿度疎直接法の 3 段キャッシュ（pattern / factorize / RHS）と x_n / x_k 作業バッファ。
struct HumiditySolverContext {
    std::vector<Vertex> updateVertices;
    std::vector<int> rowByVertex; // graph vertex ID -> equation row; -1 for a known boundary
    int rowIndex(Vertex v) const {
        return v < rowByVertex.size() ? rowByVertex[v] : -1;
    }
    int rowAt(Vertex v) const {
        const int r = rowIndex(v);
        if (r < 0) throw std::out_of_range("humidity vertex has no equation row");
        return r;
    }
    // Reuse storage and only clear formerly active vertices when rows change.
    bool prepareRowIndex(const std::vector<Vertex>& rows, std::size_t vertexCount);
    Eigen::SparseMatrix<double> matrix;
    std::unique_ptr<Eigen::SparseLU<Eigen::SparseMatrix<double>>> solver;
    Eigen::VectorXd rhs;
    Eigen::VectorXd solution;
    std::vector<double> xN;       // previous timestep
    std::vector<double> xIterate; // coupling iterate (x_k)
    std::vector<double> xSolved;
    std::vector<Eigen::Triplet<double>> entries;
    bool analyzed = false;
    bool factorized = false;
    std::size_t patternAnalyzes = 0;
    std::size_t factorizes = 0;
    std::size_t rhsOnlySolves = 0;
    std::size_t solutionReuse = 0;
    double lastRelativeResidual = 0.0;
    bool roomCondensationActive = false; // the outer phase solver owns the saturation check
    std::unordered_map<Vertex, double> roomCondensation; // total drains by air vertex [kg/s], current attempt only
    std::unordered_set<Vertex> fixedHumidityVertices; // rows with prescribed humidity, zero drain sensitivity

    // Water state of the last accepted reduced PTX trial, including HRV
    // outlets and coils that are only boundaries of the ordinary solve.
    std::vector<std::pair<Vertex, double>> coupledTrialX;

    bool solveSensitivity(const Eigen::MatrixXd& forcing, Eigen::MatrixXd& response, double tol) const;
    void invalidate();
};

struct SolveStats {
    int iterations = 0;
    // ||Ax-b|| / ||b|| （連成の湿度変化量とは別物）
    double finalRelativeResidual = 0.0;
    bool converged = true;
    std::size_t patternAnalyzes = 0;
    std::size_t factorizes = 0;
    std::size_t rhsOnlySolves = 0;
    std::size_t solutionReuse = 0;
};

SolveStats solveHumidityImplicitStep(const Graph& tGraph,
                                     const HumidityNetworkTerms& terms,
                                     double dt,
                                     double tolerance,
                                     HumiditySolverContext& ctx,
                                     const std::unordered_map<Vertex, double>* fixedHumidity = nullptr,
                                     const std::vector<Vertex>* updateVerticesOverride = nullptr);

void applyHumidityStateToGraphs(Graph& tGraph,
                                Graph& vGraph,
                                const std::unordered_map<std::string, Vertex>& vKeyToV,
                                const std::vector<Vertex>& updateVertices,
                                const std::vector<double>& xNew);

// 求解後の x と terms / xN から水分収支内訳を評価（数値ソルバには影響しない）
void evaluateMoistureBalanceTerms(const Graph& tGraph,
                                  const HumidityNetworkTerms& terms,
                                  const std::vector<double>& xN,
                                  double dt,
                                  MoistureBalanceTerms& out);

} // namespace core::humidity
