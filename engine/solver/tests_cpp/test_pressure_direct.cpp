#include "core/ventilation/pressure_direct.h"
#include <iostream>
int main() {
    using namespace ventilation;
    using Matrix = Eigen::SparseMatrix<double>;
    PressureDirect solver;
    PressureLinearStats stats;
    Eigen::VectorXd r(2), dx;
    r << 2, -3;
    for (auto method : {PressureMethod::DenseLU, PressureMethod::DenseLDLT, PressureMethod::SparseLU}) {
        for (double sign : {-1., 1.}) {
            Eigen::Matrix2d d;
            d << 4, -1, -1, 2;
            d *= sign;
            Matrix j = d.sparseView();
            if (!solver.solve(method,j,r,dx,stats) || (d*dx+r).norm()>1e-12) return 1;
            d(1,0) = 0;
            j = d.sparseView();
            if (solver.solve(method,j,r,dx,stats) != (method!=PressureMethod::DenseLDLT)) return 2;
            d.setOnes();
            j = d.sparseView();
            if (solver.solve(method,j,r,dx,stats)) return 3;
        }
        if (solver.solve(method,Matrix(3,2),Eigen::VectorXd::Ones(3),dx,stats)) return 4;
    }
    if (stats.rectangular!=3 || stats.asymmetric!=2) return 5;
    std::cout << "pressure direct methods OK\n";
}
