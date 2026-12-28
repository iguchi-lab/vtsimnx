#pragma once

#include <cstddef>
#include <initializer_list>
#include <memory>
#include <utility>
#include <vector>

// 入力時系列。値は構築後に変えない。節点・枝の複製は同じ配列を共有するので、
// 年間の時系列を回路網の数だけ複製しない。
class TimeSeries {
public:
    TimeSeries() = default;
    TimeSeries(std::vector<double> values) {
        if (!values.empty()) values_ = std::make_shared<const std::vector<double>>(std::move(values));
    }
    TimeSeries(std::initializer_list<double> values) {
        if (values.size()) values_ = std::make_shared<const std::vector<double>>(values);
    }

    bool empty() const { return !values_; }
    std::size_t size() const { return values_ ? values_->size() : 0; }
    double operator[](std::size_t i) const { return (*values_)[i]; }
    double front() const { return values_->front(); }
    double back() const { return values_->back(); }
    const double* begin() const { return values_ ? values_->data() : nullptr; }
    const double* end() const { return begin() + size(); }
    void clear() { values_.reset(); }

private:
    std::shared_ptr<const std::vector<double>> values_; // 空の系列では null
};
