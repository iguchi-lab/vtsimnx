#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <boost/graph/adjacency_list.hpp>
#include <nlohmann/json.hpp>

#include "types/aircon_types.h"
#include "types/aircon_control_state.h"

// ノード（頂点）のプロパティ
struct VertexProperties {
    enum class TypeCode : std::uint8_t {
        Unknown = 0,
        Normal,
        Aircon,
        Hrv,
        Capacity,
        Layer,
    };

    std::string key;
    std::string name;
    std::string type;
    std::string subtype;
    std::string comment;
    std::string ref_node;
    std::string in_node;
    std::string set_node;
    std::string outside_node;
    std::string model;
    std::vector<std::string> mode;
    std::string current_mode;
    nlohmann::json ac_spec;
    bool calc_p = false;
    bool calc_t = false;
    bool calc_x = false;
    bool calc_c = false;
    std::vector<double> p;
    double current_p = 0.0;
    std::vector<double> t;
    double current_t = 0.0;
    std::vector<double> x;
    double current_x = 0.0;
    // 材料側などの含湿状態（Phase1 湿気回路網）
    std::vector<double> w;
    double current_w = 0.0;
    // 湿気容量 [kg/(kg/kg)]（0以下は容量なしとして扱う）
    double moisture_capacity = 0.0;
    std::vector<double> c;
    double current_c = 0.0;
    // 濃度の沈着率 [1/s]（濃度計算用）
    std::vector<double> beta;
    double current_beta = 0.0;
    double heat_source = 0.0;
    std::vector<double> pre_temp;
    // requested: スケジュール設定温度 / effective(current_pre_temp): 能力制限などを反映した拘束温度
    // メンバー初期値 20 は JSON 未指定の既定ではない。aircon ノードは pre_temp 必須。
    double current_requested_pre_temp = 20.0;
    double current_pre_temp = 20.0;
    // 理想除湿（A）: 設定相対湿度 [%]。未指定は NaN（従来 latent_method のみ）。
    std::vector<double> pre_rh;
    double current_pre_rh = std::numeric_limits<double>::quiet_NaN();
    // Control objective is independent of the legacy latent_method.
    std::string control_mode = "temperature_priority";
    double max_overcooling = 2.0;       // [K] below the requested room temperature
    double min_coil_temperature = 5.0; // [degC], cooling-coil lower limit, including BF/AoAf temperature priority
    double reheat_cop = 1.0;           // ideal electric reheat by default
    double humidity_supply_request = std::numeric_limits<double>::quiet_NaN();
    bool humidity_demand = false;
    bool humidity_overcool_hold = false;
    bool humidity_capacity_limited = false; // latent-only limit, separate from the room-temperature constraint
    double humidity_search_low = std::numeric_limits<double>::quiet_NaN();
    double humidity_search_high = std::numeric_limits<double>::quiet_NaN();
    double humidity_search_error_low = std::numeric_limits<double>::quiet_NaN();
    double humidity_search_error_high = std::numeric_limits<double>::quiet_NaN();
    double v = 0.0;
    // 熱処理負荷が 0 のときの循環風量 [m³/s]（DUCT_CENTRAL）。未指定=0。
    double vol_zero = 0.0;
    bool on = false;
    AirconControlState aircon_control_state = AirconControlState::Off;
    // DUCT 風量の未達ブースト（Q_max 基準）をステップ内で保持する。
    // タイムステップ先頭で落とす。0.5 K 縁での |Qreq|↔Q_max 振動を防ぐ。
    bool aircon_flow_unmet_boost = false;
    // 最低能力ホールド（風量床・ON/OFF の min_process）。1.2 倍で入り、
    // 一度入ったらその時間ステップの終わりまで出ない。タイムステップ先頭で落とす。
    bool aircon_min_process_hold = false;
    // fixed-row 拘束時、設定温度維持に必要な符号付き空調負荷 [W]
    // （暖房正・冷房負。set_node の AC 以外熱収支の符号反転。未評価は NaN）
    double required_heat_w = std::numeric_limits<double>::quiet_NaN();
    // ideal_room_load: 設定湿度維持に必要な除去水分 [kg/s] と潜熱 [W]（除去を正。未評価は NaN/0）
    double required_moisture_kg_s = std::numeric_limits<double>::quiet_NaN();
    double required_latent_w = std::numeric_limits<double>::quiet_NaN();
    // 空調除湿診断 [kg/s]（正=凝縮除去）。空気ノード湿気収支の airconCondensation に反映。
    double aircon_moisture_removal_kg_s = 0.0;
    std::optional<AirconSpec> aircon_spec;

    // type（文字列）の比較をホットパスから外すためのキャッシュ
    mutable TypeCode type_code = TypeCode::Unknown;

    // 時間段階先頭で落とす探索フラグ。項目を足すときは copyAirconTimestepNodeState にも足す。
    void resetAirconTimestepState() {
        aircon_flow_unmet_boost = false;
        aircon_min_process_hold = false;
        humidity_supply_request = std::numeric_limits<double>::quiet_NaN();
        required_moisture_kg_s = std::numeric_limits<double>::quiet_NaN();
        required_latent_w = std::numeric_limits<double>::quiet_NaN();
        humidity_demand = false;
        humidity_overcool_hold = false;
        humidity_capacity_limited = false;
        humidity_search_low = std::numeric_limits<double>::quiet_NaN();
        humidity_search_high = std::numeric_limits<double>::quiet_NaN();
        humidity_search_error_low = humidity_search_error_high = std::numeric_limits<double>::quiet_NaN();
    }

    void updateForTimestep(int timestep) {
        resetAirconTimestepState();
        if (!p.empty() && static_cast<size_t>(timestep) < p.size()) {
            current_p = p[timestep];
        }
        if (!t.empty() && static_cast<size_t>(timestep) < t.size()) {
            current_t = t[timestep];
        }
        if (!x.empty() && static_cast<size_t>(timestep) < x.size()) {
            current_x = x[timestep];
        }
        if (!w.empty() && static_cast<size_t>(timestep) < w.size()) {
            current_w = w[timestep];
        }
        if (!c.empty() && static_cast<size_t>(timestep) < c.size()) {
            current_c = c[timestep];
        }
        if (!beta.empty() && static_cast<size_t>(timestep) < beta.size()) {
            current_beta = beta[timestep];
        }
        if (!pre_temp.empty() && static_cast<size_t>(timestep) < pre_temp.size()) {
            current_requested_pre_temp = pre_temp[timestep];
            // タイムステップ先頭で実効設定を要求値へ戻す（能力制限は当該 step 内で再適用）
            current_pre_temp = current_requested_pre_temp;
            if (on) {
                aircon_control_state = AirconControlState::SetpointControlled;
            } else {
                aircon_control_state = AirconControlState::Off;
            }
        }
        if (!pre_rh.empty() && static_cast<size_t>(timestep) < pre_rh.size()) {
            current_pre_rh = pre_rh[timestep];
        }
        if (!mode.empty() && static_cast<size_t>(timestep) < mode.size()) {
            current_mode = mode[timestep];
        }
    }

    TypeCode getTypeCode() const {
        if (type_code != TypeCode::Unknown) return type_code;
        if (type == "aircon") type_code = TypeCode::Aircon;
        else if (type == "hrv") type_code = TypeCode::Hrv;
        else if (type == "capacity") type_code = TypeCode::Capacity;
        else if (type == "layer") type_code = TypeCode::Layer;
        else if (type == "normal") type_code = TypeCode::Normal;
        else type_code = TypeCode::Unknown;
        return type_code;
    }

    const AirconSpec* getAirconSpec() const {
        if (aircon_spec.has_value()) {
            return &aircon_spec.value();
        }
        return nullptr;
    }

    void initializeAirconSpec() {
        if (type == "aircon" && !ac_spec.empty()) {
            aircon_spec = AirconSpec::fromJson(ac_spec);
        }
    }
};

// 連成試行が動かす空調ノード状態。項目を足すときは resetAirconTimestepState も見る。
inline void copyAirconTimestepNodeState(const VertexProperties& from, VertexProperties& to) {
    to.current_mode = from.current_mode;
    to.current_pre_temp = from.current_pre_temp;
    to.required_heat_w = from.required_heat_w;
    to.required_moisture_kg_s = from.required_moisture_kg_s;
    to.required_latent_w = from.required_latent_w;
    to.on = from.on;
    to.aircon_control_state = from.aircon_control_state;
    to.aircon_flow_unmet_boost = from.aircon_flow_unmet_boost;
    to.aircon_min_process_hold = from.aircon_min_process_hold;
    to.aircon_moisture_removal_kg_s = from.aircon_moisture_removal_kg_s;
    to.humidity_supply_request = from.humidity_supply_request;
    to.humidity_demand = from.humidity_demand;
    to.humidity_overcool_hold = from.humidity_overcool_hold;
    to.humidity_capacity_limited = from.humidity_capacity_limited;
    to.humidity_search_low = from.humidity_search_low;
    to.humidity_search_high = from.humidity_search_high;
    to.humidity_search_error_low = from.humidity_search_error_low;
    to.humidity_search_error_high = from.humidity_search_error_high;
}

// エッジ（ブランチ）のプロパティ
struct EdgeProperties {
    enum class TypeCode : std::uint8_t {
        Unknown = 0,
        Advection,
        Conductance,
        HeatGeneration,
        ResponseConduction,
    };

    std::string key;
    std::string unique_id; // 個別ブランチを識別するためのユニークID
    std::string type;
    std::string subtype;
    std::string comment;
    std::string source;
    std::string target;
    std::vector<bool> enabled;
    bool current_enabled = true; // enable 未指定時は有効（パーサ既定と一致）
    double alpha = 0.0;
    double area = 0.0;
    double a = 0.0;
    double n = 0.0;
    std::vector<double> vol;
    double current_vol = 0.0;
    // JSON に vol が存在したか（スカラーでも配列でも true）。固定体積流量判定に使う。
    bool has_prescribed_vol = false;
    double h_from = 0.0;
    double h_to = 0.0;
    double p_max = 0.0;
    double p1 = 0.0;
    double q_max = 0.0;
    double q1 = 0.0;
    // ファン相似則の基準曲線（JSON の定格）。速度比 λ で p/q を上書きする前に保持する。
    bool fan_curve_rated = false;
    double p_max_rated = 0.0;
    double p1_rated = 0.0;
    double q_max_rated = 0.0;
    double q1_rated = 0.0;
    // pressure_loss 用（dp = 0.5*rho*(Q/A)^2*K_total）
    double k_total = 0.0;
    double friction_factor = 0.0;
    double length = 0.0;
    double diameter = 0.0;
    double zeta_total = 0.0;
    double eta = 0.0;
    double flow_rate = 0.0;
    double heat_rate = 0.0; // 熱流量
    bool is_aircon_inflow = false; // エアコンノードへの流入（還気）ブランチか？
    double conductance = 0.0;
    std::vector<double> heat_generation;
    double current_heat_generation;

    // 換気に伴う発湿/発塵（将来拡張）
    // - vol=0 の "void->room" 枝などに与えることで「空気移動なしの生成項」として扱える
    std::vector<double> humidity_generation;
    double current_humidity_generation = 0.0;
    // vapor_injection（既定）/ room_evaporation / external_source（診断分類用）
    std::string humidity_source_type = "vapor_injection";
    std::vector<double> dust_generation;
    double current_dust_generation = 0.0;
    // 湿気回路網（Phase1）: source-target の湿気伝達コンダクタンス [kg/s]
    double moisture_conductance = 0.0;
    // phase_change | vapor_diffusion | liquid_transport | sorption
    // 未指定時は phase_change（後方互換）。from_phase_change 潜熱は phase_change のみ。
    std::string moisture_transfer_type = "phase_change";

    // -----------------------------------------------------------------
    // 応答係数（CTF/応答係数法）用: 両端表面の熱流を別々に表現する二端子要素
    //
    // 定義（source側熱流、target側熱流）:
    //   q_src(n) = a_src[0]*Tsrc(n) + b_src[0]*Ttgt(n)
    //            + Σ_{k>=1} a_src[k]*Tsrc(n-k)
    //            + Σ_{k>=1} b_src[k]*Ttgt(n-k)
    //            + Σ_{k>=1} c_src[k]*q_src(n-k)
    //
    //   q_tgt(n) = a_tgt[0]*Ttgt(n) + b_tgt[0]*Tsrc(n)
    //            + Σ_{k>=1} a_tgt[k]*Ttgt(n-k)
    //            + Σ_{k>=1} b_tgt[k]*Tsrc(n-k)
    //            + Σ_{k>=1} c_tgt[k]*q_tgt(n-k)
    //
    // ※ c_* は「遅れ1」からの係数列（c_[0] が q(n-1) に掛かる）として格納する。
    // ※ 履歴はエッジ内に保持し、温度計算後にシフト更新する（初期値は両端の初期温度で埋める）。
    // -----------------------------------------------------------------
    std::vector<double> resp_a_src; // Tsrc の係数列（a_src[0] が現在）
    std::vector<double> resp_b_src; // Ttgt の係数列（b_src[0] が現在）
    std::vector<double> resp_c_src; // q_src の遅れ係数列（c_src[0] が q(n-1)）
    std::vector<double> resp_a_tgt; // Ttgt の係数列（a_tgt[0] が現在）
    std::vector<double> resp_b_tgt; // Tsrc の係数列（b_tgt[0] が現在）
    std::vector<double> resp_c_tgt; // q_tgt の遅れ係数列（c_tgt[0] が q(n-1)）

    // 履歴（遅れ1..）
    bool response_initialized = false;
    std::vector<double> hist_t_src; // [0]=Tsrc(n-1), [1]=Tsrc(n-2)...
    std::vector<double> hist_t_tgt; // [0]=Ttgt(n-1), [1]=Ttgt(n-2)...
    std::vector<double> hist_q_src; // [0]=q_src(n-1)...
    std::vector<double> hist_q_tgt; // [0]=q_tgt(n-1)...

    double current_q_src = 0.0; // 直近に評価した source側熱流
    double current_q_tgt = 0.0; // 直近に評価した target側熱流

    // type（文字列）の比較をホットパスから外すためのキャッシュ
    mutable TypeCode type_code = TypeCode::Unknown;

    void updateForTimestep(int timestep) {
        if (!enabled.empty() && static_cast<size_t>(timestep) < enabled.size()) {
            current_enabled = enabled[timestep];
        }
        if (!vol.empty() && static_cast<size_t>(timestep) < vol.size()) {
            current_vol = vol[timestep];
        }
        if (!heat_generation.empty() && static_cast<size_t>(timestep) < heat_generation.size()) {
            current_heat_generation = heat_generation[timestep];
        }
        if (!humidity_generation.empty() && static_cast<size_t>(timestep) < humidity_generation.size()) {
            current_humidity_generation = humidity_generation[timestep];
        }
        if (!dust_generation.empty() && static_cast<size_t>(timestep) < dust_generation.size()) {
            current_dust_generation = dust_generation[timestep];
        }
    }

    TypeCode getTypeCode() const {
        if (type_code != TypeCode::Unknown) return type_code;
        if (type == "advection") type_code = TypeCode::Advection;
        else if (type == "conductance") type_code = TypeCode::Conductance;
        else if (type == "heat_generation") type_code = TypeCode::HeatGeneration;
        else if (type == "response_conduction") type_code = TypeCode::ResponseConduction;
        else type_code = TypeCode::Unknown;
        return type_code;
    }
};

// Boost Graphの定義
using Graph = boost::adjacency_list<boost::vecS, boost::vecS, boost::directedS, VertexProperties, EdgeProperties>;
using Vertex = boost::graph_traits<Graph>::vertex_descriptor;
using Edge = boost::graph_traits<Graph>::edge_descriptor;


