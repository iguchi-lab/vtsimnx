#pragma once

// 熱回路網で「何が変わったか」。キャッシュ側はこれを見て捨てる範囲を決める。
// 上の段は下の段を含む（Pattern ⊇ Values ⊇ RhsOnly）。
enum class ThermalChange {
    // 行列は不変で右辺だけが変わる（例: 固定ノードである容量ノードの温度更新）。
    RhsOnly,
    // 疎パターンは不変で行列の値が変わる。
    Values,
    // 疎パターンが変わりうる、または何が変わったか特定できない（例: 試行の巻き戻し）。
    Pattern,
};
